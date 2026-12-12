"""Time-ordered retail evaluation with disjoint selection, calibration and test windows.

External weather is a lagged observed covariate, never a replacement demand target.
No held-out sales or weather observations enter a forecast made at an earlier origin.
"""
from datetime import datetime, timezone
import math
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from app.core.pakistan_calendar import get_holiday_name, is_during_ramadan

MODELS = ('auto', 'seasonal_naive', 'moving_average', 'tsb', 'histgb', 'histgb_weather', 'lightgbm', 'prophet', 'ensemble')

def metrics(actual, predicted):
    y, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    error = y - p
    nonzero = y != 0
    return {'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt(np.mean(error**2))),
            'mape': float(np.mean(np.abs(error[nonzero] / y[nonzero])) * 100) if nonzero.any() else None}

def _calendar(date):
    day = pd.Timestamp(date)
    return [np.sin(2*np.pi*day.dayofweek/7), np.cos(2*np.pi*day.dayofweek/7),
            np.sin(2*np.pi*day.dayofyear/365.25), np.cos(2*np.pi*day.dayofyear/365.25),
            float(day.day <= 3 or 15 <= day.day <= 17), float(bool(get_holiday_name(day.date()))),
            float(is_during_ramadan(day.date()))]

def _weather_values(weather, target_date, origin):
    # Archive values are considered available only after a conservative seven-day lag.
    # Multi-step forecasts freeze their information set at the forecast origin.
    cutoff = min(pd.Timestamp(target_date)-pd.Timedelta(days=7), pd.Timestamp(origin)-pd.Timedelta(days=7))
    rows = weather[(weather.date <= cutoff) & (weather.date > cutoff-pd.Timedelta(days=14))]
    if rows.empty:
        return [np.nan, np.nan]
    return [float(rows.temperature_2m_mean.mean()), float(rows.precipitation_sum.mean())]

def _features(y, date, weather=None, origin=None):
    values = np.asarray(y, dtype=float)
    features = [values[-lag] for lag in (1, 7, 14, 28)]
    features += [float(values[-w:].mean()) for w in (7, 14, 28)]
    features += [float(values[-28:].std()), float((values[-28:]==0).mean())]
    features += _calendar(date)
    if weather is not None:
        features += _weather_values(weather, date, origin or date)
    return features

def predict(history, horizon, model, weather=None):
    y = history.sales_qty.to_numpy(dtype=float)
    if model == 'seasonal_naive':
        return np.resize(y[-7:], horizon)
    if model == 'moving_average':
        return np.full(horizon, y[-28:].mean())
    if model == 'tsb':
        # Teunter-Syntetos-Babai probability and positive-size smoothing.
        probability, size = float(y[0] > 0), float(y[y>0][0]) if (y>0).any() else 0.
        for value in y[1:]:
            probability += .1 * (float(value>0)-probability)
            if value > 0:
                size += .1 * (value-size)
        return np.full(horizon, probability*size)
    if model == 'ensemble':
        return np.mean([predict(history,horizon,m) for m in ('seasonal_naive','moving_average','histgb')], axis=0)
    if model == 'prophet':
        from app.core.forecasting.prophet_engine import ProphetEngine
        engine = ProphetEngine()
        engine.train(history, val_size=30)
        return np.maximum(engine.predict(history,horizon)['forecast'].to_numpy(dtype=float), 0)
    if model not in ('histgb','histgb_weather','lightgbm'):
        raise ValueError('Unsupported model type')
    if model == 'histgb_weather' and (weather is None or weather.empty):
        raise ValueError('Refresh weather signals for this store before selecting the weather model')
    if not np.any(y) or not np.any(y[28:]):
        return np.zeros(horizon)
    from sklearn.ensemble import HistGradientBoostingRegressor
    external = weather if model == 'histgb_weather' else None
    # Shifted features: the target y[i] cannot enter its own predictors.
    X = np.asarray([_features(y[:i],history.date.iloc[i],external,history.date.iloc[i]-pd.Timedelta(days=1)) for i in range(28,len(y))])
    if len(X)<14:
        raise ValueError('Boosted models need at least 42 training days before the validation windows')
    if model == 'lightgbm':
        from lightgbm import LGBMRegressor
        estimator=LGBMRegressor(objective='poisson',n_estimators=120,num_leaves=12,min_child_samples=7,
            reg_lambda=2.,learning_rate=.06,random_state=42,n_jobs=1,verbosity=-1)
    else:
        estimator = HistGradientBoostingRegressor(loss='poisson',max_iter=100,max_leaf_nodes=12,
            min_samples_leaf=7,l2_regularization=2.,learning_rate=.06,early_stopping=False,random_state=42)
    values = list(y)
    dates = pd.date_range(history.date.iloc[-1]+pd.Timedelta(days=1),periods=horizon)
    with threadpool_limits(limits=1):
        estimator.fit(X,y[28:])
        output=[]
        for date in dates:
            row = _features(values,date,external,history.date.iloc[-1])
            value = max(0.,float(estimator.predict([row])[0]))
            if not math.isfinite(value):
                raise ValueError('Model produced a nonfinite forecast')
            output.append(value); values.append(value)
    return np.asarray(output)

def run_pipeline(daily, horizon=7, model_type='auto', interval_level=.9, weather=None):
    if model_type not in MODELS or horizon not in (7,14,30):
        raise ValueError('Choose a supported model and a horizon of 7, 14 or 30 days')
    if not .8 <= interval_level <= .99:
        raise ValueError('interval_level must be between 0.8 and 0.99')
    daily=daily.copy().sort_values('date').reset_index(drop=True)
    daily['date']=pd.to_datetime(daily.date)
    n=len(daily)
    if n<56:
        raise ValueError('At least 56 continuous daily observations are required for selection, calibration and testing')
    if not np.isfinite(daily.sales_qty).all() or (daily.sales_qty<0).any():
        raise ValueError('Daily sales must be finite nonnegative values')
    # Two selection folds, one calibration fold, one untouched final test fold.
    window=min(horizon,(n-28)//4)
    origins=[n-window*i for i in (4,3,2,1)]
    candidates=['seasonal_naive','moving_average','tsb']
    if origins[0]>=56:
        candidates += ['histgb','ensemble']
        if weather is not None and not weather.empty:
            coverage=weather.date.between(daily.date.iloc[0],daily.date.iloc[origins[0]-1]).sum()/origins[0]
            if coverage>=.8:candidates.append('histgb_weather')
    if model_type!='auto':
        candidates=[model_type]
    leaderboard=[]
    failed=[]
    for name in candidates:
        actual=[]; forecasts=[]
        try:
            for origin in origins[:2]:
                forecasts.extend(predict(daily.iloc[:origin],window,name,weather))
                actual.extend(daily.sales_qty.iloc[origin:origin+window])
            scores=metrics(actual,forecasts)
            leaderboard.append({'model':name,**scores})
        except (ImportError,ValueError) as exc:
            if model_type!='auto':raise
            failed.append(f'{name}: {exc}')
    leaderboard.sort(key=lambda row:row['mae'])
    winner=leaderboard[0]['model']
    cal_origin,test_origin=origins[2:]
    calibration=predict(daily.iloc[:cal_origin],window,winner,weather)
    residuals=np.abs(daily.sales_qty.iloc[cal_origin:cal_origin+window].to_numpy()-calibration)
    rank=min(len(residuals),int(np.ceil((len(residuals)+1)*interval_level)))
    radius=float(np.sort(residuals)[rank-1])
    test=predict(daily.iloc[:test_origin],window,winner,weather)
    actual=daily.sales_qty.iloc[test_origin:].to_numpy(dtype=float)
    prediction=predict(daily,horizon,winner,weather)
    # When short history limits validation, do not imply full-horizon validation.
    scale=np.sqrt(np.maximum(1,np.arange(1,horizon+1)/window))
    radii=radius*scale
    lower=np.maximum(prediction-radii,0); upper=prediction+radii
    scores=metrics(actual,test)
    warnings=[]
    age=(pd.Timestamp(datetime.now(timezone.utc).date())-daily.date.iloc[-1]).days
    if age>7:warnings.append(f'Sales history is {age} days old. Forecast dates follow the last sale, not today; sync recent sales for a current forecast.')
    if window<horizon:warnings.append(f'Only {window}-day validation was possible; longer-horizon intervals use square-root widening and are not empirically validated.')
    if len(residuals)<int(np.ceil(1/(1-interval_level)))-1:
        warnings.append('Too few calibration observations for the requested nominal interval level; bounds use the largest available calibration residual.')
    warnings += failed
    if n<182:warnings.append('Short history: annual seasonality cannot be established from this dataset.')
    test_lower=np.maximum(test-radius,0);test_upper=test+radius
    denom=float(np.abs(actual).sum())
    seasonal_scale=float(np.abs(daily.sales_qty.iloc[:test_origin].to_numpy()[7:]-daily.sales_qty.iloc[:test_origin].to_numpy()[:-7]).mean())
    details={'pipeline_version':'2.0','model':winner,'requested_model':model_type,'selection_leaderboard':leaderboard,
        'metrics':scores,'validation_days':window,'validation_method':'expanding origins; 2 selection folds, separate calibration fold, untouched final test fold',
        'folds':[{'role':role,'train_end':daily.date.iloc[o-1].date().isoformat(),'evaluation_start':daily.date.iloc[o].date().isoformat(),'evaluation_end':daily.date.iloc[o+window-1].date().isoformat()} for role,o in zip(['selection','selection','calibration','test'],origins)],
        'interval_level':interval_level,'interval_method':'split absolute-residual calibration; nominal marginal coverage, not a guarantee for dependent time series',
        'calibration_observations':len(residuals),'test_interval_coverage':float(((actual>=test_lower)&(actual<=test_upper)).mean()),
        'test_wape':float(np.abs(actual-test).sum()/denom*100) if denom else None,
        'test_bias':float((test-actual).mean()),'test_mase':scores['mae']/seasonal_scale if seasonal_scale>0 else None,
        'history_days':n,'history_end':daily.date.iloc[-1].date().isoformat(),'data_age_days':age,'warnings':warnings,
        'external_features_used':winner=='histgb_weather','external_policy':'weather temperature and precipitation lagged at least 7 days and frozen at each forecast origin; PBS price changes are context only',
        'retraining_recommended':scores['mape'] is None or scores['mape']>15}
    result=pd.DataFrame({'date':pd.date_range(daily.date.iloc[-1]+pd.Timedelta(days=1),periods=horizon),'forecast':prediction,'lower_bound':lower,'upper_bound':upper})
    return result,details
