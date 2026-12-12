from datetime import date, timedelta
import json
import numpy as np
import pandas as pd
import pytest
from app.core.decision_service import forecast_sales
from app.core.forecast_pipeline import predict, _weather_values
from app.core.external_signals import parse_pbs_spi
from app.models import ExternalSnapshot, Sale
from sqlalchemy import select, func

def history(n=200,zeros=False):
    dates=pd.date_range('2025-01-01',periods=n)
    return pd.DataFrame({'date':dates,'sku':'TEST','store_id':'S','sales_qty':np.zeros(n) if zeros else 10+np.arange(n)%7,'unit_price':10.,'promotion_flag':0})

def test_auto_uses_disjoint_ordered_windows_and_zero_error_weekly_baseline():
    result,info=forecast_sales(history(),14,'auto')
    assert len(result)==14
    assert info['model']=='seasonal_naive'
    assert info['metrics']['mae']==0
    assert [r['role'] for r in info['folds']]==['selection','selection','calibration','test']
    for a,b in zip(info['folds'],info['folds'][1:]):assert a['evaluation_end']<b['evaluation_start']
    assert (result.lower_bound<=result.forecast).all() and (result.forecast<=result.upper_bound).all()

def test_zero_and_short_history_are_explicit():
    result,info=forecast_sales(history(56,True),30,'auto')
    assert not result.forecast.any()
    assert info['metrics']['mape'] is None
    assert info['validation_days']==7
    assert any('30' not in w and 'longer-horizon' in w for w in info['warnings'])
    with pytest.raises(ValueError,match='56'):forecast_sales(history(55),7,'auto')

def test_selection_and_calibration_ignore_final_test_targets():
    source=history();_,first=forecast_sales(source,7,'auto')
    source.loc[source.index[-7:],'sales_qty']=1000
    _,second=forecast_sales(source,7,'auto')
    assert first['model']==second['model']
    assert first['selection_leaderboard']==second['selection_leaderboard']
    assert first['calibration_observations']==second['calibration_observations']
    assert second['metrics']['mae']>first['metrics']['mae']

def test_weather_information_set_is_frozen_at_origin():
    weather=pd.DataFrame({'date':pd.date_range('2025-01-01',periods=100),'temperature_2m_mean':np.arange(100.),'precipitation_sum':1.})
    origin=pd.Timestamp('2025-02-01')
    before=_weather_values(weather,pd.Timestamp('2025-02-20'),origin)
    weather.loc[weather.date>origin-pd.Timedelta(days=7),'temperature_2m_mean']=9999
    assert _weather_values(weather,pd.Timestamp('2025-02-20'),origin)==before

def test_poisson_model_produces_finite_nonnegative_predictions():
    result=predict(history(),14,'histgb')
    assert np.isfinite(result).all() and (result>=0).all()

def test_scraper_parses_literals_and_rejects_changed_structure():
    markup="function drawSPIChart(){xAxis:{categories:['12-11-2026','19-11-2026']},series:[{name:'Combined',data:[-0.46,-0.65]}]}"
    rows=parse_pbs_spi(markup,today=date(2026,11,25))
    assert rows[-1]=={'date':'2026-11-19','spi_change_wow_pct':-.65}
    with pytest.raises(ValueError):parse_pbs_spi(markup.replace('-0.46,',''),today=date(2026,11,25))
    with pytest.raises(ValueError):parse_pbs_spi('<script>alert(1)</script>')

def test_external_refresh_cache_is_separate_from_sales(client,session,monkeypatch):
    from app.api import external
    calls=[]
    def fake(*args):
        calls.append(args);return {'source_url':'https://archive-api.open-meteo.com/v1/archive','latitude':24.86,'longitude':67.01,'start_date':'2025-01-01','end_date':'2025-02-01','rows':[{'date':'2025-01-01','temperature_2m_mean':22.,'precipitation_sum':0.}]}
    monkeypatch.setattr(external,'fetch_weather',fake)
    body={'store_id':'S','latitude':24.86,'longitude':67.01,'start_date':'2025-01-01','end_date':'2025-02-01','include_prices':False}
    assert client.post('/api/v1/external/refresh',json=body).status_code==200
    assert client.post('/api/v1/external/refresh',json=body).json()['data'][0]['cached']
    assert len(calls)==1
    assert session.scalar(select(func.count()).select_from(Sale))==0
    assert client.get('/api/v1/external/status?store_id=S').json()['count']==1

def test_latest_forecast_results_and_export_do_not_mix_runs(client,seeded_history):
    args={'sku':seeded_history['sku'],'store_id':seeded_history['store_id'],'horizon':7,'model_type':'seasonal_naive'}
    first=client.post('/api/v1/forecast/generate',json=args).json()
    args['horizon']=14
    second=client.post('/api/v1/forecast/generate',json=args).json()
    result=client.get('/api/v1/forecast/results',params={'sku':args['sku'],'store_id':args['store_id']}).json()
    assert result['count']==14
    assert {row['run_id'] for row in result['data']}=={second['details']['run_id']}
    export=client.get('/api/v1/reports/export',params={'sku':args['sku'],'store_id':args['store_id'],'run_id':first['details']['run_id']})
    assert export.status_code==200
    assert len(export.text.strip().splitlines())==8
    assert client.get('/api/v1/forecast/runs',params={'sku':args['sku'],'store_id':args['store_id']}).json()['count']==2
