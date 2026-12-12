# Ported from aposira/forecasting/backend/core/decision_service.py in the original APOSIRA repository.
# Behaviour is unchanged; only the absolute imports were rewritten.
"""Shared APOSIRA decisions for the dashboard and API; no fabricated stock."""
from statistics import NormalDist
import numpy as np
import pandas as pd


def daily_history(sales):
    if sales.empty:
        raise ValueError('No sales history for this SKU and store')
    if sales[['sku', 'store_id']].drop_duplicates().shape[0] != 1:
        raise ValueError('Select exactly one SKU and store')
    frame = sales.copy()
    frame['date'] = pd.to_datetime(frame['date']).dt.normalize()
    daily = frame.groupby('date').agg(sales_qty=('sales_qty', 'sum'), unit_price=('unit_price', 'mean'), promotion_flag=('promotion_flag', 'max'))
    # Missing dates are unknown observations, not assumed zero sales.
    if len(daily) != (daily.index.max() - daily.index.min()).days + 1:
        raise ValueError('Daily history has gaps; supply explicit zero-sales rows for days with no sales')
    daily['sku'] = str(frame['sku'].iloc[0])
    daily['store_id'] = str(frame['store_id'].iloc[0])
    return daily.reset_index()


def forecast_sales(sales, horizon=7, model_type='auto', interval_level=.9, weather=None):
    from app.core.forecast_pipeline import run_pipeline
    return run_pipeline(daily_history(sales), horizon, model_type, interval_level, weather)


def inventory_plan(sales, current_stock, unit_cost, lead_time=5, order_cost=500, holding_rate=.2, service_level=.95):
    values = (current_stock, unit_cost, lead_time, order_cost, holding_rate, service_level)
    if not all(np.isfinite(v) for v in values) or min(current_stock, lead_time, order_cost) < 0 or unit_cost <= 0 or holding_rate <= 0 or not 0 < service_level < 1:
        raise ValueError('Enter valid stock, positive costs, nonnegative lead time and a service level between 0 and 1')
    daily = daily_history(sales)
    demand = daily.sales_qty.to_numpy(dtype=float)
    average = float(demand.mean())
    safety = float(NormalDist().inv_cdf(service_level) * demand.std() * np.sqrt(lead_time))
    safety = max(0., safety)
    eoq = float(np.sqrt(2 * average * 365 * order_cost / (unit_cost * holding_rate)))
    rop = average * lead_time + safety
    days = current_stock / average if average > 0 else None
    return {'current_stock': current_stock, 'avg_daily_demand': average, 'eoq': eoq, 'safety_stock': safety,
            'reorder_point': rop, 'days_of_supply': days, 'reorder_needed': current_stock < rop,
            'recommended_quantity': float(np.ceil(max(eoq, rop - current_stock))) if current_stock < rop else 0.,
            'status': 'Critical' if current_stock == 0 and average > 0 else 'High' if current_stock < rop or (days is not None and days < 7) else 'Normal'}
