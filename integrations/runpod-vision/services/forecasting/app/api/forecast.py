"""Forecast generation endpoints."""
from __future__ import annotations

import logging
import json
from uuid import uuid4
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import select

from apocore.database import get_db

from app.core.decision_service import forecast_sales
from app.db import get_database
from app.schemas import DataList, ForecastRequest, ForecastResponse
from app.models import ForecastRun, ExternalSnapshot
from app.core.external_signals import weather_for_store, summary
from app.core.forecast_pipeline import MODELS

logger = logging.getLogger("aposira.forecasting.api")

router = APIRouter(prefix="/forecast", tags=["forecast"])


@router.post("/generate", response_model=ForecastResponse, summary="Generate a forecast")
def generate_forecast(
    request: ForecastRequest,
    db: Session = Depends(get_db),
):
    """Forecast demand for a SKU and store.

    Requires 56 continuous daily observations. Auto selects a model using two
    past windows, calibrates bounds on a separate window, then reports an
    untouched final test. Weather is optional; PBS prices are context only.
    """
    database = get_database(db)
    frame = database.get_sales_data(sku=request.sku, store_id=request.store_id)
    if frame.empty:
        raise HTTPException(
            status_code=404, detail="No data found for the specified SKU/store"
        )

    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date")

    try:
        weather = weather_for_store(db,request.store_id) if request.use_external or request.model_type=='histgb_weather' else None
        forecast, details = forecast_sales(frame, request.horizon, request.model_type, request.interval_level, weather)
    except ImportError as exc:
        # LightGBM or Prophet is not installed in this deployment.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    forecast["sku"] = request.sku or frame["sku"].iloc[0]
    forecast["store_id"] = request.store_id or frame["store_id"].iloc[0]
    forecast["model_type"] = details['model']
    database.save_forecast(forecast)

    records = forecast.to_dict(orient="records")
    for record in records:
        if hasattr(record.get("date"), "isoformat"):
            record["date"] = record["date"].isoformat()

    details['run_id']=str(uuid4())
    details['external_sources']=[]
    if request.use_external or request.model_type=='histgb_weather':
        for source,key in [('open_meteo_weather',request.store_id),('pbs_spi','PK')]:
            row=db.get(ExternalSnapshot,(source,key))
            if row is not None:details['external_sources'].append(summary(row))
        if weather is None:details['warnings'].append('No weather cache exists for this store; refresh external data. Forecast used sales and calendar only.')
    stored={**details,'forecast':records}
    db.add(ForecastRun(id=details['run_id'],sku=request.sku,store_id=request.store_id,details_json=json.dumps(stored,allow_nan=False)))
    db.commit()

    return {
        "message": "Forecast generated successfully",
        "forecast": records,
        "metrics": details["metrics"],
        "details": details,
    }


@router.get("/results", response_model=DataList, summary="Stored forecast results")
async def get_forecast_results(
    sku: str = Query(...),
    store_id: str = Query(...),
    run_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """One complete latest run, or a specific run, without mixing predictions."""
    stmt=select(ForecastRun).where(ForecastRun.sku==sku,ForecastRun.store_id==store_id)
    if run_id:stmt=stmt.where(ForecastRun.id==run_id)
    run=db.execute(stmt.order_by(ForecastRun.created_at.desc(),ForecastRun.id.desc()).limit(1)).scalar_one_or_none()
    if run is not None:
        saved=json.loads(run.details_json)
        rows=[{**r,'forecast_date':r['date'],'predicted_qty':r['forecast'],'run_id':run.id,'created_at':run.created_at.isoformat()} for r in saved['forecast']]
        return {'data':rows,'count':len(rows)}
    if run_id:raise HTTPException(status_code=404,detail='Forecast run not found for this SKU/store')
    frame = get_database(db).get_forecasts(sku, store_id, limit=30)
    if frame.empty:
        raise HTTPException(status_code=404, detail="No forecasts found")
    records = frame.to_dict(orient="records")
    for record in records:
        for key in ("forecast_date", "created_at"):
            if hasattr(record.get(key), "isoformat"):
                record[key] = record[key].isoformat()
    return {"data": records, "count": len(records)}


@router.get('/runs',summary='Recent forecast run diagnostics and provenance')
def runs(sku:str=Query(...),store_id:str=Query(...),db:Session=Depends(get_db)):
    rows=db.execute(select(ForecastRun).where(ForecastRun.sku==sku,ForecastRun.store_id==store_id).order_by(ForecastRun.created_at.desc(),ForecastRun.id.desc()).limit(20)).scalars().all()
    data=[]
    for row in rows:
        details=json.loads(row.details_json);details.pop('forecast',None)
        data.append({'id':row.id,'created_at':row.created_at.isoformat(),**details})
    return {'data':data,'count':len(data)}


@router.get('/capabilities',summary='Supported prediction methods and history requirements')
def capabilities():
    import importlib.util
    return {'pipeline_version':'2.0','minimum_history_days':56,'horizons':[7,14,30],
        'models':[{'id':name,'available':name not in ('lightgbm','prophet') or importlib.util.find_spec(name) is not None} for name in MODELS],
        'external_sources':['open_meteo_weather','pbs_spi'],
        'notes':['Auto evaluates seasonal, moving average, intermittent-demand TSB, boosted Poisson and a blend when enough history is available.',
            'Models are selected on past folds; interval calibration and the final test are separate.',
            'Weather uses lagged observations. PBS SPI is context, not fabricated store sales.']}
