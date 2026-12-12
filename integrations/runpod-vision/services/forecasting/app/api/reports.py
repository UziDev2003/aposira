"""Report export endpoints."""
from __future__ import annotations

import logging
import json
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from apocore.database import get_db

from app.core.reports import export_table
from app.models import Forecast, InventoryRecommendation, Sale, ForecastRun

logger = logging.getLogger("aposira.forecasting.api")

router = APIRouter(prefix="/reports", tags=["reports"])

#: Report name -> (model, date column name).
REPORT_TABLES = {
    "sales": (Sale, "date"),
    "forecast": (Forecast, "forecast_date"),
    "inventory": (InventoryRecommendation, "last_updated"),
}


@router.get("/export", summary="Export a report as CSV, Excel or PDF")
async def export_report(
    report_type: str = Query(default="forecast", pattern="^(sales|forecast|inventory)$"),
    format_type: str = Query(default="CSV", pattern="^(CSV|Excel|PDF|csv|excel|pdf)$"),
    sku: str = Query(default=""),
    store_id: str = Query(default=""),
    start_date: Optional[str] = Query(default=None),
    end_date: Optional[str] = Query(default=None),
    run_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Stream a downloadable report for the given filters.

    The sales report filters on the sale date, the forecast report on the
    forecast date and the inventory report on the last-updated timestamp.
    """
    model, date_column = REPORT_TABLES[report_type]
    column = getattr(model, date_column)

    stmt = select(model).where(model.sku == sku, model.store_id == store_id)
    if start_date:
        stmt = stmt.where(column >= start_date)
    if end_date:
        stmt = stmt.where(column <= end_date)

    records = []
    run=None
    if report_type=='forecast':
        query=select(ForecastRun).where(ForecastRun.sku==sku,ForecastRun.store_id==store_id)
        if run_id:query=query.where(ForecastRun.id==run_id)
        run=db.execute(query.order_by(ForecastRun.created_at.desc(),ForecastRun.id.desc()).limit(1)).scalar_one_or_none()
        if run_id and run is None:raise HTTPException(status_code=404,detail='Forecast run not found')
        if run is not None:
            saved=json.loads(run.details_json)
            for row in saved['forecast']:
                day=row['date'][:10]
                if start_date and day<start_date:continue
                if end_date and day>end_date:continue
                records.append({'run_id':run.id,'sku':sku,'store_id':store_id,'forecast_date':day,
                    'predicted_qty':row['forecast'],'lower_bound':row['lower_bound'],'upper_bound':row['upper_bound'],
                    'model_type':row['model_type'],'created_at':run.created_at.isoformat()})
    if run is None:
        for row in db.execute(stmt).scalars().all():
            record = {}
            for column_name in row.__table__.columns.keys():
                value = getattr(row, column_name)
                if hasattr(value, "isoformat"):value = value.isoformat()
                record[column_name] = value
            records.append(record)
    if not records:raise HTTPException(status_code=404,detail='No report records for these filters')

    frame = pd.DataFrame(records)
    try:
        data, mime, extension = export_table(frame, format_type)
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        data,
        media_type=mime,
        headers={
            "Content-Disposition": f'attachment; filename="aposira-{report_type}.{extension}"'
        },
    )
