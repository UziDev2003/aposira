"""Sales data ingestion and retrieval endpoints."""
from __future__ import annotations

import io
import logging
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, Query
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from apocore.database import get_db
from apocore.errors import ValidationError

from app.commerce_client import CommerceClient, CommerceServiceError
from app.core.data_validator import DataValidator
from app.db import get_database
from app.schemas import DataList, SyncRequest, SyncResponse

logger = logging.getLogger("aposira.forecasting.api")

router = APIRouter(prefix="/data", tags=["data"])

#: The validator reports a short history as an error, because a forecast
#: cannot be produced from it. That rule still applies to forecasting itself,
#: but it must not block ingestion: a store accumulates history one day at a
#: time, and a feed with fewer than six months is still worth storing. So
#: these errors are returned as warnings instead.
HISTORY_ERROR_MARKER = "at least 56 continuous days of history required"


def partition_errors(errors) -> tuple:
    """Split validation errors into blocking ones and advisory warnings.

    The validator is imported unchanged from the original APOSIRA package, so
    the split happens here rather than in the ported module.
    """
    blocking = []
    advisory = []
    for error in errors or []:
        if HISTORY_ERROR_MARKER in str(error):
            advisory.append(error)
        else:
            blocking.append(error)
    return blocking, advisory


@router.post("/upload/sales", summary="Upload and validate sales data")
async def upload_sales_data(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Upload a CSV or JSON sales file.

    The file is validated before anything is written. An invalid file is
    rejected with 400 and the validation errors; a valid file is cleaned and
    stored.
    """
    filename = (file.filename or "").lower()
    contents = await file.read()
    try:
        if filename.endswith(".csv"):
            frame = pd.read_csv(io.StringIO(contents.decode("utf-8")))
        elif filename.endswith(".json"):
            frame = pd.read_json(io.StringIO(contents.decode("utf-8")))
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
    except HTTPException:
        raise
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    validator = DataValidator()
    validation_result = validator.validate_sales_data(frame)
    blocking, advisory = partition_errors(validation_result["errors"])
    if blocking:
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "validation_error", "message": "Validation failed",
                                "details": {"errors": blocking}}},
        )

    cleaned = validator.clean_data(frame)
    database = get_database(db)
    inserted = database.save_sales(cleaned)
    db.commit()
    return {
        "message": "Data uploaded successfully",
        "rows": inserted,
        "quality_report": validation_result["quality_report"],
        "warnings": validation_result.get("warnings", []) + advisory,
    }


@router.get("/load-sample", summary="Load the bundled sample dataset")
async def load_sample_data(db: Session = Depends(get_db)):
    """Replace the sales, product and store tables with the sample dataset."""
    try:
        counts = get_database(db).load_sample_data()
        db.commit()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Forecast sample files are unavailable. Upload sales history or sync Commerce.",
        ) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"message": "Sample data loaded successfully", "counts": counts}


@router.get("/sales", response_model=DataList, summary="Query sales history")
async def get_sales_data(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    sku: Optional[str] = None,
    store_id: Optional[str] = None,
    limit: int = Query(default=5000, ge=1, le=50000),
    db: Session = Depends(get_db),
):
    """Sales rows with optional date, SKU and store filters."""
    frame = get_database(db).get_sales_data(start_date, end_date, sku, store_id, limit=limit)
    records = frame.to_dict(orient="records")
    for record in records:
        if hasattr(record.get("date"), "isoformat"):
            record["date"] = record["date"].isoformat()
    return {"data": records, "count": len(records)}


@router.get("/products", response_model=DataList, summary="List products")
async def get_products(db: Session = Depends(get_db)):
    frame = get_database(db).get_products()
    records = frame.to_dict(orient="records")
    return {"data": records, "count": len(records)}


@router.get("/stores", response_model=DataList, summary="List stores")
async def get_stores(db: Session = Depends(get_db)):
    frame = get_database(db).get_stores()
    records = frame.to_dict(orient="records")
    return {"data": records, "count": len(records)}


@router.post("/sync", response_model=SyncResponse, summary="Pull POS sales from commerce")
async def sync_from_commerce(
    payload: SyncRequest,
    db: Session = Depends(get_db),
    client: CommerceClient = Depends(CommerceClient),
):
    """Fetch completed POS sales from the commerce service and store them.

    This is the link between the two services: the commerce service owns the
    transactions, the forecasting service owns the models.
    """
    try:
        frame = client.fetch_sales(payload.organization_id, payload.branch_id)
    except CommerceServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if frame.empty:
        return {"rows": 0, "inserted": 0, "source": "commerce-api"}

    validator = DataValidator()
    validation_result = validator.validate_sales_data(frame)
    blocking, advisory = partition_errors(validation_result["errors"])
    if blocking:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "The commerce sales feed failed validation",
                "errors": blocking,
            },
        )

    cleaned = validator.clean_data(frame)
    inserted = get_database(db).save_sales(cleaned)
    db.commit()
    return {
        "rows": len(cleaned),
        "inserted": inserted,
        "source": "commerce-api",
        "warnings": advisory,
    }
