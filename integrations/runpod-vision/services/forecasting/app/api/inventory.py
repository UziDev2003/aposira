"""Inventory optimisation endpoints."""
from __future__ import annotations

import logging

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from apocore.database import get_db

from app.core.decision_service import inventory_plan
from app.core.optimization.abc_analysis import calculate_abc_classification, get_abc_summary
from app.core.optimization.simulator import InventorySimulator
from app.db import get_database
from app.schemas import DataList, InventoryRecommendation, InventoryRecommendationRequest, SimulationRequest

logger = logging.getLogger("aposira.forecasting.api")

router = APIRouter(prefix="/inventory", tags=["inventory"])


@router.post(
    "/recommendations",
    response_model=InventoryRecommendation,
    summary="Inventory recommendation for a SKU",
)
async def get_inventory_recommendations(
    request: InventoryRecommendationRequest,
    db: Session = Depends(get_db),
):
    """Build the inventory plan for a SKU and store.

    Raises a low-stock alert when the plan status is not `Normal`.
    """
    database = get_database(db)
    frame = database.get_sales_data(sku=request.sku, store_id=request.store_id)
    if frame.empty:
        raise HTTPException(status_code=404, detail="No data found")

    products = database.get_products()
    matching = products[products["sku_id"] == request.sku]
    if matching.empty:
        raise HTTPException(
            status_code=404, detail="Product costs are missing; add the product first"
        )
    product = matching.iloc[0]

    try:
        plan = inventory_plan(
            frame, request.current_stock, float(product["unit_cost"]),
            lead_time=float(product.get("lead_time_days") if product.get("lead_time_days") is not None else 5),
            service_level=request.service_level,
        )
    except (ValueError,TypeError) as exc:
        raise HTTPException(status_code=400,detail=str(exc)) from exc
    recommendation = {
        "sku": request.sku,
        "store_id": request.store_id,
        "service_level": request.service_level,
        **plan,
    }
    if plan["status"] != "Normal":
        database.create_alert(
            request.sku,
            request.store_id,
            "low_stock",
            f"Available stock {request.current_stock}; reorder point {plan['reorder_point']:.2f}",
            plan["status"].lower(),
        )
    database.save_inventory_recommendation(recommendation)
    db.commit()
    return recommendation


@router.get("/alerts", response_model=DataList, summary="Unresolved inventory alerts")
async def get_inventory_alerts(db: Session = Depends(get_db)):
    """Every unresolved low-stock alert."""
    frame = get_database(db).get_alerts(unresolved_only=True)
    records = frame.to_dict(orient="records")
    for record in records:
        if hasattr(record.get("created_at"), "isoformat"):
            record["created_at"] = record["created_at"].isoformat()
    return {"data": records, "count": len(records)}


@router.post("/simulate", summary="Compare inventory policies")
async def simulate_inventory_policy(
    request: SimulationRequest,
    db: Session = Depends(get_db),
):
    """Run the corrected policy simulator over the recorded history."""
    frame = get_database(db).get_sales_data(sku=request.sku, store_id=request.store_id)
    if frame.empty:
        raise HTTPException(status_code=404, detail="No data found")
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date")
    simulator = InventorySimulator()
    return simulator.compare_policies(frame, request.initial_stock)


@router.get("/abc-analysis", summary="ABC classification of every SKU")
async def get_abc_analysis(db: Session = Depends(get_db)):
    """Classify SKUs into A, B and C by revenue contribution."""
    database = get_database(db)
    sales_frame = database.get_sales_data()
    products_frame = database.get_products()
    abc_frame = calculate_abc_classification(sales_frame, products_frame)
    summary = get_abc_summary(abc_frame)
    details = abc_frame.head(50).to_dict(orient="records")
    for record in details:
        for value in record.values():
            if hasattr(value, "isoformat"):
                break
    return {"summary": summary, "details": details}
