# APOSIRA Architecture & Workspace Guide

APOSIRA combines transactional commerce, demand forecasting, inventory planning and Store Vision in one React dashboard. [Deploy the hosted services](DEPLOYMENT.md) or [use the dashboard](QUICKSTART.md).

## Hosted architecture

```mermaid
flowchart LR
    Dashboard["React dashboard on CPU hosting"]
    Dashboard --> Commerce["Commerce API"]
    Dashboard --> Forecasting["Forecasting API"]
    Dashboard --> Vision["Vision API and GPU worker on RunPod"]
    Commerce --> CDB[("Commerce PostgreSQL")]
    Forecasting --> FDB[("Forecasting PostgreSQL")]
    Forecasting -->|"Sync completed sales"| Commerce
    Vision --> VDB[("Vision runs, zones, alerts and heatmaps")]
    Camera["RTSP camera"] --> Vision
```

- **Commerce** owns the transaction ledger, stock and reservations, checkout, orders, loyalty and audit records.
- **Forecasting** owns the historical demand dataset and inventory inputs. It ingests uploaded history and can sync completed sales from Commerce. The Forecasting API uses CPU infrastructure independently of Vision.
- **Vision** owns camera registrations, camera-specific zones and processing runs. A run accepts an upload or RTSP stream, publishes an annotated preview and returns scoped alerts and diagnostics. The API stores the run's normalized camera-coordinate traffic heatmap alongside the run summary.
- **Dashboard** presents three independent API connections. Commerce and Forecasting workflows use their own backends while Store Vision is disconnected.

## FYP report coverage

The **Initial Report (FYP - II)** describes the broader APOSIRA product. The dashboard implements the commerce, demand planning and camera workflows described above. The report also proposes payment provider integration, storefront and marketplace channels, and external fulfilment integrations for future work.

**Final Year Project G1** defines Retail Optima AI. The Forecasting API takes SKU and store histories, evaluates forecasts on held-out history, and calculates restocking measures such as economic order quantity, safety stock and reorder point. The report's broader chain-wide performance targets need deployment-specific measurement.

**Final Project Report G2** defines Store Vision. The hosted Vision workflow supports RTSP and uploads, camera-specific polygon editing, per-run traffic heatmaps and track counts, possible concealment alerts, and saved run and event review. The backend's analytics summary exposes zone occupancy. The image shown in the heatmap is tied to a selected camera run. Cross-camera identity, scheduled hourly and daily aggregate heatmaps, and the report's accuracy and latency targets remain separate validation work.

---

## 1. Local Streamlit directory structure

```text
.
├── aposira/                     # Unified APOSIRA Platform Package
│   ├── app.py                   # Streamlit unified UI & shared navigation
│   ├── commerce.py              # SQLite transactional ledger (products, orders, stock)
│   ├── ui.py                    # Shared APOSIRA design system & theme styling
│   ├── vision_events.py         # Store vision event timeline & durable acknowledgments
│   │
│   ├── forecasting/             # Demand Forecasting & Inventory Optimization
│   │   ├── backend/
│   │   │   ├── config.py        # Forecasting parameters & paths
│   │   │   ├── database.py      # SQLite connection & sample data seeder
│   │   │   ├── main.py          # Standalone FastAPI forecasting service
│   │   │   └── core/
│   │   │       ├── forecasting/ # LightGBM, Prophet, Ensemble, Quantile engines
│   │   │       ├── optimization/# EOQ, safety stock, reorder point, ABC, simulator
│   │   │       ├── pakistan_calendar.py # Local holiday & seasonal adjustments
│   │   │       └── reports.py   # PDF/Excel/CSV export generation
│   │   ├── dashboard/app.py     # Forecasting Streamlit workspace
│   │   ├── data/sample/         # Product, store, and historical sales datasets
│   │   ├── exports/             # Generated export files (.gitkeep)
│   │   ├── models/              # Trained LightGBM/Prophet model artifacts
│   │   └── train_model.py       # Training pipeline
│   │
│   └── vision/                  # Store Vision AI (Computer Vision Pipeline)
│       ├── config/              # YAML configurations (settings, zones, cameras, rules)
│       ├── dashboard/           # Vision dashboard, polygon editor & alerts panel
│       ├── main.py              # Vision pipeline entry point (RTSP/video ingestion)
│       ├── streamlit_app.py     # Vision Streamlit workspace (unified APOSIRA theme)
│       ├── src/
│       │   ├── detector/        # YOLO object detector
│       │   ├── tracker/         # ByteTrack multi-object tracker
│       │   ├── analytics/       # Dwell, queue, heatmap, pose, anomaly scorer
│       │   ├── alerts/          # Event store (30-day retention) & alert manager
│       │   ├── stream/          # Video & RTSP stream manager
│       │   └── utils/           # Face blurring, zone I/O, configuration schema
│       └── tests/               # Vision module unit & synthetic track tests
│
├── tests/                       # Root integration test suite
│   ├── conftest.py              # Pytest fixtures and repository root path setup
│   ├── test_aposira.py          # Commerce ledger, cart, order workflow tests
│   ├── test_api.py              # Forecasting API & validation tests
│   └── test_ui.py               # Streamlit UI simulation & navigation tests
│
├── docs/                        # Architecture & SRS alignment documentation
│   ├── ARCHITECTURE.md          # This system map
│   └── updated-2026-11-04/      # November FYP requirements baseline
│
├── run_aposira.py               # Main launcher (runs unified Streamlit application)
├── run_runpod.sh                # RunPod cloud deployment automation script
├── requirements.txt             # Core application dependencies
└── requirements-ml.txt          # Optional ML/Vision dependencies (YOLO, LightGBM, etc.)
```

---

## 2. Local Streamlit data flow

```mermaid
flowchart TD
    subgraph UI ["User Interface (Streamlit)"]
        Nav["Shared Nav: Org & Branch Scope"]
        POS["POS & Orders"]
        Catalog["Products & Stock Ledger"]
        ForecastUI["Forecasting & Inventory"]
        VisionUI["Store Vision & Timeline"]
    end

    subgraph Commerce ["Commerce Core (aposira/)"]
        CommerceDB[("data/aposira.db\n(Immutable Ledger)")]
        StockAudit["Stock Movement & Audit Log"]
    end

    subgraph Forecasting ["Retail Forecasting (aposira/forecasting/)"]
        DataValidator["Data Validator"]
        Engines["Forecasting Engines\n(Seasonal Naive / LightGBM / Prophet / Ensemble)"]
        Optimizer["Inventory Optimizer\n(EOQ / Safety Stock / ROP / ABC / Simulator)"]
    end

    subgraph Vision ["Store Vision (aposira/vision/)"]
        VideoFeed["Video Stream / RTSP"]
        YOLO["YOLO Detection & ByteTrack"]
        Analytics["Analytics: Dwell / Queue / Anomaly"]
        EventDB[("aposira/vision/data/events.sqlite3\n(30-day Retention)")]
    end

    POS -->|"Write sales atomically"| CommerceDB
    Catalog -->|"Stock reservation & movement"| StockAudit
    CommerceDB -->|"Historical POS sales"| DataValidator
    DataValidator --> Engines
    Engines --> Optimizer
    Optimizer --> ForecastUI

    VideoFeed --> YOLO
    YOLO --> Analytics
    Analytics -->|"Scoped alerts"| EventDB
    EventDB --> VisionUI
```

---

## 3. Local Streamlit storage and scoping

1. **Commerce DB (`data/aposira.db`)**:
   - Manages products, customers, stock movements, order lifecycle, and loyalty.
   - **Immutable Ledger**: Stock levels are computed from transaction history. No updates or deletions.
   - **Tenant Scoping**: All records are scoped by `organization_id` and `branch_id`.

2. **Vision Event Store (`aposira/vision/data/events.sqlite3`)**:
   - Persists detection events, suspicious activities, and alerts.
   - Auto-retention: Events older than 30 days are automatically purged.
   - Scoped by organization and branch.

3. **Forecasting Data (`aposira/forecasting/data/`)**:
   - Accepts POS history or CSV uploads. Requires minimum 6 months of daily records for ML forecasting.

---

## 4. Quick Commands

| Action | Command |
|---|---|
| **Run Unified App** | `python run_aposira.py` |
| **Run Full Test Suite** | `pytest -v` |
| **Run Vision Tests** | `pytest aposira/vision/tests -v` |
| **Start hosted Vision on RunPod** | `bash run_runpod.sh` |
