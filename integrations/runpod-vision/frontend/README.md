# APOSIRA Retail Workspace

A standalone React + TypeScript frontend for APOSIRA Commerce, Forecasting and Store Vision. See the [dashboard quick start](../../../docs/QUICKSTART.md) and the [full deployment guide](../../../docs/DEPLOYMENT.md).

## Run locally

Requires Node.js 22 or later.

```powershell
cd integrations/runpod-vision/frontend
npm ci
npm run dev
```

Open http://localhost:5173. Localhost defaults to the Docker gateway at `http://localhost:8080/commerce` and `http://localhost:8080/forecasting`. In **Connections**, use the Railway preset to connect to the hosted services. Connection choices persist only in your browser. Organization and branch default to `my-business` / `main-store`.

```powershell
npm run build
npm run preview
```

The static production files are in `dist`. They can be hosted on any static host. `.openai/hosting.json` binds the private Sites publication. No database password or GitHub credential belongs in this frontend.

For Railway, set the service root to `/integrations/runpod-vision/frontend` and use the included Dockerfile. You can also build with `npm ci && npm run build` and start with `npm start`. The server binds to `0.0.0.0` and Railway's `PORT` variable (default 3000). Generate a frontend HTTP domain targeting that port. The frontend uses independent service APIs. `npm test` checks money conversion, URL validation, request scope, and error propagation.

## Screens and data flow

- **Overview:** completed sales across the 200 most recent branch orders, a 14-day revenue chart, open fulfilment, available stock, and low-stock attention. Figures are calculated from API responses; there are no fabricated dashboard statistics.
- **Products & stock:** organization catalog, PKR prices and costs, branch stock/reservations, product upsert, and signed stock movements with unique retry references.
- **Point of sale:** searchable product cards, stock-limited basket, optional customer, sales channel/payment method, explicit payment confirmation, idempotent order creation, JSON receipts. Money is converted into integer paisa before writes. POS completes immediately; delivery channels reserve stock.
- **Orders:** filter/search, line items, receipts, permitted status transitions, rider, delivery proof, and COD collection requirements.
- **Customers:** customer creation and accumulated loyalty points from the API.
- **Demand forecasting:** CSV/JSON upload, commerce sync, history chart, 7/14/30-day forecasts, automatic selection, seasonal/mean/TSB/boosted Poisson/LightGBM/Prophet/blend options, error metrics, bounds, CSV/Excel/PDF exports. Forecast dates follow the latest recorded history, rather than the current calendar date.
- **Inventory planning:** current-stock/service-level inputs, EOQ, safety stock, reorder point, days of supply, recommended quantity, exports, and ABC classification.
- **Store Vision:** video uploads, live RTSP and preview, per-run traffic heatmap and track count, camera-specific zone editor, and **Possible Concealment** alerts for review.
- **Activity log:** recorded audit events and CSV export.
- **Connections:** editable API service roots, organization/branch scope, stock threshold, saved connection health checks, and documentation links.

Commerce records persist in its PostgreSQL database. Forecasting uses a separate database and its own SKU/store identifiers. Organization headers scope commerce only; forecasting is not tenant-isolated by this UI. Uploaded sales do not create product cost or store metadata: enter their identifiers manually if absent from the suggestions. Inventory recommendations require product cost/lead-time metadata in the forecast service. Prediction pipeline 2.0 requires at least 56 continuous daily observations, with explicit warnings for short histories and validation horizons. Missing history, models, or metadata are reported as API errors.

No sample data is loaded automatically, and no destructive sample-reset control is included. CSV template rows are examples, not enough history for forecasting.

## API configuration

Hosted service roots:

- https://aposira-commerce-production.up.railway.app
- https://aposira-forecasting-production.up.railway.app

The client appends `/api/v1`. Commerce requests send `X-Organization-Id` and `X-Branch-Id`. Browser requests require matching backend CORS configuration. The current API deployments allow cross-origin requests and do not enforce authentication; use demo data until server-side access controls are implemented. Private frontend hosting does not protect the separately exposed APIs.

The Railway services own their database connection strings. Store Vision accepts its RunPod API base URL and organization-scoped key in the dashboard. Use the frontend's exact origin in the Vision API's `CORS_ORIGINS`. The other dashboard sections remain available while Vision is disconnected.

## Validation

The production build runs TypeScript checking. Browser checks exercise product/customer creation, stock receipt, POS checkout, reports, forecast generation, inventory recommendations, and responsive navigation against real local services in the `frontend-qa` / `qa-store` commerce scope. Hosted health/CORS and read endpoints are checked separately. Local sample history is used without replacing it.

## Layout

`src/api.ts` holds HTTP/error handling, connection defaults, PKR conversion, and downloads. `src/types.ts` models API records. `src/App.tsx` implements the workspace screens and forms. `src/styles.css` defines the responsive design. API bases and workspace selection live in browser local storage; business records remain in the backend.

## Prediction pipeline 2.0

Demand forecasting now includes Pakistan weather locations, an attributed PBS weekly SPI scraper, historical Open-Meteo weather, six-hour source caching, adjustable nominal intervals, model comparison, separate calibration and final test evidence, and saved-run restoration. Enable weather only when the location matches the analytics store. PBS values are context and never become fabricated sales. Historical weather features use a seven-day availability lag. Commercial use needs suitable weather provider access. The backend must be updated to prediction pipeline 2.0 before publishing this frontend.
