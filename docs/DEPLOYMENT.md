# Deploy APOSIRA services

Deploy the React dashboard, Commerce API and Forecasting API on Railway or equivalent CPU hosting. Deploy the Vision API and camera worker on RunPod. When the Pod is stopped, the dashboard can still handle products, sales, orders, customers, forecasting and inventory planning.

## Commerce and Forecasting on Railway

1. Create two services from the repository branch you want to deploy. Set the root directory of each service to `/integrations/runpod-vision` so the build can access the shared `apocore` package. Set `RAILWAY_DOCKERFILE_PATH` to `services/commerce/Dockerfile` for Commerce and `services/forecasting/Dockerfile` for Forecasting. [Railway monorepo setup](https://docs.railway.com/deployments/monorepo) and [custom Dockerfile paths](https://docs.railway.com/builds/dockerfiles)
2. Configure each service's `DATABASE_URL` with its own PostgreSQL connection. Set Forecasting's `COMMERCE_API_URL` to the Commerce base URL if you use **Sync sales**. Give the URL without `/api/v1` because Forecasting adds the API path. A private service URL works when both services share the same Railway environment. [Railway domains and private networking](https://docs.railway.com/networking/domains/working-with-domains)
3. Set `CORS_ORIGINS` on both services to the exact dashboard origin. Set the readiness check to `/api/v1/ready` and point public API traffic at the configured `PORT`, which defaults to 8000 in the API images. The current browser connections to Commerce and Forecasting are intended for demo data. Put real store data behind an access layer designed for those APIs.
4. Open each service's `/api/v1/ready` and check that the database status is `up`. The existing demo endpoints are available through the presets in **Connections**. [Commerce readiness](https://aposira-commerce-production.up.railway.app/api/v1/ready) and [Forecasting readiness](https://aposira-forecasting-production.up.railway.app/api/v1/ready)

From `integrations/runpod-vision`, you can also build either service for an independent CPU host.

```bash
docker build -f services/commerce/Dockerfile -t aposira-commerce .
docker build -f services/forecasting/Dockerfile -t aposira-forecasting .
```

For a local demonstration, run the CPU stack from the repository root. It includes the dashboard at `http://localhost:3000`, separate Commerce and Forecasting PostgreSQL databases, and their API gateway at `http://localhost:8080`.

```bash
cd integrations/runpod-vision
docker compose -f compose.cpu.yml up --build
```

Use the **Local Docker** preset in **Connections** for the two gateway URLs. Upload sales history or sync completed demo sales to try forecasting.

## Dashboard on Railway or a static host

For Railway, add a separate dashboard service and choose `/integrations/runpod-vision/frontend` as its root directory. Use its included `Dockerfile`. The dashboard serves HTTP on the platform's `PORT` with 3000 as the default. For a static host, run `npm ci` and `npm run build` from that directory, then publish `dist`. [Dashboard build and hosting](../integrations/runpod-vision/frontend/README.md)

Open **Connections** in the dashboard and save the Commerce and Forecasting base URLs and the organization and branch. Use the dashboard's own HTTPS origin when configuring CORS for all three APIs. Provision the two Railway databases independently from Vision storage. The dashboard consumes HTTP APIs and has no database of its own.

## Vision on RunPod

Use a GPU Pod with CUDA-enabled PyTorch and torchvision. Expose HTTP port 8000, mount persistent storage at `/workspace`, and run `bash run_runpod.sh` from the repository root. Set the organization-scoped `API_KEYS` and your dashboard origin in `CORS_ORIGINS` before startup. Vision's default SQLite file is `/workspace/aposira-vision-data/vision.db`. Set Vision's `DATABASE_URL` separately if using PostgreSQL. [Vision launcher and API keys](../integrations/runpod-vision/README.md) and [RunPod HTTP proxy](https://docs.runpod.io/pods/configuration/expose-ports)

Open **Store Vision** in the dashboard. Enter the Pod's port 8000 HTTPS base URL and a Vision API key for the selected organization. The Pod must be able to connect to each configured RTSP camera. Use the HTTPS proxy for browser requests to the API and the camera's RTSP URL as the feed source. [Operator quick start](QUICKSTART.md)

## Verify each host

- With Vision offline, open the dashboard and verify that Commerce and Forecasting connections are ready. In a demo workspace, check a stock movement, sale, and forecast.
- With Vision online, confirm the Vision readiness endpoint, connect in **Store Vision**, and start an uploaded-video or RTSP run. Draw and save a zone, restart the run with the same camera ID, open **Heatmap**, and verify that live preview and the review alert display independently.
- Reopen a completed run and compare the saved alert and heatmap with the values seen before stopping the run. Preserve the Vision database and any evidence files needed for review when replacing the Pod.
