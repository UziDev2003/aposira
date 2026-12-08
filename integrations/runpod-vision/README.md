# APOSIRA Store Vision on RunPod

[Dashboard quick start and video](../../docs/QUICKSTART.md)

The retail dashboard connects directly to the Vision API on a GPU Pod. Commerce and forecasting keep their current connections. Vision stores the run history, zone definitions, alerts and acknowledgements in its own database.

When the concealment rule raises a flag, the worker commits the event immediately. The dashboard checks for new events approximately every second. The RTSP preview streams separately, using the newest camera frames at up to approximately 15 frames per second. If inference falls behind, it moves to the latest frame. Uploaded videos still analyze every frame. Use **Enable sound** during the monitoring session for an audible review alert.

Vision tracks visible shelf items separately and checks for a return to the shelf before raising a concealment alert. It also reviews observed wrist motion from a calibrated shelf to a pocket or detected bag when the item itself is too small to track. The motion alert is marked for review and identifies its evidence in the event details. The YOLO pose weights download on first use or can be provided in `VISION_POSE_WEIGHTS_DIR`.

## 1. Start Vision on the GPU Pod

In RunPod, add **8000** to the Pod's HTTP ports. Use a GPU image with CUDA-enabled PyTorch and compatible torchvision installed. [RunPod port setup](https://docs.runpod.io/pods/configuration/expose-ports)

From the Pod terminal, clone the deployment branch into its own directory and build the dashboard with Node.js 22.

```bash
cd /workspace
git clone --single-branch --branch codex/runpod-live-vision https://github.com/UziDev2003/aposira.git aposira-vision-release
cd /workspace/aposira-vision-release/integrations/runpod-vision
npm --prefix frontend ci
npm --prefix frontend run build
```

If you have the prebuilt ZIP, extract it into a new directory on `/workspace` and run the following from that directory instead.

```bash
VISION_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export API_KEYS="${VISION_KEY}:my-business"
export CORS_ORIGINS='http://localhost:3000,http://localhost:5173'
printf 'Vision API key for your dashboard: %s\n' "$VISION_KEY"
APOSIRA_SERVE_DASHBOARD=1 bash services/vision/run_runpod.sh
```

Copy the generated key into your private dashboard session. Replace `my-business` if your workspace's organization differs. For a hosted dashboard, append its exact HTTPS origin to `CORS_ORIGINS` and restart Vision. Enter origins without trailing slashes. Keep the terminal session running, or run the same commands in `tmux` on the Pod. Reuse the same `API_KEYS` value when restarting so operators can reconnect.

The launcher reuses the Pod's PyTorch installation and caches the virtual environment on `/workspace`. The first inference run may download YOLOv8 weights. You can set `VISION_MODEL_PATH` to an absolute path on the Pod to use existing compatible weights. The default class filters use COCO class IDs.

The compressed RTSP validation used `yolo26m.pt` for objects and `yolo26s-pose.pt` for wrists. To reproduce that setup, point `VISION_MODEL_PATH` to the downloaded `yolo26m.pt` and set `VISION_POSE_WEIGHTS_DIR` to the directory containing `yolo26s-pose.pt` before launching.

Use your Pod's connection URL for port 8000. For example, if the Pod ID is `abc123`, the Vision API base URL is `https://abc123-8000.proxy.runpod.net`. Port 8888 serves JupyterLab. Check the Vision API and its database using the public readiness probe.

```bash
curl -fsS https://YOUR_POD_ID-8000.proxy.runpod.net/api/v1/ready
```

The default database is `/workspace/aposira-vision-data/vision.db` on the Pod volume. For PostgreSQL, set `DATABASE_URL` before launch using a `postgresql+psycopg://` URL and a Vision database. Run one API worker against this database because active jobs and preview frames are held in that process. A service restart marks unfinished jobs as interrupted. Event snapshots are stored on the Pod volume in `aposira-vision-data/snapshots`.

## 2. Start the updated dashboard

To serve the updated dashboard from the same Pod, set `APOSIRA_SERVE_DASHBOARD=1` when you launch Vision. Open `https://YOUR_POD_ID-8000.proxy.runpod.net/dashboard#vision` and use the same HTTPS origin without `/dashboard` as the Vision API URL. This uses the existing HTTP port. Enter the Vision key in the dashboard; it is never included in the frontend bundle. The same-origin dashboard does not need a CORS entry.

For a local dashboard, use the instructions below.

Extract the zip on your computer. From the extracted `frontend` folder, run the following with Node.js 22. The package includes the production dashboard in `frontend/dist`.

```bash
node server.mjs
```

Open [Store Vision](http://localhost:3000/#vision). If you want to rebuild the dashboard after source edits, run `npm ci` followed by `npm run build`. You can also deploy the `frontend` directory as a Docker service using its included Dockerfile. Add that service's public origin to the Pod's `CORS_ORIGINS`.

In **Connections**, set the organization and branch to match the store you want to monitor. The defaults are `my-business` and `main-store`. Set the commerce and forecasting URLs there if you also want to use the Railway services from the local dashboard.

Open **Store Vision**, enter the port 8000 HTTPS base URL and the generated key, and click **Connect**. The dashboard remembers the URL. Enter the key again after refreshing the browser.

## 3. Review a video or live camera

1. Start a run to get a camera frame, then click **Draw a zone**. Place at least three points on the paused preview and save the named polygon. Draw **Shelf** regions around visible merchandise. For unpaid exit, also mark the checkout and entrance or exit. Camera-specific zones apply on the next run and supersede older branch-wide defaults for that camera.
2. Choose **Uploaded video** and select a clip up to 50 MiB, or choose **RTSP camera** and enter a stream address reachable from the Pod. For a clip served as RTSP from your laptop, use a network route from the Pod to the laptop's RTSP server. The Pod's `localhost` refers to the Pod itself.
3. Click **Start monitoring** and watch **Live preview**, **Live alerts** and **Run diagnostics**. Uploaded clips play through once, at the speed the worker can analyze them. RTSP jobs keep processing until stopped or until the camera stops delivering frames.
4. For calibration, use a clip where a recognizable product moves from the shelf toward a bag or torso and disappears while the person stays visible. The rule waits for consecutive evidence before flagging the event. Compare with a clip showing ordinary handling and returning the item. Flags are review requests. Detector accuracy depends on the merchandise class, camera view and zone placement.
5. Click **Acknowledge** after reviewing a flag. To reconnect after closing the dashboard, connect again and select the run under **Recent runs**. Alerts and run diagnostics persist. Preview frames are held in memory.

## API integration

Readiness is public. For the routes below, prepend `/api/v1` and send `X-API-Key`, `X-Organization-Id` and `X-Branch-Id`. The API key is scoped to its organization. Only share it with authorized Vision operators.

- `GET /runs/live/capabilities` returns the live API version and upload limit.
- `POST /runs/upload` accepts multipart fields `camera_id` and `file`. It returns HTTP 202 and a `run_id`.
- `POST /cameras` registers a camera. `POST /runs` starts a registered RTSP camera using `organization_id`, `branch_id`, `camera_id`, `source_type: "rtsp"` and `source_url`.
- `GET /runs/{run_id}/live?after=0` returns the job status, frames processed, diagnostics, recent preview frame number and events after the given cursor. Use the response's `after` value for the next poll. Fetch again promptly when `more` is true.
- `GET /runs/{run_id}/preview` returns the latest annotated JPEG. Request it when `preview_frame` changes.
- `GET /runs/{run_id}/preview/stream` delivers preview frames in ~30-second connections. Each frame starts with a 4-byte unsigned big-endian JPEG length. The dashboard reconnects and falls back to the JPEG endpoint if necessary.
- `POST /events/{event_id}/acknowledge` stores the acknowledgement. `POST /runs/{run_id}/stop` requests that the current run end.
- `GET /zones?camera_id=CAMERA` lists the camera's effective zones. `POST /zones` creates or updates a polygon given `organization_id`, `branch_id`, `zone_id`, optional `camera_id`, `name`, `zone_type` and `polygon` as original-frame pixel-coordinate pairs. The live feed returns original dimensions as `preview_size`.

RunPod's HTTP proxy applies a request timeout. The API uses short-lived polling requests after an upload or RTSP start. For large videos on slow connections, use a shorter clip or a Pod-reachable RTSP stream. [RunPod proxy behavior](https://docs.runpod.io/pods/configuration/expose-ports)
