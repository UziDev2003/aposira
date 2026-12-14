# APOSIRA Store Vision on RunPod

[Operator guide](docs/OPERATIONS.md) · [Camera benchmark and false positives](docs/APOSIRA-Vision-results.md) · [Browser preview measurements](docs/PREVIEW.md)

[Dashboard quick start and video](../../docs/QUICKSTART.md) · [Full deployment guide](../../docs/DEPLOYMENT.md)

RunPod runs the Vision API and inference worker. The separately hosted dashboard connects to it when an operator opens **Store Vision**. The dashboard, Commerce and Forecasting run independently on CPU hosting. Vision stores its run history, zone definitions, heatmaps, alerts and acknowledgements in its own database.

The worker commits alerts immediately. The dashboard polls again 250 ms after each successful response and streams the preview separately at up to 30 fps. Camera inference takes the latest available frame. Uploads with a valid frame rate play on their media clock with a four-frame inference buffer. When the buffer overflows, analysis skips ahead to stay current. A brief action can be missed. Upload progress reports the source position. Use **Enable sound** during monitoring for an audible review alert.

The strongest review event, `item_bag_crossing`, requires a detected product near the same wrist from a shelf, matching appearance and size, an approach from above a detected bag, repeated observations inside its outline, then disappearance and hand withdrawal while the bag stays visible. This check runs independently of the motion alert cooldown. A single view cannot prove depth, intent or payment. `visible_item_trajectory` indicates that the item became obscured. `shelf_to_body_motion` indicates hand movement only. Neither establishes bag entry. Small or unsupported products may never be detected.

Vision tracks visible shelf items separately and checks for a return to the shelf before raising a concealment alert. It also reviews observed wrist motion from a calibrated shelf to a pocket or detected bag when the item itself is too small to track. The motion alert is marked for review and identifies its evidence in the event details. See the [PoseLift evaluation and examples](../../docs/VISION-EVALUATION.md) for the compressed-video checks, model comparison and limitations.

## 1. Start Vision on the GPU Pod

In RunPod, add **8000** to the Pod's HTTP ports. Use a GPU image with CUDA-enabled PyTorch and compatible torchvision installed. [RunPod port setup](https://docs.runpod.io/pods/configuration/expose-ports)

From the Pod terminal, clone the deployment branch. Set the dashboard origin to your actual HTTPS dashboard URL, with no path or trailing slash. Store the Vision key in your deployment secrets and reuse it after restarting the worker.

```bash
cd /workspace
git clone --single-branch --branch codex/runpod-live-vision https://github.com/UziDev2003/aposira.git aposira-vision-release
cd /workspace/aposira-vision-release
export API_KEYS='<vision-key>:my-business'
export CORS_ORIGINS='https://your-dashboard.example'
bash run_runpod.sh
```

Generate a fresh Vision key with `python3 -c 'import secrets; print(secrets.token_urlsafe(32))'`. Replace `my-business` when your organization differs. To use multiple dashboard origins, separate them with commas. Run the launcher in your Pod supervisor or a persistent terminal session such as `tmux`.

The launcher reuses the Pod's PyTorch installation and caches the virtual environment on `/workspace`. Before the API starts, it downloads and verifies `yolo26m.pt` and `yolo26s-pose.pt` in the persistent weights directory. Later launches reuse those files. Set `VISION_MODEL_PATH` to an absolute path with a distinct filename for a custom compatible detector. Class filters expect COCO class IDs.

The default pair matches the previous compressed RTSP setup. Set `VISION_POSE_MODEL=yolo26m-pose.pt` before starting to try the larger, slower model. Set `VISION_POSE_WEIGHTS_DIR` to override the pose cache location. The bundled temporal model runs inside Vision using existing pose observations.

Use your Pod's connection URL for port 8000. For example, if the Pod ID is `abc123`, the Vision API base URL is `https://abc123-8000.proxy.runpod.net`. Port 8888 serves JupyterLab. Check the Vision API and its database using the public readiness probe.

```bash
curl -fsS https://YOUR_POD_ID-8000.proxy.runpod.net/api/v1/ready
```

The default database is `/workspace/aposira-vision-data/vision.db` on the Pod volume. For PostgreSQL, set `DATABASE_URL` before launch using a `postgresql+psycopg://` URL and a Vision database. Run one API worker against this database because active jobs and preview frames are held in that process. A service restart marks unfinished jobs as interrupted. Event snapshots are stored on the Pod volume in `aposira-vision-data/snapshots`.

## 2. Connect the dashboard

Open your [separately hosted or local dashboard](frontend/README.md). In **Connections**, set the organization and branch to match the store you want to monitor. The defaults are `my-business` and `main-store`.

Open **Store Vision**, enter the port 8000 HTTPS base URL and your Vision API key, and click **Connect**. The dashboard remembers the URL. Enter the key again after refreshing the browser.

## 3. Review a video or live camera

### Watch multiple feeds

Choose up to four videos at once, each up to 50 MiB. With camera ID `aisle`, the upload list shows `aisle`, `aisle-2`, `aisle-3` and `aisle-4`. Check the mappings before starting. Use a consistent order to reuse camera-specific zones. To mix video and RTSP, start each additional RTSP URL under a different camera ID. Each source has its own worker and preview. One camera ID can have only one active run per organization and branch.

**Inspect** selects the camera for the full alert list, heatmap and zone editor. **Hide** removes the tile while monitoring continues. Use **Recent runs** and **Show selected run on wall** to restore it. **Stop** ends only that job. **Connect** refreshes the active list after an external client adds cameras. Each tile shows the preview frame number and the average detector speed separately. A low detector rate can miss a brief action even if playback looks smooth. The wall limit is a display limit. Each additional camera consumes GPU time and can lower detection sampling rates even when previews remain smooth.

For a single-host local SQLite file, the RunPod launcher enables write-ahead logging on recognized local filesystems. Set `VISION_SQLITE_WAL=0` on network storage and use PostgreSQL for concurrent workloads there.

By default each camera uses an independent predictor. Set `VISION_BATCH_INFERENCE=1` on CUDA to warm the configured models once and combine compatible requests. This can lower memory use but may reduce the rate of hand observations. The camera trackers remain independent. Set `VISION_CPU_THREADS` if you need to cap OpenMP and BLAS thread pools.

In a small test with 640 × 480 staged footage, four previews could run at the source frame rate while detection missed the actions. Validate each camera count on your hardware with ordinary handling and known bag transfers before relying on alerts. Use a separate ID for every camera and verify its shelf calibration.

For faster inference on supported GPUs, set `VISION_CUDA_FP16=1` with batching enabled. Set `VISION_COMPACT_CROPS=1` to evaluate wrist crops at 320 pixels and shopper crops at 448 pixels while keeping the full image pass at 640. Validate the tradeoff on your own cameras. Smaller crops and reduced precision can change detections. Set both values to `0` to restore full precision and full-size crops.

The launcher uses a 200 ms FFmpeg analysis budget and a 32 KiB probe to reduce startup delay when several RTSP cameras connect together. A camera can still take longer to send its first keyframe. For cameras that need a longer probe, set `OPENCV_FFMPEG_CAPTURE_OPTIONS='rtsp_transport;tcp'` before starting Vision.

### Interpret the evidence

| Evidence | What the camera showed |
|---|---|
| `shelf_to_body_motion` | Wrist motion only. No merchandise was verified. |
| `package_at_rim` | A distinctive patch moved with a hand from a display toward the rim and disappeared. Similar colors can be confused. |
| `item_occlusion_at_rim` | A detected item became progressively obscured near the bag after a shelf reach. The detector may have missed the pickup. |
| `item_bag_crossing` | A product was tracked from the shelf down across the bag outline and the hand withdrew without the visible item. |

All four require review. A two-dimensional camera cannot establish intent, ownership or payment. Evaluate these levels separately with positive clips and ordinary shopping controls. Count each clip once at a given evidence level, even when multiple events fire.

### Calibrate the camera

1. Start a run to get a camera frame, then click **Draw a zone**. Place at least three points on the paused preview and save the named polygon. Draw **Shelf** regions around visible merchandise. For unpaid exit, also mark the checkout and entrance or exit. Camera-specific zones apply on the next run and supersede older branch-wide defaults for that camera.
2. Choose **Uploaded video** and select a clip up to 50 MiB, or choose **RTSP camera** and enter a stream address reachable from the Pod. For a clip served as RTSP from your laptop, use a network route from the Pod to the laptop's RTSP server. The Pod's `localhost` refers to the Pod itself.
3. Click **Start monitoring** and watch **Live preview**, **Live alerts** and **Run diagnostics**. Uploads play once on the media clock. The preview and detector run independently, so the detector can skip frames under load. RTSP jobs keep processing until stopped or until the camera stops delivering frames.
4. For calibration, use a clip where a recognizable product moves from the shelf toward a bag or torso and disappears while the person stays visible. The rule waits for consecutive evidence before flagging the event. Compare with a clip showing ordinary handling and returning the item. Flags are review requests. Detector accuracy depends on the merchandise class, camera view and zone placement.
5. Select **Heatmap** in **Live preview** to see where tracked people were detected during the run. The heatmap updates during processing and the database keeps the latest result. If a preview image is available, the dashboard overlays the cells on it. Otherwise it displays a standalone grid. See [heatmap and zone controls](../../docs/QUICKSTART.md#4-view-store-traffic-on-the-heatmap).
6. Click **Acknowledge** after reviewing a flag. To reconnect after closing the dashboard, connect again and select the run under **Recent runs**. Alerts and run diagnostics persist. The running service keeps preview frames in memory.

## API integration

Readiness is public. For the routes below, prepend `/api/v1` and send `X-API-Key`, `X-Organization-Id` and `X-Branch-Id`. The API key is scoped to its organization. Only share it with authorized Vision operators.

- `GET /runs/live/capabilities` returns the live API version, upload limit and available preview and heatmap capabilities.
- `POST /runs/upload` accepts multipart fields `camera_id` and `file`. It returns HTTP 202 and a `run_id`.
- `POST /cameras` registers a camera. `POST /runs` starts a registered RTSP camera using `organization_id`, `branch_id`, `camera_id`, `source_type: "rtsp"` and `source_url`.
- `GET /runs/{run_id}/live?after=0` returns the job status, frames processed, diagnostics, recent preview frame number and events after the given cursor. Use the response's `after` value for the next poll. Fetch again promptly when `more` is true.
- `GET /runs/{run_id}/preview` returns the latest annotated JPEG. Request it when `preview_frame` changes.
- `GET /runs/{run_id}/preview/stream` stays open until the run ends or the client disconnects. Each frame starts with a 4-byte unsigned big-endian JPEG length. The dashboard briefly buffers network bursts, reconnects on idle connections and falls back to JPEG snapshots.
- `GET /runs/{run_id}/heatmap` returns the run and camera IDs plus the traffic grid. `heatmap.values` contains 18 rows of 32 cells, ordered top to bottom and left to right. Each value ranges from 0 to 1 relative to the busiest cell. `footfall` counts distinct track IDs and `coverage` is the occupied fraction of grid cells. Runs saved before heatmap collection and runs awaiting their first frame return `heatmap: null`.
- `POST /events/{event_id}/acknowledge` stores the acknowledgement. `POST /runs/{run_id}/stop` requests that the current run end.
- `GET /zones?camera_id=CAMERA` lists the camera's effective zones. `POST /zones` creates or updates a polygon given `organization_id`, `branch_id`, `zone_id`, optional `camera_id`, `name`, `zone_type` and `polygon` as original-frame pixel-coordinate pairs. The live feed returns original dimensions as `preview_size`.
- `GET /analytics/summary` returns branch camera, zone and event totals and metrics from the latest completed run, including footfall and zone occupancy.

RunPod's HTTP proxy applies a request timeout. The API uses short-lived polling requests after an upload or RTSP start. For large videos on slow connections, use a shorter clip or a Pod-reachable RTSP stream. [RunPod proxy behavior](https://docs.runpod.io/pods/configuration/expose-ports)
