# Operating APOSIRA Store Vision

[Results and errors](APOSIRA-Vision-results.md) · [Interactive report](APOSIRA-Vision-results.html) · [Trial data](APOSIRA-Vision-runs.csv) · [Earlier preview test](PREVIEW.md) · [API reference](../README.md#api-integration)

## Start here

Use **one camera** for an initial detection check. Use two or four for a capacity demonstration. A moving preview tells you the video arrived. The detector can still miss the few frames where the product changes hands. Always review the recording before acting on an alert.

### Connect an existing installation

1. Open the retail dashboard. In **Connections**, choose the correct organization and branch. The demo uses `my-business` and `main-store`. The [dashboard walkthrough](../../../docs/media/aposira-walkthrough.mp4) also covers sales and forecasting.
2. Under **Store Vision**, paste the HTTPS base address for RunPod HTTP port **8000**, with no route suffix. Enter your organization's private Vision key and click **Connect**. The address is remembered. Re-enter the key after a refresh. Port 8888 is the notebook interface.
3. Click **Enable sound** while the dashboard is in the foreground. Confirm the intended cameras are in **Recent runs**. On a new installation you can start with an empty list.
4. Keep the same camera ID for a fixed viewpoint. Each camera needs a separate ID. A second job using the same camera in the same organization and branch must wait until the first ends.

### Upload a video and calibrate it

1. Choose **Uploaded video**. Select one MP4 of up to 50 MiB. For the sample set, start with `2-bag-18.mp4`. Use `mnnit-demo` as the camera ID and click **Start monitoring**. Check the frame counter and **Run diagnostics**.
2. Select **Inspect** on that camera. Click **Draw a zone**, choose **Shelf**, give it a name, and place at least three corners around the visible merchandise and the shelf edge a shopper can reach. Keep the walking aisle outside the polygon. Save the zone.
3. For the 640 × 480 sample view only, the shelf corners in original pixels were (302,190), (460,190), (525,407) and (293,407), in that order. Use the actual shelf in each new view. Draw checkout and entrance or exit regions separately when evaluating the exit rule.
4. Stop or finish the run, then start a new run on the same ID. Saved zones apply to the next run. Camera-specific zones take precedence over branch defaults. Repeat after changing the camera angle, crop or resolution.
5. Watch **Live alerts** and **Run diagnostics**. Check the product, hand and bag opening around the event frame. Compare against `4-normal-07.mp4`, an ordinary-handling control. An absent alert on a known action is a miss. An alert on ordinary handling is a false positive for that test.
6. Choose **Heatmap** to see activity over the current view. The grid is relative to the busiest cell of this run. Footfall counts distinct tracks. A person who leaves and reappears can acquire another track. **Acknowledge** records that an operator reviewed a flag. It does not label a theft or train the model.

### Monitor several cameras

Select up to four files together and check the file-to-camera mapping **before** clicking **Start monitoring**. With base ID `mnnit-demo`, subsequent IDs are `mnnit-demo-2`, `mnnit-demo-3` and `mnnit-demo-4`. Calibrate each ID even when it shows the same shelf. For mixed sources, start additional RTSP cameras individually using unused IDs.

- **Inspect** changes the selected camera for the detail panel, zones, heatmap and event history.
- **Hide** frees a display tile. That job still consumes compute. Restore it using **Recent runs → Show selected run on wall**.
- **Stop** ends that camera's job. Stop idle sources before judging performance. **Connect** refreshes the list if another operator started a run.
- The wall shows up to four tiles. Compare the detector fps per tile with the preview counter. If the detector samples once per second, it can miss an entire transfer between frames.

### Simulate a compressed RTSP camera

Run the [simulator](../../../video_to_rtsp.py) on the machine reachable by the Vision process. For the following loopback example run it **on the Pod** with the clip there. Use a terminal in the repository root with FFmpeg available. Run one process per port.

```bash
python3 video_to_rtsp.py /path/to/2-bag-18.mp4 --bind 127.0.0.1 --port 18554 --path demo --crf 30 --fps 10
```

Select **RTSP camera**, enter `rtsp://127.0.0.1:18554/demo`, use an idle calibrated ID and click **Start monitoring**. Allow the looping video to play a full pass. Use another port such as 18555 for a second publisher. Stop the Vision jobs before pressing Ctrl+C in the publisher terminals. A laptop's loopback address cannot reach a remote Pod. Use a private route for a physical camera and keep camera credentials out of screenshots and reports. The benchmark used timed, padded clips. This demonstration loops continuously.

## Understand an alert

| Evidence in the event | What to check in the original video |
|---|---|
| `shelf_to_body_motion` | A hand moved from the shelf toward a bag or clothing. Was the hand actually holding merchandise? |
| `package_at_rim` | A moving patch of color disappeared near a bag. Look for a same-colored sleeve or packaging in the background. |
| `item_occlusion_at_rim` | A product became progressively obscured near the rim and the hand withdrew. The pickup may have been missed. Check for a hand passing behind a bag. |
| `item_bag_crossing` | The product was tracked from the shelf across the estimated bag outline before it disappeared. Check the opening, the returning hand and the rest of the footage. |

A bounding box is an estimate of the bag's outline. None of these observations establishes ownership, payment or intent. A clothing alert counts toward the overall review workload but does not count as a bag detection.

## Deploy or update Vision

Only the Vision API and inference need the GPU. Keep the dashboard, Commerce, Forecasting and their own databases on their [CPU hosts](../../../docs/DEPLOYMENT.md). The command below starts the API without a notebook. Use a CUDA PyTorch Pod with persistent storage at `/workspace` and HTTP port 8000. Configure `API_KEYS` privately as `key:organization` and `CORS_ORIGINS` with the exact dashboard origin, including scheme and port. See the [launcher settings](../README.md) for key generation and model selection.

```bash
cd /workspace
git clone --single-branch -b codex/runpod-live-vision https://github.com/UziDev2003/aposira.git aposira-vision
cd aposira-vision
export VISION_BATCH_INFERENCE=0 VISION_CUDA_FP16=0 VISION_COMPACT_CROPS=0
bash run_runpod.sh
```

Run the last command under a supervisor or in a persistent terminal. The launcher uses the Pod's PyTorch, installs the Vision dependencies, checks the weights and starts one API worker. From another terminal check the database and API.

```bash
curl -fsS http://127.0.0.1:8000/api/v1/ready
```

For an existing installation, wait for monitoring jobs to finish or stop them individually. Back up the Vision database and snapshots. In the existing checkout run `git status --short`, `git pull --ff-only origin codex/runpod-live-vision` and `git rev-parse --short HEAD`. Resolve any local changes separately. Restart the same service once with its existing secrets and data paths. Check readiness, reconnect in the dashboard and run an ordinary-handling control. A new Pod ID changes the public address.

SQLite defaults to `/workspace/aposira-vision-data/vision.db`. The data directory also holds snapshots and cached weights. Preserve it across replacements. Use SQLite's backup facility for a live database. Use `VISION_SQLITE_WAL=0` on network storage, or configure a separate Vision PostgreSQL database with `DATABASE_URL`. The API process owns the running jobs and preview buffers. A restart interrupts them, even if their historical data persists.

## API smoke test

Use a private shell and load a single operator key into `VISION_KEY`. Set `VISION_URL` to the base address. These examples use Bash and the demo organization. Replace the IDs together when changing stores.

```bash
api="${VISION_URL%/}/api/v1"
headers=(-H "X-API-Key: $VISION_KEY" -H "X-Organization-Id: my-business" -H "X-Branch-Id: main-store")
curl -fsS "$api/ready"
curl -fsS "${headers[@]}" "$api/runs/live/capabilities"
curl -fsS "${headers[@]}" -F camera_id=mnnit-demo -F 'file=@2-bag-18.mp4' "$api/runs/upload"
```

Copy the returned run identifier into `RUN_ID`. Poll the live response with the new `after` cursor each time. Drain additional pages when `more` is true. Store event IDs if you need to de-duplicate retries.

```bash
curl -fsS "${headers[@]}" "$api/runs/$RUN_ID/live?after=0"
curl -fsS "${headers[@]}" "$api/runs/$RUN_ID/heatmap"
curl -fsS "${headers[@]}" "$api/zones?camera_id=mnnit-demo"
curl -fsS "${headers[@]}" "$api/analytics/summary"
```

## Troubleshooting

| Symptom | First checks |
|---|---|
| Proxy gives 404 or 502 | Check the current Pod ID, exposed port, startup logs and local readiness. During a migration wait for the image and volume. |
| Readiness works but dashboard cannot connect | Check the exact browser origin against CORS, then key, organization and branch. A protected request without a key should fail. |
| Video moves but there are no alerts | Check the saved shelf for that ID, restart the run, inspect detector fps, then retest with just one source. Record the miss even if the preview is smooth. |
| RTSP never starts | Check connectivity from the Pod, stream path and keyframes. Try the longer probe in the [camera settings](../README.md#watch-multiple-feeds). |
| Heatmap is empty | Wait for a processed frame and a tracked person. Older runs may have no saved grid. |
| Upload stops early | Check the 50 MiB limit, browser connection and diagnostics. Retry with a shorter supported MP4. |
| Unexpected alerts | Look at the evidence type and target, review neighboring frames and record ordinary controls separately from positive actions. |

For evaluation, read the [trial report](APOSIRA-Vision-results.md). Download the [interactive HTML](APOSIRA-Vision-results.html) and open it locally to switch evidence filters. The [CSV](APOSIRA-Vision-runs.csv) contains the per-clip measurements. The earlier [browser timing report](PREVIEW.md) and [PoseLift evaluation](../../../docs/VISION-EVALUATION.md) answer different questions and should be read separately.
