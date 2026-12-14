# APOSIRA dashboard quick start

[Watch the walkthrough](media/aposira-walkthrough.mp4) · [Captions](media/aposira-walkthrough.vtt) · [Deployment guide](DEPLOYMENT.md)

The 3:34 walkthrough uses a sample workspace and includes narration and on-screen captions. Use the written steps below for the Heatmap control introduced after the recording.

- **0:15** Connect the workspace
- **0:33** Manage products and sales
- **0:50** Generate a demand forecast
- **1:13** Connect Store Vision to RunPod
- **1:31** Analyze an uploaded clip
- **1:46** Draw and save a shelf zone
- **2:06** Monitor an RTSP camera
- **2:22** Replay a clip over compressed RTSP
- **2:48** Review and acknowledge an alert
- **3:11** Troubleshoot and find deployment details

## 1. Connect the workspace

Open the separately hosted dashboard URL shared by your administrator. In **Connections**, enter the Commerce and Forecasting API base URLs, select the organization and branch for your store, and click **Save connections**. Use **Test saved connections** to confirm that the services respond. Commerce, Forecasting and Inventory Planning are available independently of the Vision Pod.

| Screen | Typical workflow |
| --- | --- |
| **Products & stock** | Add a product and record opening stock or a receipt. Use a unique reference for each stock movement. |
| **Point of sale** and **Orders** | Add products to the basket, confirm the payment, then complete the sale. Use **Orders** to review records, download receipts, and progress fulfilment. |
| **Customers** and **Activity log** | Register customers, review loyalty balances, and inspect recorded changes. |
| **Demand forecasting** | Upload CSV/JSON sales history or sync completed commerce sales. Select the SKU and store, choose a horizon, generate a forecast, then review validation metrics and uncertainty before export. |
| **Inventory planning** | Enter stock and lead-time information, then review reorder recommendations for the selected product and store. |

The Commerce, Forecasting and Vision services own their respective databases. The **Connections** settings select API endpoints and store scope.

## 2. Connect Store Vision and get a preview

To demonstrate the motion model without connecting a camera, expand **Motion examples · PoseLift**. Select a public sequence and drag the slider to compare the green score with the amber event labels. **Jump to peak** finds the highest-scoring frame. These examples never create live alerts. [How to interpret the results](VISION-EVALUATION.md)

1. Open **Store Vision**. Enter the RunPod port **8000** HTTPS base URL, such as `https://YOUR_POD_ID-8000.proxy.runpod.net`, and the Vision API key shared by your administrator. Use the base URL on its own. Click **Connect**.
2. For a file, choose **Uploaded video**, set a **Camera ID**, and select a video up to **50 MiB**. Click **Start monitoring**. The upload is analyzed once and you can watch results while processing continues.
3. For a camera, choose **RTSP camera**, enter the **Camera ID** and the RTSP URL that the Pod can reach, and click **Start monitoring**. This run continues until you click **Stop run** or the stream ends.

The dashboard remembers the Vision base URL. Re-enter the key after refreshing the page. Share the key privately with authorized operators.

## 3. Draw shelf zones for each camera

1. Once the first preview appears, click **Draw a zone** to pause a frame. Click at least three corners around the area. Use **Undo point** to correct a corner or **Polygon points** to edit its pixel coordinates.
2. Give the zone a name and select its type. Use **Shelf** for a merchandise display. Use **Checkout** and **Entrance or exit** for unpaid-exit review, or **Restricted** for staff-only areas. Click **Save zone**.
3. Click a named zone below the preview to edit it. Saving a branch-default zone from a camera preview creates a camera-specific copy. Start a new run with the same **Camera ID** to apply the changes. Review the polygons when the camera view or video aspect ratio changes.

## 4. View store traffic on the heatmap

1. Select an active or completed run under **Recent runs**.
2. Click **Heatmap** in **Live preview**. Warmer cells show more tracked person positions accumulated during the run. If the camera image is unavailable, the dashboard displays the same traffic data as a standalone grid.
3. Use the tracked-people count and grid coverage to interpret the map. The count uses distinct track IDs within the selected run. Tracking interruptions can split one person into multiple IDs. The intensity scale is relative to the busiest cell in that run.

Heatmaps from recorded runs remain selectable after a Vision restart. Older runs with no stored heatmap still appear in the run list. Start a new run when you need a heatmap for that camera.

## 5. Replay a video over compressed RTSP

Use Python and FFmpeg on the machine publishing the stream. On the same RunPod as the Vision API, run this from the repository root with a video you are authorized to use.

```bash
python3 video_to_rtsp.py /workspace/demo.mp4 --fps 10 --crf 23 --duration 60
```

When the terminal reports **RTSP stream ready**, paste `rtsp://127.0.0.1:8554/store` into the **RTSP URL** field. The helper loops the clip at normal speed. Keep it running during the test. Use `--crf 30` for a more compressed H.264 replay, or omit `--duration` to loop until you stop the helper with `Ctrl+C`.

For a physical camera, use its RTSP URL and confirm that the RunPod worker can reach it over your network. `127.0.0.1` refers to the Pod when the worker is running there.

## 6. Review and troubleshoot

- **Review requested** and **Live alerts** show possible concealment while a run is active. Use **Enable sound** for an audible cue. Review the video and then click **Acknowledge**. A flag is a request for review.
- **Recent runs** lets you reopen a run and review its saved alerts and heatmap. The database retains alert records and acknowledgements. The running service keeps the latest preview in memory.
- **Connection error** means you should check the port 8000 base URL, organization, key and Pod readiness. From a terminal, check `curl -fsS https://YOUR_POD_ID-8000.proxy.runpod.net/api/v1/ready`.
- **Preview missing** means you should check **Run diagnostics**, the RTSP publisher log, and camera reachability from the Pod.
- **Alert missing** means you should check the camera ID and shelf polygon first, restart the run, then review how clearly the camera shows the product, wrist and bag.

The RunPod validation replay used 320 × 240 CCTV footage at 10 fps. The bag alert appeared during playback at H.264 CRF 23 and 30. Delivered preview speed stayed near 10 fps in both runs. [CCTV benchmark annotations](https://huggingface.co/datasets/7xiang/VAU-Bench/blob/main/test_ucf_crime.csv)
