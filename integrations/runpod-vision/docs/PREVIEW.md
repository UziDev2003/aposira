# APOSIRA Vision | RunPod validation, 14 December 2026

The live dashboard showed an alert while video was running. Every bag event was classified as shelf-to-body motion with the item unverified. None qualified as a tracked item crossing into a bag. A reviewer should inspect the clip before drawing a conclusion.

## Setup

- RunPod RTX A4000, Vision service with SQLite. Commit [6c4061d](https://github.com/UziDev2003/aposira/commit/6c4061d) adds the preview and item tracking changes. [e0ccc35](https://github.com/UziDev2003/aposira/commit/e0ccc35b00b0ccbcb6032efe2ae3f915d18195ec) removes duplicate final preview rendering. Both are on `codex/runpod-live-vision`.
- Same 45.23 s real recording in every run, 320 × 240, 1,357 frames at 30 fps. Shelf polygon in image pixels (80,54), (140,54), (141,163), (80,163).
- Compressed RTSP used a local FFmpeg and MediaMTX publisher on the Pod, H.264 CRF 30 at 10 fps. The browser received previews through the RunPod proxy. No hardware camera or external camera network was tested.

## Browser preview

Measurements count distinct preview image loads after the first second. The p95 column gives the gap that 95% of measured gaps fell within. Alert time starts at the first image. It includes the video before the action.

| Source and trial | FPS | p95 gap | Longest gap | First bag banner | FPS 5 s before / after |
|---|---:|---:|---:|---:|---:|
| Upload baseline | 9.91 | 151 ms | 874 ms | — | — |
| Upload P1 | 28.28 | 47 ms | 659 ms | 22.88 s | 29.56 / 29.09 |
| Upload P2 | 29.00 | 47 ms | 402 ms | 22.70 s | 26.73 / 29.69 |
| Upload P3, updated UI | 28.66 | 48 ms | 395 ms | 22.19 s | 29.58 / 29.90 |
| RTSP baseline | 9.59 | 150 ms | 917 ms | — | — |
| RTSP P4, updated UI | 9.50 | 120 ms | 402 ms | 15.49 s | 9.79 / 9.65 |

The RTSP browser sample covered the first 307 image loads, roughly 32 seconds, joining mid-clip. The tab was later backgrounded. The full session lasted 293 seconds and recorded five bag alerts around 18, 61, 154, 196 and 242 seconds. The third expected pass had no bag alert. The last partial pass ended near the expected action, so it is excluded from controlled counts. The API marked the run failed when the timed publisher stopped delivering frames. The Vision service remained available.

## Compressed RTSP on the Pod

The client read the binary preview directly from the service and polled events every 250 ms. Arrival times below start at run creation. The first ten frames are excluded from gap statistics. These readings measure server delivery and exclude browser and proxy delays.

| Trial | Bag alert times while running | Frames received | FPS | p95 gap | Longest gap |
|---|---|---:|---:|---:|---:|
| P5 | 22.91 s | 419 | 10.00 | 112 ms | 341 ms |
| P6 | 28.52 s | 422 | 10.00 | 112 ms | 345 ms |
| P7, 137 s continuous | 25.60, 68.01, 119.95 s | 1,328 | 10.00 | 112 ms | 333 ms |

The controlled runs produced a bag-motion alert on 3/3 uploads and 5/5 compressed passes. Item crossings were verified on 0/8. This measures repeatability on a single clip. The longer exploratory session above also had at least one miss. Additional clothing-motion alerts appeared in one upload and twice in the continuous controlled run. They were excluded from the bag counts and may be false positives. The second short run briefly shared the GPU with diagnostics.

## Evidence and limitations

The detector checks for a consistent object near the same wrist from the shelf, movement from above the bag into its bounding box, disappearance and hand withdrawal. A two-dimensional box approximates the opening. This evidence still requires human review.

A separate GPU diagnostic sampled seconds 15–27. The original yielded 55 handbag detections and two cell phone detections. The compressed copy yielded 28 handbag detections and zero merchandise detections. Hand crops added no products in either case. These are repeated frame observations, not counts of distinct items.

At that revision, all 100 backend tests and five frontend tests passed. The item tracker has synthetic positive and negative tests. For field accuracy, label independent clips showing transfers and similar normal actions, including reaching into an empty bag, returning an item, and carrying it past the bag. Use camera footage where the item, hand and bag opening are visible. Score motion alerts and item-level evidence separately on held-out footage, including missed events and false alerts per hour.
