# Evaluating possible concealment in APOSIRA

## What operators see

Open **Store Vision → Motion examples · PoseLift** on the dashboard. Select a sequence, drag the frame slider or choose **Jump to peak**. The green line shows APOSIRA's motion ranking. Amber bands show the event intervals marked by the dataset authors. Try `01_0222` for a labeled event and `03_0247` for a high score during ordinary shopping. The examples work without an API key or a running GPU. They never enter store history.

For live monitoring, draw a **Shelf** around the merchandise and the area hands reach into, save it and start a new run for that camera. Review the footage around each alert. A motion alert cannot establish that someone took merchandise or left without paying. Acknowledge only after review.

## How the detector works

The RunPod launcher caches and verifies the official [YOLO26](https://docs.ultralytics.com/models/yolo26/) medium detector and [small pose model](https://docs.ultralytics.com/tasks/pose/). The optional medium pose model has higher published COCO keypoint accuracy and costs more inference time. Its retail accuracy and throughput still need testing on the target camera.

APOSIRA follows visible items separately from wrist movements. If a bag disappears during a reach, the new recovery rule requires a prior shelf reach, two earlier overlapping bag observations, a wrist near the opening on two samples, a drop in wrist visibility, and a matching bag returning within 1.1 seconds of the last sighting. The track must remain in place. A return to the shelf or a jump in the wrist cancels this candidate. Direct observations take priority. Recovery also requires a motion score of at least 0.80. This threshold is a heuristic for the combined rule.

The API adds `motion_model`, `motion_score` and `bag_gap_recovered` to wrist event evidence. The score is a relative ranking between zero and one. A score alone never raises an alert. The model uses the last 1.6 seconds of observed upper-body poses, normalized by torso length and orientation. Each of nine features contributes a mean, range and change between the first and last thirds. At least five observations spanning half a second are needed. Long gaps reset the window. Only the existing pose samples are used, without an extra inference pass or sending any footage to an external service.

## Evaluation on public poses

APOSIRA uses the [PoseLift authors' JSON release](https://github.com/TeCSAR-UNCC/PoseLift) by Narges Rashvand, Ghazal Alinezhad Noghre, Armin Danesh Pazho, Shanle Yao and Hamed Tabkhi, WACV Workshops 2025. See the [paper](https://arxiv.org/abs/2501.06591) and [license from their repository](../integrations/runpod-vision/frontend/public/PoseLift-LICENSE.txt). The dashboard adapts their frame masks and pairs them with APOSIRA's own scores. No original CCTV, identities, pose files or customer records are bundled.

The custom evaluation uses 50 normal training files and 47 labeled sequences from six cameras. In each of six folds the entire scored camera is excluded from fitting, including feature scaling and missing-value imputation. Training uses labels from the other cameras, including files in the published test directory. This differs from the official unsupervised benchmark. The final worker parameters were refit on all available examples after cross-validation. The dashboard displays only out-of-fold predictions.

| Frame ranking method | ROC AUC | Average precision |
| --- | ---: | ---: |
| Isolation Forest fitted to unmarked poses | 0.7122 | 0.4795 |
| APOSIRA regularized logistic regression | 0.7746 | 0.6208 |

There were 4,846 evaluated frames, including 1,534 marked frames. Each frame gets the maximum of the per-track scores, or zero without a usable track. Labels apply to the scene and can include bystanders. Neighboring frames are correlated. The small sample, differing pose models and local camera viewpoints limit generalization. These numbers measure frame ranking. They cannot estimate theft detection accuracy, individual culpability or the false alert rate of the complete camera pipeline.

## Local compressed-video check

The same saved UCF-Crime `Shoplifting028_x264.mp4` clip was re-encoded with libx264 at 10 fps, 320 × 240. A shelf polygon spanned (80,54), (140,54), (141,163), (80,163). Local YOLO26m and YOLO26s-pose outputs were replayed through the original and revised hand rules and the revised upload worker with a temporary SQLite event store.

| H.264 setting | Portion checked in source seconds | Original rule | Revised rule |
| --- | --- | --- | --- |
| CRF 23 | 14.0–24.5 | 22.1 s | 22.1 s, direct observations |
| CRF 30 | 18.0–24.9 | Miss | 21.8 s, recovered gap |

The times refer to video content. Both revised alerts were readable through the live API while the test run was still processing. This is a single regression case used during development. It does not measure wall-clock latency, network conditions or an independent camera deployment. Validate on consented normal and staged examples from each store, counting missed events, false alerts per camera-hour and alert delay separately before rollout.

## Rebuilding the model

Use Python 3.11 or newer with NumPy, OpenCV and scikit-learn. Download the JSON release linked from PoseLift. Use its `pose/train`, `pose/test` and `gt/test_frame_mask` folders. Keep the source data outside Git. From `integrations/runpod-vision/services/vision` run

```bash
python tools/fit_retail_motion.py /path/to/PoseLift --out /tmp/aposira-motion
```

Review the metrics before copying `retail_motion.json` to `app/pipeline/analytics/` and `poselift.json` to `../../frontend/src/`. The displayed results use scikit-learn 1.9.0, all 47 published test files and the following normal file IDs. Additional files change the results.

```text
01_097 01_126 01_127 01_132 01_134 01_137 01_144 01_156 01_160 01_173
01_185 01_189 01_207 01_221 01_223 01_224 01_226 01_239 01_241 01_243
01_244 01_246 01_250 01_252 01_256 01_258 01_274 01_281 01_283 01_292
01_294 02_012 02_034 02_096 02_103 02_168 02_203 02_215 02_217 02_269
02_271 02_289 02_291 02_304 02_306 02_312 02_315 02_317 02_321 02_92
```
