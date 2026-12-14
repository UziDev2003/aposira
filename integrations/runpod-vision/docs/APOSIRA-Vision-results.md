# APOSIRA Store Vision validation
14 December 2026 · RunPod RTX A4000 · Single GPU

## Test method

We selected 20 recordings of staged actions by real people from [Mohd. Aquib Ansari and Dushyant Kumar Singh, MNNIT Allahabad Shoplifting Dataset, V1](https://data.mendeley.com/datasets/r3yjf35hzr/1), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All source clips were 640 × 480 at 30 fps. This gives four times the pixel count of the previous 320 × 240 recording. The videos are lab demonstrations. They cannot establish the rate of theft or the accuracy of the system in a store.

The positive clips show a bag action. Control clips show ordinary activities, including handling products and carrying a bag. Clip numbers refer to their source class. The first six in each group were used during development. The remaining four per class were also inspected during validation, so the results are exploratory.

- Bag actions — 8, 18, 53, 55, 81, 35, 17, 36, 52 and 83
- Controls — 4, 7, 14, 16, 34, 71, 21, 33, 69 and 72

For each run we used the same shelf polygon, with corners (302,190), (460,190), (525,407) and (293,407). Each source had a distinct camera ID during concurrent monitoring. The service processed original MP4 uploads in real time. For the other input we used FFmpeg and MediaMTX on the Pod to publish H.264 at CRF 30 and 10 fps over RTSP/TCP. The publisher used five seconds of frozen frames on each side to allow for startup, then the client monitored for approximately the original duration plus nine seconds. A late join can still miss part of the action. The test did not cover a remote camera network.

We polled live events about every 220 ms. We counted each recording once per mode and rule, even if it generated several alerts. A bag alert at any time in a positive clip counts as a hit. This can overstate correct timing. The general alert count includes clothing alerts, which also require staff review. For tracked-item evidence we required a detected product crossing or progressive occlusion at the bag rim. Wrist motion and color patches do not meet that standard. No camera observation establishes payment or intent.

## Reading the results

The [data file](APOSIRA-Vision-runs.csv) contains 240 scored runs of **20 distinct clips**. Use the [interactive report](APOSIRA-Vision-results.html) offline to switch builds, evidence levels and camera counts. The [operator guide](OPERATIONS.md) explains how to run each test. The [browser test](PREVIEW.md) covers a separate lower-resolution recording.

Bag review counts any alert targeting a bag. Tracked item counts progressive rim occlusion or a full crossing. Any concealment also counts alerts targeting clothing. Recall is hits divided by 10 actions. False-positive rate is false alerts divided by 10 controls. Precision is hits divided by all flagged clips, with a dash when none were flagged. Accuracy is hits plus correct rejections divided by 20. A detector that never alerts scores 50% here.

## Results by build and evidence

| Build | Feeds | Input | Rule | Hits | Misses | False alerts | Correct rejections | Precision | Recall | False-positive rate | Accuracy |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4e0bdb3 | 2 | upload | Bag review | 6 | 4 | 0 | 10 | 100% | 60% | 0% | 80% |
| 4e0bdb3 | 2 | upload | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 4e0bdb3 | 2 | upload | Any concealment | 6 | 4 | 2 | 8 | 75% | 60% | 20% | 70% |
| 4e0bdb3 | 2 | rtsp | Bag review | 2 | 8 | 0 | 10 | 100% | 20% | 0% | 60% |
| 4e0bdb3 | 2 | rtsp | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 4e0bdb3 | 2 | rtsp | Any concealment | 2 | 8 | 2 | 8 | 50% | 20% | 20% | 50% |
| 5a93cc0 | 2 | upload | Bag review | 5 | 5 | 0 | 10 | 100% | 50% | 0% | 75% |
| 5a93cc0 | 2 | upload | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5a93cc0 | 2 | upload | Any concealment | 5 | 5 | 2 | 8 | 71% | 50% | 20% | 65% |
| 5a93cc0 | 2 | rtsp | Bag review | 3 | 7 | 0 | 10 | 100% | 30% | 0% | 65% |
| 5a93cc0 | 2 | rtsp | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5a93cc0 | 2 | rtsp | Any concealment | 3 | 7 | 1 | 9 | 75% | 30% | 10% | 60% |
| edfe6e5 | 2 | rtsp | Bag review | 5 | 5 | 1 | 9 | 83% | 50% | 10% | 70% |
| edfe6e5 | 2 | rtsp | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| edfe6e5 | 2 | rtsp | Any concealment | 5 | 5 | 3 | 7 | 63% | 50% | 30% | 60% |
| edfe6e5 | 2 | upload | Bag review | 6 | 4 | 1 | 9 | 86% | 60% | 10% | 75% |
| edfe6e5 | 2 | upload | Tracked item | 1 | 9 | 0 | 10 | 100% | 10% | 0% | 55% |
| edfe6e5 | 2 | upload | Any concealment | 6 | 4 | 3 | 7 | 67% | 60% | 30% | 65% |
| be44d4b | 4 | rtsp | Bag review | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| be44d4b | 4 | rtsp | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| be44d4b | 4 | rtsp | Any concealment | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| be44d4b | 4 | upload | Bag review | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| be44d4b | 4 | upload | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| be44d4b | 4 | upload | Any concealment | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5d51d18 | 4 | rtsp | Bag review | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5d51d18 | 4 | rtsp | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5d51d18 | 4 | rtsp | Any concealment | 0 | 10 | 2 | 8 | 0% | 0% | 20% | 40% |
| 5d51d18 | 4 | upload | Bag review | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5d51d18 | 4 | upload | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5d51d18 | 4 | upload | Any concealment | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5d51d18 | 2 | rtsp | Bag review | 1 | 9 | 1 | 9 | 50% | 10% | 10% | 50% |
| 5d51d18 | 2 | rtsp | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5d51d18 | 2 | rtsp | Any concealment | 1 | 9 | 1 | 9 | 50% | 10% | 10% | 50% |
| 5d51d18 | 2 | upload | Bag review | 2 | 8 | 0 | 10 | 100% | 20% | 0% | 60% |
| 5d51d18 | 2 | upload | Tracked item | 0 | 10 | 0 | 10 | — | 0% | 0% | 50% |
| 5d51d18 | 2 | upload | Any concealment | 3 | 7 | 2 | 8 | 60% | 30% | 20% | 55% |

## Speed inside RunPod

| Build | Feeds | Input | Preview fps | Analysis fps | Median startup (s) | Worst gap (s) | Gaps > 500 ms |
|---|---:|---|---:|---:|---:|---:|---:|
| 4e0bdb3 | 2 | upload | 29.52 | 5.08 | — | — | — |
| 4e0bdb3 | 2 | rtsp | 10.11 | 4.05 | — | — | — |
| 5a93cc0 | 2 | upload | 29.59 | 5.04 | — | — | — |
| 5a93cc0 | 2 | rtsp | 10.11 | 3.88 | — | — | — |
| edfe6e5 | 2 | rtsp | 10.01 | 4.67 | — | — | — |
| edfe6e5 | 2 | upload | 29.66 | 4.37 | — | — | — |
| be44d4b | 4 | rtsp | 9.93 | 0.75 | 1.77 | 0.461 | 0 |
| be44d4b | 4 | upload | 29.23 | 0.71 | 3.58 | 0.402 | 0 |
| 5d51d18 | 4 | rtsp | 10.04 | 1.66 | — | — | — |
| 5d51d18 | 4 | upload | 30.02 | 1.41 | — | — | — |
| 5d51d18 | 2 | rtsp | 9.99 | 3.38 | — | — | — |
| 5d51d18 | 2 | upload | 30.02 | 3.28 | — | — | — |

Preview fps measures the mean rate received by a client on the Pod after the first image. Analysis fps comes from each run summary. Browser playback also depends on the proxy and user connection. Timing columns require complete timing traces for all 20 runs. Missing or interleaved timing traces in earlier builds are excluded.

## Clip numbers by outcome

| Build | Feeds | Mode | Bag clips caught | False bag alerts | Product evidence on positives | All control alerts |
|---|---:|---|---|---|---|---|
| 4e0bdb3 | 2 | upload | 8, 18, 36, 53, 55, 81 | — | — | 33, 34 |
| 4e0bdb3 | 2 | rtsp | 53, 55 | — | — | 33, 34 |
| 5a93cc0 | 2 | upload | 8, 36, 53, 55, 81 | — | — | 33, 34 |
| 5a93cc0 | 2 | rtsp | 17, 18, 55 | — | — | 33 |
| edfe6e5 | 2 | rtsp | 17, 18, 35, 53, 55 | 33 | — | 33, 34, 72 |
| edfe6e5 | 2 | upload | 8, 18, 36, 53, 55, 81 | 16 | 18 | 16, 33, 34 |
| be44d4b | 4 | rtsp | — | — | — | — |
| be44d4b | 4 | upload | — | — | — | — |
| 5d51d18 | 4 | rtsp | — | — | — | 33, 34 |
| 5d51d18 | 4 | upload | — | — | — | — |
| 5d51d18 | 2 | rtsp | 53 | 33 | — | 33 |
| 5d51d18 | 2 | upload | 53, 81 | — | — | 33, 34 |

## Findings and deployment choice

On build edfe6e5, two concurrent uploads flagged six actions and one control. Two compressed RTSP streams flagged five actions and one control. Counting clothing as well, three controls triggered a review in each mode. The bag false positives were different clips across modes. This makes the choice of input and alert definition important.

In the paired upload of bag clip 18 on edfe6e5, the detector found a bottle in three observations followed by eleven obscured observations and a withdrawing hand. It raised an item-occlusion review at source frame 228, 9.0 seconds after job creation while the clip was running. A motion alert had appeared at 6.0 seconds. Neither establishes that the bottle entered the bag.

Build 4e0bdb3 added progressive occlusion. Build 5a93cc0 allowed slower hand withdrawal with a visible bag. Build edfe6e5 shortened RTSP probing. Build be44d4b tested scheduling on a shared GPU. Build 5d51d18 tested shared model batching. The latter missed all ten bag actions in both four-feed conditions even though its previews kept pace. Build 86e1135 defaults to independent predictors. Differences between revisions can also reflect scheduling and frame sampling. Only the builds listed in the tables have scored trials in this report.

Across the table, 0 trials triggered a full shelf-to-bag crossing. Record event windows on unseen footage from several stores before estimating field performance. Include ordinary bag use and returns. Measure time from actual transfer to first alert, false alarms per camera-hour and misses at each simultaneous camera count. The short, balanced experiment cannot estimate a daily false-alarm burden.

## Data dictionary

The CSV uses anonymous trial IDs. Each row gives the Git revision, concurrent feed count, input mode, reference class, clip number, preview frame count, preview and analysis fps, alerts and diagnostic count. Each alert lists evidence type, target, frame, elapsed seconds from job creation and run status when first seen, separated by slashes. A blank alert cell means no observed concealment event. First-frame time, 95th-percentile gap and longest gap are seconds. The last column counts gaps over 500 ms. Blank timing fields indicate missing measurements.

## Reproduction

Use the files from the source dataset in this order, with B for bag and N for normal. Split adjacent files into groups of two or four. Use B8, N4, B18, N7, B53, N14, B55, N16, B81, N34, B35, N71, B17, N21, B36, N33, B52, N69, B83, N72. Calibrate every camera ID with the same polygon. Test each group in upload and compressed RTSP modes. Follow the [operator guide](OPERATIONS.md) and record both action and control outcomes. The looping simulator illustrates the workflow. The timed test protocol above bounds each trial to one action.
