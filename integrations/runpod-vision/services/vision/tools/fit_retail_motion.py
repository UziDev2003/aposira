"""Build the retail pose model and camera-held-out demo. See docs/VISION-EVALUATION.md."""
import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.pipeline.analytics import retail_motion as motion  # noqa: E402


def read_data(root):
    rows, clips, seen = [], {}, set()
    for split in ("train", "test"):
        for path in sorted((root / "pose" / split).glob("*_alphapose_tracked_person.json")):
            key = path.stem.split("_alpha")[0]
            if key in seen:
                raise ValueError(f"Duplicate clip {key}")
            seen.add(key)
            mask = None
            if split == "test":
                mask = np.load(root / "gt/test_frame_mask" / (key + ".npy"), allow_pickle=False)
                if mask.ndim != 1 or not np.isin(mask, [0, 1]).all():
                    raise ValueError(f"Invalid labels for {key}")
                clips[key] = dict(mask=mask, scores=np.zeros(len(mask)), novelty=np.zeros(len(mask)))
            for track in json.loads(path.read_text(encoding="utf8")).values():
                history = deque()
                for frame, item in sorted(track.items(), key=lambda pair: int(pair[0])):
                    i = int(frame)
                    points = np.asarray(item["keypoints"]).reshape(17, 3).tolist()
                    vector = motion.append(history, i / 15, points)
                    if vector is not None:
                        rows.append((key, i, int(mask[i]) if mask is not None else 0, vector))
    return rows, clips, len(seen) - len(clips)


def fit(x, y):
    means = np.nanmean(x, axis=0)
    scale = np.maximum(0.01, np.nanstd(x, axis=0))
    z = np.nan_to_num((x - means) / scale)
    clf = LogisticRegression(class_weight="balanced", C=0.01, max_iter=500).fit(z, y)
    return dict(bias=float(clf.intercept_[0]), means=means.tolist(),
                weights=(clf.coef_[0] / scale).tolist())


def evaluate(rows, clips, train_count):
    keys, frames, labels, vectors = zip(*rows)
    x, y = np.array(vectors, dtype=float), np.array(labels)
    groups = np.array([k.split("_")[0] for k in keys])
    # Weak supervision. All tracks in a marked frame share the scene label.
    # Predict the maximum score per frame, including zeros for missing poses.
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        params = fit(x[train], y[train])
        normal = x[train][y[train] == 0]
        means = np.nanmean(normal, axis=0)
        forest = IsolationForest(n_estimators=64, random_state=42).fit(np.where(np.isnan(normal), means, normal))
        anomaly = -forest.score_samples(np.where(np.isnan(x[test]), means, x[test]))
        for idx, novelty in zip(test, anomaly):
            key, i = keys[idx], frames[idx]
            if key in clips:
                clip = clips[key]
                clip["novelty"][i] = max(clip["novelty"][i], novelty)
                clip["scores"][i] = max(clip["scores"][i], motion.score(vectors[idx], params))
    truth = np.concatenate([v["mask"] for v in clips.values()])
    metrics = {}
    for method in ("scores", "novelty"):
        prediction = np.concatenate([v[method] for v in clips.values()])
        metrics[method] = dict(auroc=round(float(roc_auc_score(truth, prediction)), 4),
                               ap=round(float(average_precision_score(truth, prediction)), 4))
    report = dict(trainingClips=train_count, testClips=len(clips), cameras=len(set(groups)),
                  frames=len(truth), marked=int(truth.sum()), metrics=metrics)
    print(report)
    report["clips"] = [
        dict(id=k, scores=np.rint(v["scores"] * 100).astype(int).tolist(), mask=v["mask"].astype(int).tolist())
        for k, v in clips.items()
    ]
    return fit(x, y), report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Path containing pose/train, pose/test and gt/test_frame_mask")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model, report = evaluate(*read_data(args.root))
    for name, contents in (("retail_motion.json", model), ("poselift.json", report)):
        (args.out / name).write_text(json.dumps(contents, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8")
