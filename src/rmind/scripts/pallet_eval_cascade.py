"""Paired, image-space evaluation of the device bundle on real test_v2 crops."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from rmind.pallet.device_runtime import Pallet, Pipeline


def match(labels, candidates):
    """Match all certain boxes before looking up the keypoint-labelled subset."""
    score = np.zeros((len(labels), len(candidates)))
    for i, label in enumerate(labels):
        if label["unsure"]:
            continue
        x, y, r, b = label["box"]
        for j, candidate in enumerate(candidates):
            x0, y0, x1, y1 = candidate.box
            if (
                x0 <= (x + r) / 2 <= x1
                and y0 <= (y + b) / 2 <= y1
                and 0.5 <= (x1 - x0) / (r - x) <= 2
            ):
                intersection = max(0, min(r, x1) - max(x, x0)) * max(
                    0, min(b, y1) - max(y, y0)
                )
                iou = intersection / (
                    (r - x) * (b - y) + (x1 - x0) * (y1 - y0) - intersection
                )
                score[i, j] = len(labels) + iou
    a, b = linear_sum_assignment(score, maximize=True)
    return {i: candidates[j] for i, j in zip(a, b, strict=True) if score[i, j] > 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pipe = Pipeline(args.root / "device/pallet_v1", threads=6)
    if pipe.pose is None:
        msg = "Pose solver unavailable"
        raise RuntimeError(msg)
    cv2.setNumThreads(1)
    labels = args.root / "labels/test_v2"
    boxes = json.loads((labels / "boxes.json").read_text())
    points = json.loads((labels / "keypoints.json").read_text())
    meta = json.loads((labels / "keypoints.meta.json").read_text())
    frames = {}
    for key in points:
        image, index = key.rsplit("#", 1)
        frames.setdefault(image, {})[int(index)] = key
    with args.output.open("x") as out:
        for image, keys in frames.items():
            bgr = cv2.imread(str(args.root / "images/test_v2" / image))
            predictions = match(boxes[image], pipe(bgr))
            oracle = [Pallet(boxes[image][i]["box"], 1.0, 0.0) for i in keys]
            pipe.refine(
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255, oracle
            )
            for (i, key), ref in zip(keys.items(), oracle, strict=True):
                row = {"key": key, "meta": meta[key], "count": len(points[key])}
                for name, p in (("label", ref), ("detector", predictions.get(i))):
                    if p is None:
                        continue
                    row[name] = {"box": p.box, "pose": p.pose}
                    if p.keypoints is not None:
                        row[name]["error_px"] = {
                            k: float(
                                np.linalg.norm(p.keypoints[pipe.names.index(k)] - v)
                            )
                            for k, v in points[key].items()
                        }
                print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
