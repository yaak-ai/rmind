"""Measure the deployed pose solver on controlled entry-face projections."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from rmind.pallet.device_runtime import Pipeline
from rmind.pallet.geometry import CAM_FORK, EUR_LENGTH, FORK_LENGTH, Pose2D
from rmind.pallet.pose_free import solve_6dof, solve_upright


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=250)
    args = parser.parse_args()
    # Only the pose stage is under test. Avoid loading either neural network.
    pipe = Pipeline.__new__(Pipeline)
    pipe.cfg = json.loads(args.pipeline.read_text())
    pipe.layout = np.array(pipe.cfg["layout_m"])
    pipe.pose = CAM_FORK, solve_6dof, solve_upright
    half = EUR_LENGTH / 2
    rows = []
    rng = np.random.default_rng(1023)
    for distance in (-0.5, 0, 1, 2, 4):
        x = FORK_LENGTH + distance
        poses = [
            Pose2D(x, rng.uniform(-0.2, 0.2), np.deg2rad(rng.uniform(-20, 20)))
            for _ in range(args.trials)
        ]
        noise = rng.normal(size=(args.trials, len(pipe.layout), 2))
        for mode, cam, sigma in [
            ("ideal", CAM_FORK, 0),
            ("sigma1px", CAM_FORK, 1),
            ("sigma3px", CAM_FORK, 3),
            ("yaw+0.5deg", replace(CAM_FORK, yaw=np.deg2rad(0.5)), 0),
            ("pitch+0.5deg", replace(CAM_FORK, pitch=np.deg2rad(0.5)), 0),
            (
                "focal+1pct",
                replace(CAM_FORK, fx=CAM_FORK.fx * 1.01, fy=CAM_FORK.fy * 1.01),
                0,
            ),
        ]:
            errors = []
            insufficient = 0
            for pose, eps in zip(poses, noise, strict=True):
                uv, visible = cam.project(pose.apply(pipe.layout))
                insufficient += int(visible.sum() < 4)
                result = pipe.solve(uv + sigma * eps, visible)
                if result is None:
                    continue
                yaw = np.deg2rad(result["yaw_deg"])
                err = np.arctan2(np.sin(yaw - pose.yaw), np.cos(yaw - pose.yaw))
                fx = result["forward_m"] + CAM_FORK.position[0] - pose.x
                fy = result["left_m"] + CAM_FORK.position[1] - pose.y
                cx = fx + half * (np.cos(yaw) - np.cos(pose.yaw))
                cy = fy + half * (np.sin(yaw) - np.sin(pose.yaw))
                errors.append([
                    100 * fy,
                    100 * cx,
                    100 * cy,
                    np.rad2deg(err),
                    result["rms_px"],
                ])
            row = {
                "tips_to_face_m": distance,
                "case": mode,
                "accepted": len(errors),
                "insufficient": insufficient,
            }
            if errors:
                for key, values in zip(
                    (
                        "face_lat_cm",
                        "centre_fwd_cm",
                        "centre_lat_cm",
                        "yaw_deg",
                        "reprojection_px",
                    ),
                    np.abs(errors).T,
                    strict=True,
                ):
                    row[key] = dict(
                        zip(
                            ("median", "p95", "max"),
                            np.percentile(values, [50, 95, 100]).tolist(),
                            strict=True,
                        )
                    )
            rows.append(row)
    args.output.write_text(
        json.dumps(
            {
                "seed": 1023,
                "trials_per_cell": args.trials,
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
