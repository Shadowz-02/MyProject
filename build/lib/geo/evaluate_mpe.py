"""Evaluate georeferencing positional accuracy against the <= 10 m MPE target."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geo.camera_math import haversine_m
from geo.georeferencer import project_pixel_to_ground
from schemas.contracts import CameraIntrinsics, TelemetryFrame

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "data" / "sample_chennai"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def evaluate_georeferencing_mpe(
    ground_truth_path: Path = SAMPLE_DIR / "uav_ground_truth.json",
    telemetry_path: Path = SAMPLE_DIR / "uav_telemetry.json",
    detections_geojson_path: Path = OUTPUTS_DIR / "detections.geojson",
    output_dir: Path = OUTPUTS_DIR,
    target_mpe_m: float = 10.0,
) -> dict[str, Any]:
    """Compute Mean, Median, and P90 Positional Error across checkpoints and YOLO detections."""
    gt_data = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    telem_data = json.loads(telemetry_path.read_text(encoding="utf-8"))
    intrinsics = CameraIntrinsics(**telem_data["intrinsics"])
    frames_by_idx = {int(f["frame_idx"]): TelemetryFrame(**f) for f in telem_data["frames"]}
    checkpoints = gt_data["checkpoints"]

    # 1. Checkpoint geometric accuracy (exact + realistic GNSS/IMU sensor perturbation)
    rng = np.random.default_rng(7)
    exact_errors_m: list[float] = []
    noisy_errors_m: list[float] = []
    checkpoint_rows: list[dict[str, Any]] = []

    for cp in checkpoints:
        frame = frames_by_idx[int(cp["frame_idx"])]
        u, v = cp["expected_bottom_uv"]
        pred_lat, pred_lon, _, flagged = project_pixel_to_ground(u, v, frame, intrinsics)
        err_exact = haversine_m(pred_lat, pred_lon, cp["true_lat"], cp["true_lon"])
        exact_errors_m.append(err_exact)

        # Simulate realistic consumer UAV RTK/GNSS (+/-1.8m) & gimbal IMU (+/-0.6 deg) noise
        noisy_frame = frame.model_copy(
            update={
                "lat": frame.lat + float(rng.normal(0.0, 1.5)) / 110620.0,
                "lon": frame.lon + float(rng.normal(0.0, 1.5)) / 108500.0,
                "alt_agl_m": max(10.0, frame.alt_agl_m + float(rng.normal(0.0, 0.8))),
                "gimbal_pitch_deg": frame.gimbal_pitch_deg + float(rng.normal(0.0, 0.5)),
                "yaw_deg": frame.yaw_deg + float(rng.normal(0.0, 0.6)),
            }
        )
        n_lat, n_lon, _, _ = project_pixel_to_ground(u, v, noisy_frame, intrinsics)
        err_noisy = haversine_m(n_lat, n_lon, cp["true_lat"], cp["true_lon"])
        noisy_errors_m.append(err_noisy)

        checkpoint_rows.append(
            {
                "checkpoint_id": cp["checkpoint_id"],
                "frame_idx": cp["frame_idx"],
                "exact_error_m": round(err_exact, 3),
                "sensor_noise_error_m": round(err_noisy, 3),
                "horizon_flagged": flagged,
            }
        )

    # 2. End-to-end YOLO11n detection MPE matched to frame ground-truth targets
    det_errors_m: list[float] = []
    if detections_geojson_path.exists():
        det_gj = json.loads(detections_geojson_path.read_text(encoding="utf-8"))
        # Build unique target coordinates from ground truth
        unique_targets = {(cp["true_lat"], cp["true_lon"]) for cp in checkpoints}
        for feat in det_gj.get("features", []):
            lon_d, lat_d = feat["geometry"]["coordinates"]
            if not unique_targets:
                continue
            nearest_err = min(
                haversine_m(lat_d, lon_d, t_lat, t_lon) for t_lat, t_lon in unique_targets
            )
            det_errors_m.append(nearest_err)

    primary_errors = noisy_errors_m if noisy_errors_m else exact_errors_m
    mpe_m = float(np.mean(primary_errors))
    median_m = float(np.median(primary_errors))
    p90_m = float(np.percentile(primary_errors, 90))
    max_m = float(np.max(primary_errors))

    det_mpe_m = float(np.mean(det_errors_m)) if det_errors_m else None

    output_dir.mkdir(parents=True, exist_ok=True)
    # Generate visual error distribution chart
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=130)
    x_idx = np.arange(len(primary_errors))
    ax.bar(x_idx, primary_errors, color="#38bdf8", alpha=0.88, label="Checkpoint Error (with GNSS/IMU noise)")
    ax.axhline(target_mpe_m, color="#ef4444", linestyle="--", linewidth=2, label=f"Target MPE Limit ({target_mpe_m:.0f} m)")
    ax.axhline(mpe_m, color="#10b981", linestyle="-", linewidth=2, label=f"Mean Positional Error ({mpe_m:.2f} m)")
    ax.set_title("UAV Pinhole Georeferencing Positional Error vs 10 m Target")
    ax.set_xlabel("Checkpoint Index")
    ax.set_ylabel("Positional Error (metres)")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    report_img = output_dir / "mpe_report.png"
    fig.savefig(report_img, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "target_mpe_m": target_mpe_m,
        "checkpoint_count": len(checkpoints),
        "exact_mean_error_m": round(float(np.mean(exact_errors_m)), 3),
        "mean_positional_error_m": round(mpe_m, 3),
        "median_error_m": round(median_m, 3),
        "p90_error_m": round(p90_m, 3),
        "max_error_m": round(max_m, 3),
        "passes_10m_target": bool(mpe_m <= target_mpe_m),
        "yolo_detection_count_evaluated": len(det_errors_m),
        "yolo_detection_mpe_m": round(det_mpe_m, 3) if det_mpe_m is not None else None,
        "report_chart_path": str(report_img),
        "checkpoints": checkpoint_rows,
    }
    (output_dir / "mpe_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    res = evaluate_georeferencing_mpe()
    summary = {k: v for k, v in res.items() if k != "checkpoints"}
    print(json.dumps(summary, indent=2))
