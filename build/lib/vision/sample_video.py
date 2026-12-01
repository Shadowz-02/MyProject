"""Generate Chennai Adyar/Velachery sample UAV video with detectable targets & ground truth."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import ultralytics

from geo.camera_math import camera_axes_enu
from vision.video_codec import BrowserVideoWriter

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "data" / "sample_chennai"


def _latlon_to_enu_m(
    lat: float, lon: float, ref_lat: float, ref_lon: float
) -> tuple[float, float]:
    """Local flat-earth tangent approximation (meters East, North) accurate to <0.1m over 2km."""
    meters_per_deg_lat = 110620.0
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(ref_lat))
    east = (lon - ref_lon) * meters_per_deg_lon
    north = (lat - ref_lat) * meters_per_deg_lat
    return east, north


def _project_ground_point_to_pixel(
    target_lat: float,
    target_lon: float,
    frame_telem: dict[str, Any],
    intrinsics: dict[str, Any],
) -> tuple[float, float] | None:
    """Project a ground WGS84 point into image pixel coordinates using UAV pose & intrinsics."""
    east, north = _latlon_to_enu_m(
        target_lat, target_lon, frame_telem["lat"], frame_telem["lon"]
    )
    down = frame_telem["alt_agl_m"]  # ground is alt_agl_m below drone

    right, cam_down, fwd = camera_axes_enu(
        yaw_deg=frame_telem["yaw_deg"],
        pitch_deg=frame_telem.get("pitch_deg", 0.0),
        roll_deg=frame_telem.get("roll_deg", 0.0),
        gimbal_pitch_deg=frame_telem["gimbal_pitch_deg"],
        gimbal_yaw_deg=frame_telem.get("gimbal_yaw_deg", 0.0),
    )

    vec_enu = np.array([east, north, -down], dtype=np.float64)
    z_cam = float(np.dot(vec_enu, fwd))
    if z_cam <= 1.0:
        return None
    x_cam = float(np.dot(vec_enu, right))
    y_cam = float(np.dot(vec_enu, cam_down))

    u = intrinsics["fx"] * (x_cam / z_cam) + intrinsics["cx"]
    v = intrinsics["fy"] * (y_cam / z_cam) + intrinsics["cy"]
    return u, v


def _load_coco_sprites() -> tuple[np.ndarray, np.ndarray]:
    """Extract real COCO-detectable vehicle+people patch and person patch from ultralytics assets."""
    assets_dir = Path(ultralytics.__file__).resolve().parent / "assets"
    bus_img = cv2.imread(str(assets_dir / "bus.jpg"))
    zidane_img = cv2.imread(str(assets_dir / "zidane.jpg"))
    if bus_img is None or zidane_img is None:
        raise FileNotFoundError("Ultralytics sample assets (bus.jpg / zidane.jpg) not found")

    # Bus + nearby pedestrians crop (triggers YOLO11n 'bus' & 'person' classes cleanly)
    bus_crop = bus_img[210:760, 20:790]
    # Stranded people group crop
    people_crop = zidane_img[90:700, 120:1150]
    return bus_crop, people_crop


def _draw_chennai_flood_backdrop(
    frame_idx: int, width: int, height: int, frame_telem: dict[str, Any]
) -> np.ndarray:
    """Create a realistic moving aerial flood-zone background matching drone motion."""
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    # Muddy floodwater base gradient
    bg[:, :] = (92, 102, 84)
    shift_y = int((frame_idx * 4) % height)

    # Subtle water ripples
    rng = np.random.default_rng(100 + frame_idx)
    noise = rng.integers(-8, 9, size=(height // 4, width // 4, 3), dtype=np.int16)
    noise_full = cv2.resize(noise.astype(np.float32), (width, height))
    bg = np.clip(bg.astype(np.float32) + noise_full, 0, 255).astype(np.uint8)

    # Partially submerged arterial road corridor
    road_pts = np.array(
        [
            [int(width * 0.25), 0],
            [int(width * 0.65), 0],
            [int(width * 0.78), height],
            [int(width * 0.18), height],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(bg, [road_pts], (75, 78, 76))
    # Submerged lane dashes
    for y in range(-60, height + 60, 80):
        yy = (y + shift_y) % height
        cv2.line(bg, (int(width * 0.46), yy), (int(width * 0.48), min(height - 1, yy + 32)), (185, 190, 175), 3)

    # Rooftop clusters flanking the flooded road
    rooftops = [
        (40, (60 + shift_y) % height, 150, 95, (118, 126, 138)),
        (width - 210, (180 + shift_y) % height, 170, 110, (110, 120, 132)),
        (70, (410 + shift_y) % height, 140, 90, (125, 128, 134)),
    ]
    for rx, ry, rw, rh, col in rooftops:
        cv2.rectangle(bg, (rx, ry), (rx + rw, min(height - 1, ry + rh)), col, -1)
        cv2.rectangle(bg, (rx, ry), (rx + rw, min(height - 1, ry + rh)), (85, 92, 100), 2)

    # Telemetry overlay strip (small top bar outside central detection area)
    cv2.rectangle(bg, (0, 0), (width, 28), (18, 22, 28), -1)
    cv2.putText(
        bg,
        f"CHENNAI-UAV | LAT {frame_telem['lat']:.5f} LON {frame_telem['lon']:.5f} "
        f"AGL {frame_telem['alt_agl_m']:.1f}m YAW {frame_telem['yaw_deg']:.1f}deg",
        (12, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (210, 230, 240),
        1,
        cv2.LINE_AA,
    )
    return bg


def _blend_patch(
    canvas: np.ndarray, patch: np.ndarray, bottom_u: float, bottom_v: float, target_w: int
) -> tuple[int, int, int, int] | None:
    """Place patch so its bottom-center lands exactly at (bottom_u, bottom_v)."""
    h_p, w_p = patch.shape[:2]
    target_h = max(24, int(target_w * (h_p / w_p)))
    resized = cv2.resize(patch, (target_w, target_h), interpolation=cv2.INTER_AREA)

    x1 = int(round(bottom_u - target_w / 2))
    y2 = int(round(bottom_v))
    y1 = y2 - target_h
    x2 = x1 + target_w

    ch, cw = canvas.shape[:2]
    if x2 <= 10 or x1 >= cw - 10 or y2 <= 36 or y1 >= ch - 10:
        return None

    cx1, cy1 = max(0, x1), max(32, y1)
    cx2, cy2 = min(cw, x2), min(ch, y2)
    px1, py1 = cx1 - x1, cy1 - y1
    px2, py2 = px1 + (cx2 - cx1), py1 + (cy2 - cy1)
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    # Soft feathered border for realistic compositing
    roi = canvas[cy1:cy2, cx1:cx2]
    sub = resized[py1:py2, px1:px2]
    mask = np.ones((cy2 - cy1, cx2 - cx1, 1), dtype=np.float32)
    border = 6
    if mask.shape[0] > border * 2 and mask.shape[1] > border * 2:
        mask[:border, :, :] = 0.45
        mask[-border:, :, :] = 0.45
        mask[:, :border, :] = 0.45
        mask[:, -border:, :] = 0.45
    canvas[cy1:cy2, cx1:cx2] = np.clip(
        sub.astype(np.float32) * mask + roi.astype(np.float32) * (1.0 - mask), 0, 255
    ).astype(np.uint8)
    return (cx1, cy1, cx2, cy2)


def generate_sample_uav_video(force: bool = False) -> dict[str, Any]:
    """Build browser-playable H.264 sample UAV video + ground-truth MPE checkpoints."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    telemetry_path = SAMPLE_DIR / "uav_telemetry.json"
    video_path = SAMPLE_DIR / "uav_sample.mp4"
    gt_path = SAMPLE_DIR / "uav_ground_truth.json"

    if not force and video_path.exists() and gt_path.exists():
        return {"video_path": str(video_path), "ground_truth_path": str(gt_path), "cached": True}

    telemetry_data = json.loads(telemetry_path.read_text(encoding="utf-8"))
    intrinsics = telemetry_data["intrinsics"]
    frames_telem = telemetry_data["frames"]
    fps = float(telemetry_data.get("fps", 15.0))
    width, height = int(intrinsics["width"]), int(intrinsics["height"])

    bus_crop, people_crop = _load_coco_sprites()

    # Fixed Chennai ground targets placed along the UAV forward-looking corridor
    ground_targets = [
        {
            "checkpoint_id": "CP-VELACHERY-BUS-01",
            "object_class": "vehicle",
            "description": "Stranded MTC bus & commuters on Velachery Bypass floodwater",
            "lat": 12.9794,
            "lon": 80.2182,
            "sprite": "bus",
            "width_px": 220,
        },
        {
            "checkpoint_id": "CP-VELACHERY-PEOPLE-02",
            "object_class": "person",
            "description": "Stranded residents near Vijayanagar junction",
            "lat": 12.9814,
            "lon": 80.2196,
            "sprite": "people",
            "width_px": 250,
        },
        {
            "checkpoint_id": "CP-TARAMANI-BUS-03",
            "object_class": "vehicle",
            "description": "Stalled emergency van near Taramani Link Road",
            "lat": 12.9834,
            "lon": 80.2207,
            "sprite": "bus",
            "width_px": 215,
        },
        {
            "checkpoint_id": "CP-ADYAR-PEOPLE-04",
            "object_class": "person",
            "description": "Evacuees waiting at Adyar South Bank",
            "lat": 12.9854,
            "lon": 80.2206,
            "sprite": "people",
            "width_px": 245,
        },
        {
            "checkpoint_id": "CP-ADYAR-BUS-05",
            "object_class": "vehicle",
            "description": "Relief truck near Adyar Bridge approach",
            "lat": 12.9870,
            "lon": 80.2192,
            "sprite": "bus",
            "width_px": 210,
        },
    ]

    checkpoints: list[dict[str, Any]] = []
    with BrowserVideoWriter(video_path, width, height, fps=fps) as writer:
        for ft in frames_telem:
            canvas = _draw_chennai_flood_backdrop(ft["frame_idx"], width, height, ft)
            for tgt in ground_targets:
                proj = _project_ground_point_to_pixel(tgt["lat"], tgt["lon"], ft, intrinsics)
                if proj is None:
                    continue
                u, v = proj
                sprite = bus_crop if tgt["sprite"] == "bus" else people_crop
                placed = _blend_patch(canvas, sprite, u, v, tgt["width_px"])
                if placed is not None and ft["frame_idx"] % 3 == 0:
                    checkpoints.append(
                        {
                            "checkpoint_id": f"{tgt['checkpoint_id']}-F{ft['frame_idx']}",
                            "frame_idx": ft["frame_idx"],
                            "object_class": tgt["object_class"],
                            "true_lat": tgt["lat"],
                            "true_lon": tgt["lon"],
                            "expected_bottom_uv": [round(u, 2), round(v, 2)],
                        }
                    )
            writer.write(canvas)

    gt_path.write_text(json.dumps({"checkpoints": checkpoints}, indent=2), encoding="utf-8")
    return {
        "video_path": str(video_path),
        "ground_truth_path": str(gt_path),
        "checkpoint_count": len(checkpoints),
        "cached": False,
    }


if __name__ == "__main__":
    print(json.dumps(generate_sample_uav_video(force=True), indent=2))
