"""Browser-compatible video encoding and codec verification helpers (H.264 / WebM)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np


class BrowserVideoWriter:
    """Context-managed video writer outputting HTML5-compatible H.264 MP4 (or VP8 WebM fallback)."""

    def __init__(self, output_path: Path, width: int, height: int, fps: float = 15.0) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dimensions for YUV420p H.264 compatibility
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        self.fps = fps
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self.codec_used = "unknown"

    def __enter__(self) -> BrowserVideoWriter:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if ffmpeg_exe and Path(ffmpeg_exe).exists() and self.output_path.suffix.lower() == ".mp4":
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self.codec_used = "h264_libx264"
        else:
            webm_path = self.output_path.with_suffix(".webm")
            fourcc = cv2.VideoWriter_fourcc(*"VP80")
            self._cv_writer = cv2.VideoWriter(
                str(webm_path), fourcc, self.fps, (self.width, self.height)
            )
            if not self._cv_writer.isOpened():
                raise RuntimeError(f"Failed to open browser-compatible video writer for {webm_path}")
            self.output_path = webm_path
            self.codec_used = "vp8_webm"
        return self

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            _, stderr = self._proc.communicate()
            if self._proc.returncode != 0 and exc_type is None:
                raise RuntimeError(
                    f"FFmpeg H.264 encoding failed ({self._proc.returncode}): "
                    f"{stderr.decode('utf-8', errors='ignore')[-400:]}"
                )
        if self._cv_writer is not None:
            self._cv_writer.release()


def inspect_video_codec(video_path: Path) -> dict[str, Any]:
    """Inspect video container/codec metadata and verify browser-compatible FourCC (not mp4v)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {
        "path": str(video_path),
        "fourcc": fourcc,
        "is_browser_friendly": fourcc.lower() in {"avc1", "h264", "x264", "vp80", "vp90"},
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 3),
    }
