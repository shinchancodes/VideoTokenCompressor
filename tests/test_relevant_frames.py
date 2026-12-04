"""Unit tests for relevant_frames."""

from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest
from PIL import Image

from relevant_frames import get_relevant_frames
from relevant_frames.video import extract_1fps_frames


class DummyMatcher:
    """Deterministic matcher stub for testing without downloading CLIP weights."""

    def __init__(self, scores: List[float]) -> None:
        self._scores = scores

    def score_frames(self, prompt: str, images: List[Image.Image]) -> List[float]:
        return self._scores[: len(images)]


def _create_synthetic_video(path: Path, fps: int = 2, duration_sec: int = 25) -> None:
    """Create a synthetic MP4 video with solid-color frames."""
    width, height = 64, 64
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    try:
        total_frames = fps * duration_sec
        for i in range(total_frames):
            frame = np.full((height, width, 3), i % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_extract_1fps_frames(tmp_path: Path) -> None:
    video_path = tmp_path / "test.mp4"
    _create_synthetic_video(video_path, fps=2, duration_sec=5)

    frames = extract_1fps_frames(str(video_path))
    assert len(frames) == 5
    assert [idx for idx, _, _ in frames] == [0, 2, 4, 6, 8]


def test_get_relevant_frames_returns_outliers_sorted(tmp_path: Path) -> None:
    video_path = tmp_path / "long.mp4"
    _create_synthetic_video(video_path, fps=1, duration_sec=10)

    # 8 background frames around 0.20, 2 clear high-score outliers
    scores = [0.20, 0.21, 0.19, 0.20, 0.85, 0.20, 0.21, 0.19, 0.92, 0.20]
    matcher = DummyMatcher(scores)

    results = get_relevant_frames(
        "a synthetic frame",
        str(video_path),
        z_threshold=1.5,
        matcher=matcher,
    )

    assert len(results) == 2
    assert [r["score"] for r in results] == pytest.approx([0.92, 0.85])


def test_get_relevant_frames_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        get_relevant_frames("   ", str(tmp_path / "missing.mp4"))

    with pytest.raises(FileNotFoundError):
        get_relevant_frames("a cat", str(tmp_path / "missing.mp4"))
