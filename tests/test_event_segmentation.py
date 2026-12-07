"""Unit tests for video event segmentation."""

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest
from PIL import Image

from relevant_frames import segment_video_events
from relevant_frames.event_segmenter import (
    cluster_frames,
    group_clusters_into_events,
    reduce_to_2d,
)
from relevant_frames.mobilenet_extractor import MobileNetFeatureExtractor
from relevant_frames.video import extract_frames


class DummyColorFeatureExtractor:
    """Deterministic stub encoding each image's mean RGB color into a feature vector."""

    def extract_features(
        self,
        images: List[Image.Image],
        batch_size: int = 32,
    ) -> np.ndarray:
        features = []
        for img in images:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32)
            mean_rgb = arr.mean(axis=(0, 1))
            # Pad to a 16-d embedding so UMAP/t-SNE behave realistically.
            vec = np.concatenate([mean_rgb, np.zeros(13, dtype=np.float32)])
            features.append(vec)
        return np.vstack(features) if features else np.empty((0, 16), dtype=np.float32)


def _create_scene_video(
    path: Path,
    scenes: List[Tuple[Tuple[int, int, int], int]],
    fps: int = 2,
) -> None:
    """Write an MP4 video composed of distinct solid-color scenes (BGR values)."""
    width, height = 64, 64
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    try:
        for bgr_color, frame_count in scenes:
            frame = np.full((height, width, 3), bgr_color, dtype=np.uint8)
            for _ in range(frame_count):
                writer.write(frame)
    finally:
        writer.release()


def test_extract_frames_sampling_options(tmp_path: Path) -> None:
    video_path = tmp_path / "sampling.mp4"
    _create_scene_video(video_path, scenes=[((10, 20, 30), 6)], fps=2)

    frames_1fps = extract_frames(str(video_path), sample_fps=1.0)
    assert [idx for idx, _, _ in frames_1fps] == [0, 2, 4]

    frames_all = extract_frames(str(video_path), sample_fps=None)
    assert [idx for idx, _, _ in frames_all] == [0, 1, 2, 3, 4, 5]

    with pytest.raises(ValueError):
        extract_frames(str(video_path), sample_fps=0)


@pytest.mark.parametrize(
    "model_name,expected_dim",
    [
        ("mobilenet_v3_large", 960),
        ("mobilenet_v3_small", 576),
        ("mobilenet_v2", 1280),
    ],
)
def test_mobilenet_feature_extractor_shapes(
    model_name: str, expected_dim: int
) -> None:
    extractor = MobileNetFeatureExtractor(
        model_name=model_name, device="cpu", pretrained=False
    )
    images = [
        Image.new("RGB", (64, 64), color=(255, 0, 0)),
        Image.new("RGB", (64, 64), color=(0, 255, 0)),
        Image.new("RGB", (64, 64), color=(0, 0, 255)),
    ]
    features = extractor.extract_features(images, batch_size=2)
    assert features.shape == (3, expected_dim)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_mobilenet_feature_extractor_validation() -> None:
    with pytest.raises(ValueError):
        MobileNetFeatureExtractor(model_name="unknown_model")

    extractor = MobileNetFeatureExtractor(device="cpu", pretrained=False)
    assert extractor.extract_features([]).shape == (0, 0)
    with pytest.raises(ValueError):
        extractor.extract_features([], batch_size=0)


@pytest.mark.parametrize("method", ["umap", "tsne"])
@pytest.mark.parametrize("n_samples", [0, 1, 2, 6])
def test_reduce_to_2d_edge_cases(method: str, n_samples: int) -> None:
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(n_samples, 16)).astype(np.float32)
    coords = reduce_to_2d(embeddings, method=method, random_state=42)
    assert coords.shape == (n_samples, 2)
    assert np.isfinite(coords).all()


def test_reduce_to_2d_validation() -> None:
    with pytest.raises(ValueError):
        reduce_to_2d(np.zeros((5,), dtype=np.float32))
    with pytest.raises(ValueError):
        reduce_to_2d(np.zeros((5, 4), dtype=np.float32), method="pca")  # type: ignore[arg-type]


def test_cluster_frames_and_validation() -> None:
    coords = np.array(
        [[0.0, 0.0], [0.01, 0.0], [10.0, 10.0], [10.01, 10.0]], dtype=np.float32
    )
    labels = cluster_frames(coords, eps=0.5, min_samples=2, standardize=True)
    assert labels.shape == (4,)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]

    with pytest.raises(ValueError):
        cluster_frames(coords, eps=0)
    with pytest.raises(ValueError):
        cluster_frames(coords, min_samples=0)
    with pytest.raises(ValueError):
        cluster_frames(np.zeros((4, 3), dtype=np.float32))


def test_group_clusters_into_events_and_noise_merging() -> None:
    # Re-entering cluster 0 should create a distinct third event.
    events = group_clusters_into_events(
        [0, 2, 4, 6, 8],
        [0, 0, 1, 1, 0],
    )
    assert events == [
        {"event": 1, "first_frame": 0, "last_frame": 2},
        {"event": 2, "first_frame": 4, "last_frame": 6},
        {"event": 3, "first_frame": 8, "last_frame": 8},
    ]

    # Leading, internal, and trailing -1 noise points merge into neighbors.
    merged = group_clusters_into_events(
        [0, 1, 2, 3, 4, 5, 6],
        [-1, 0, -1, 0, 1, -1, 2],
    )
    assert merged == [
        {"event": 1, "first_frame": 0, "last_frame": 3},
        {"event": 2, "first_frame": 4, "last_frame": 5},
        {"event": 3, "first_frame": 6, "last_frame": 6},
    ]

    # All-noise fallback returns a single event spanning all frames.
    all_noise = group_clusters_into_events([10, 20, 30], [-1, -1, -1])
    assert all_noise == [{"event": 1, "first_frame": 10, "last_frame": 30}]

    assert group_clusters_into_events([], []) == []
    with pytest.raises(ValueError):
        group_clusters_into_events([0, 1], [0])


@pytest.mark.parametrize("reduction_method", ["umap", "tsne"])
def test_segment_video_events_end_to_end_stub(
    tmp_path: Path, reduction_method: str
) -> None:
    video_path = tmp_path / f"events_{reduction_method}.mp4"
    # 1 FPS video, 15 frames total: 5 red, 5 green, 5 blue.
    _create_scene_video(
        video_path,
        scenes=[
            ((0, 0, 240), 5),
            ((0, 240, 0), 5),
            ((240, 0, 0), 5),
        ],
        fps=1,
    )

    events = segment_video_events(
        str(video_path),
        sample_fps=1.0,
        reduction_method=reduction_method,  # type: ignore[arg-type]
        eps=0.5,
        min_samples=2,
        extractor=DummyColorFeatureExtractor(),
    )

    assert events == [
        {"event": 1, "first_frame": 0, "last_frame": 4},
        {"event": 2, "first_frame": 5, "last_frame": 9},
        {"event": 3, "first_frame": 10, "last_frame": 14},
    ]


def test_segment_video_events_with_untrained_mobilenet(tmp_path: Path) -> None:
    video_path = tmp_path / "mobilenet_smoke.mp4"
    _create_scene_video(
        video_path,
        scenes=[((20, 20, 20), 4), ((220, 220, 220), 4)],
        fps=1,
    )

    extractor = MobileNetFeatureExtractor(
        model_name="mobilenet_v3_small", device="cpu", pretrained=False
    )
    events = segment_video_events(
        str(video_path),
        sample_fps=1.0,
        reduction_method="tsne",
        extractor=extractor,
    )

    assert len(events) >= 1
    assert events[0]["event"] == 1
    assert events[0]["first_frame"] == 0
    assert events[-1]["last_frame"] == 7
