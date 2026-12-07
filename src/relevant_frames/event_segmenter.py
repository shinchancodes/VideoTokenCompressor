"""Video event segmentation via MobileNet embeddings, 2D reduction, and DBSCAN."""

from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import umap

from .mobilenet_extractor import MobileNetFeatureExtractor
from .video import extract_frames

_DEFAULT_EXTRACTORS: Dict[str, MobileNetFeatureExtractor] = {}


def _get_default_extractor(model_name: str) -> MobileNetFeatureExtractor:
    """Return a cached MobileNetFeatureExtractor instance for ``model_name``."""
    if model_name not in _DEFAULT_EXTRACTORS:
        _DEFAULT_EXTRACTORS[model_name] = MobileNetFeatureExtractor(
            model_name=model_name
        )
    return _DEFAULT_EXTRACTORS[model_name]


def reduce_to_2d(
    embeddings: np.ndarray,
    *,
    method: Literal["umap", "tsne"] = "umap",
    random_state: int = 42,
    perplexity: float = 30.0,
    n_neighbors: int = 15,
) -> np.ndarray:
    """Reduce frame feature embeddings to 2 dimensions using UMAP or t-SNE.

    Args:
        embeddings: Array of shape ``(n_samples, n_features)``.
        method: Dimensionality reduction algorithm, either ``"umap"`` or ``"tsne"``.
        random_state: Seed for reproducible projections.
        perplexity: Target t-SNE perplexity (clamped automatically for short videos).
        n_neighbors: Target UMAP neighborhood size (clamped for short videos).

    Returns:
        Array of shape ``(n_samples, 2)`` with float32 2D coordinates.

    Raises:
        ValueError: If ``embeddings`` is not 2D or ``method`` is unsupported.
    """
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("embeddings must be a 2D array.")
    if method not in {"umap", "tsne"}:
        raise ValueError(
            f"Unsupported reduction method {method!r}. Expected 'umap' or 'tsne'."
        )

    n_samples = arr.shape[0]
    if n_samples == 0:
        return np.empty((0, 2), dtype=np.float32)
    if n_samples == 1:
        return np.zeros((1, 2), dtype=np.float32)
    if n_samples == 2:
        # UMAP spectral layout and t-SNE require >2 samples; preserve distinctness directly.
        if np.allclose(arr[0], arr[1]):
            return np.zeros((2, 2), dtype=np.float32)
        return np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)

    if method == "tsne":
        effective_perplexity = min(float(perplexity), max(1.0, (n_samples - 1) / 3.0))
        init_mode = "pca" if min(arr.shape) >= 2 and n_samples > 3 else "random"
        reducer = TSNE(
            n_components=2,
            perplexity=effective_perplexity,
            random_state=random_state,
            init=init_mode,
            learning_rate="auto",
        )
        return reducer.fit_transform(arr).astype(np.float32)

    effective_neighbors = max(
        2, min(int(n_neighbors), max(2, n_samples // 3), n_samples - 1)
    )
    # Avoid ARPACK spectral initialization failures on very small frame counts.
    init_mode = "spectral" if n_samples > 4 else "random"
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=effective_neighbors,
        random_state=random_state,
        init=init_mode,
    )
    return np.asarray(reducer.fit_transform(arr), dtype=np.float32)


def cluster_frames(
    coords_2d: np.ndarray,
    *,
    eps: float = 0.5,
    min_samples: int = 2,
    standardize: bool = True,
) -> np.ndarray:
    """Cluster 2D frame coordinates using DBSCAN.

    Args:
        coords_2d: Array of shape ``(n_samples, 2)``.
        eps: Maximum distance between two samples in a neighborhood.
        min_samples: Minimum number of samples required to form a core point.
        standardize: Whether to z-score normalize 2D coordinates before DBSCAN.

    Returns:
        1D integer array of cluster labels aligned with ``coords_2d``.

    Raises:
        ValueError: If ``coords_2d`` shape or DBSCAN parameters are invalid.
    """
    if eps <= 0:
        raise ValueError("eps must be positive.")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1.")

    coords = np.asarray(coords_2d, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords_2d must have shape (n_samples, 2).")

    n_samples = coords.shape[0]
    if n_samples == 0:
        return np.empty((0,), dtype=np.int64)
    if n_samples == 1:
        return np.array([0], dtype=np.int64)

    points = StandardScaler().fit_transform(coords) if standardize else coords
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points).astype(np.int64)


def _resolve_noise_labels(cluster_labels: Sequence[int]) -> List[int]:
    """Merge DBSCAN ``-1`` noise labels into neighboring non-noise clusters."""
    first_valid = next((int(label) for label in cluster_labels if label != -1), None)
    if first_valid is None:
        return [0] * len(cluster_labels)

    resolved: List[int] = []
    current_cluster = first_valid
    for raw_label in cluster_labels:
        label = int(raw_label)
        if label != -1:
            current_cluster = label
        resolved.append(current_cluster)
    return resolved


def group_clusters_into_events(
    frame_indices: Sequence[int],
    cluster_labels: Sequence[int],
) -> List[Dict[str, int]]:
    """Group sequential cluster assignments into contiguous video events.

    Noise points (``-1``) are merged into neighboring clusters before scanning
    for cluster transitions.

    Args:
        frame_indices: Frame numbers aligned with ``cluster_labels``.
        cluster_labels: Cluster IDs produced by DBSCAN.

    Returns:
        List of dicts containing ``event``, ``first_frame``, and ``last_frame``.

    Raises:
        ValueError: If ``frame_indices`` and ``cluster_labels`` differ in length.
    """
    if len(frame_indices) != len(cluster_labels):
        raise ValueError(
            "frame_indices and cluster_labels must have the same length."
        )
    if not frame_indices:
        return []

    resolved_labels = _resolve_noise_labels(cluster_labels)

    events: List[Dict[str, int]] = []
    event = 0
    previous_cluster: Optional[int] = None

    for frame_idx, curr_cluster in zip(frame_indices, resolved_labels):
        if curr_cluster != previous_cluster:
            event += 1
            previous_cluster = curr_cluster
            events.append(
                {
                    "event": event,
                    "first_frame": int(frame_idx),
                    "last_frame": int(frame_idx),
                }
            )
        else:
            events[-1]["last_frame"] = int(frame_idx)

    return events


def segment_video_events(
    video_file_name: str,
    *,
    sample_fps: Optional[float] = 1.0,
    reduction_method: Literal["umap", "tsne"] = "umap",
    eps: float = 0.5,
    min_samples: int = 2,
    model_name: str = "mobilenet_v3_large",
    batch_size: int = 32,
    random_state: int = 42,
    perplexity: float = 30.0,
    n_neighbors: int = 15,
    standardize: bool = True,
    extractor: Optional[Any] = None,
) -> List[Dict[str, int]]:
    """Segment a video into contiguous events and return their frame boundaries.

    Args:
        video_file_name: Path to the input video file.
        sample_fps: Sampling rate in frames per second (default ``1.0``), or
            ``None`` to process every frame.
        reduction_method: 2D projection method (``"umap"`` or ``"tsne"``).
        eps: DBSCAN neighborhood radius.
        min_samples: DBSCAN minimum neighborhood size.
        model_name: MobileNet backbone name when using the default extractor.
        batch_size: Batch size for MobileNet feature extraction.
        random_state: Random seed for 2D projection reproducibility.
        perplexity: Perplexity parameter when ``reduction_method="tsne"``.
        n_neighbors: Neighborhood parameter when ``reduction_method="umap"``.
        standardize: Whether to standardize 2D coordinates before DBSCAN.
        extractor: Optional custom feature extractor implementing
            ``extract_features(images, batch_size=...)``.

    Returns:
        List of event dictionaries with keys ``event``, ``first_frame``, and
        ``last_frame``.
    """
    extracted = extract_frames(video_file_name, sample_fps=sample_fps)
    if not extracted:
        return []

    frame_indices = [frame_idx for frame_idx, _, _ in extracted]
    images = [image for _, _, image in extracted]

    active_extractor = extractor or _get_default_extractor(model_name)
    embeddings = active_extractor.extract_features(images, batch_size=batch_size)

    coords_2d = reduce_to_2d(
        embeddings,
        method=reduction_method,
        random_state=random_state,
        perplexity=perplexity,
        n_neighbors=n_neighbors,
    )
    cluster_labels = cluster_frames(
        coords_2d,
        eps=eps,
        min_samples=min_samples,
        standardize=standardize,
    )
    return group_clusters_into_events(frame_indices, cluster_labels)
