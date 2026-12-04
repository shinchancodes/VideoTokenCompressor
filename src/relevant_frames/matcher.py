"""High-level frame matching orchestration."""

from typing import Any, Dict, List, Optional

import numpy as np

from .clip_matcher import ClipMatcher
from .video import extract_1fps_frames

DEFAULT_Z_THRESHOLD = 1.5
_DEFAULT_MATCHER: Optional[ClipMatcher] = None


def _get_default_matcher() -> ClipMatcher:
    """Return a shared ClipMatcher instance."""
    global _DEFAULT_MATCHER
    if _DEFAULT_MATCHER is None:
        _DEFAULT_MATCHER = ClipMatcher()
    return _DEFAULT_MATCHER


def get_relevant_frames(
    prompt: str,
    video_file_name: str,
    *,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    matcher: Optional[ClipMatcher] = None,
) -> List[Dict[str, Any]]:
    """Extract 1 FPS frames from a video and return upper-outlier matches.

    Args:
        prompt: Text description of the target frames.
        video_file_name: Path to the video file.
        z_threshold: Number of standard deviations above the mean required
            for a frame's similarity score to be considered an outlier.
        matcher: Optional custom ``ClipMatcher`` instance.

    Returns:
        A list of outlier frame dicts sorted by descending score, each with keys:
        ``frame_index``, ``timestamp_sec``, ``score``, and ``image``.
    """
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")
    if z_threshold <= 0:
        raise ValueError("z_threshold must be a positive number.")

    extracted = extract_1fps_frames(video_file_name)
    if not extracted:
        return []

    images = [item[2] for item in extracted]
    active_matcher = matcher or _get_default_matcher()
    scores = np.asarray(active_matcher.score_frames(prompt, images), dtype=float).ravel()

    if scores.size < 2:
        return []

    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores))
    if std_score == 0.0:
        return []

    cutoff = mean_score + z_threshold * std_score
    print(f"Mean score: {mean_score:.4f}, Std score: {std_score:.4f}, Cutoff: {cutoff:.4f}")

    matches: List[Dict[str, Any]] = [
        {
            "frame_index": frame_idx,
            "timestamp_sec": timestamp_sec,
            "score": float(score),
            "image": image,
        }
        for (frame_idx, timestamp_sec, image), score in zip(extracted, scores)
        if score > cutoff
    ]

    matches.sort(key=lambda item: item["score"], reverse=True)
    return matches
