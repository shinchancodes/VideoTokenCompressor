"""Video reading and frame extraction utilities."""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
from PIL import Image


def extract_frames(
    video_path: str,
    sample_fps: Optional[float] = 1.0,
) -> List[Tuple[int, float, Image.Image]]:
    """Read a video file and extract RGB frames at the requested sampling rate.

    Args:
        video_path: Path to the input video file.
        sample_fps: Target sampling rate in frames per second. If ``None``,
            every frame in the video is extracted.

    Returns:
        A list of ``(frame_index, timestamp_sec, image)`` tuples.

    Raises:
        ValueError: If ``sample_fps`` is non-positive or the video cannot be opened.
        FileNotFoundError: If ``video_path`` does not exist.
    """
    if sample_fps is not None and sample_fps <= 0:
        raise ValueError("sample_fps must be positive or None.")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video file: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 1.0

        frame_step = 1 if sample_fps is None else max(1, round(fps / sample_fps))

        frames: List[Tuple[int, float, Image.Image]] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                timestamp_sec = frame_idx / fps
                frames.append((frame_idx, timestamp_sec, pil_image))

            frame_idx += 1

        return frames
    finally:
        cap.release()


def extract_1fps_frames(video_path: str) -> List[Tuple[int, float, Image.Image]]:
    """Read a video file and extract one RGB frame per second.

    Args:
        video_path: Path to the input video file.

    Returns:
        A list of ``(frame_index, timestamp_sec, image)`` tuples.

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        ValueError: If the video cannot be opened.
    """
    return extract_frames(video_path, sample_fps=1.0)


