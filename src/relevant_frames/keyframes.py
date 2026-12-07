"""Keyframe selection combining semantic relevance and event segmentation."""

from pathlib import Path
from typing import Any, Dict, List

from .event_segmenter import segment_video_events
from .matcher import get_relevant_frames


def get_keyframes(
    video_filename: str,
    query: str,
    keyframe_budget: int,
    *,
    debug: bool = False,
    debug_dir: str = "debug_keyframes",
) -> Dict[int, List[Dict[str, Any]]]:
    """Select top-scoring keyframes per video event within a total budget.

    Args:
        video_filename: Path to the video file.
        query: Text description of the target frames.
        keyframe_budget: Maximum total number of keyframes to select.
        debug: If ``True``, print debug counts and save selected keyframe images.
        debug_dir: Directory where debug keyframe images are saved when ``debug=True``.

    Returns:
        A dictionary mapping each ``event`` ID to a list of selected keyframe
        dicts (each containing ``frame_index``, ``timestamp_sec``, ``score``,
        and ``image``), ordered by descending score within each event.

    Raises:
        ValueError: If ``keyframe_budget`` is negative.
    """
    if keyframe_budget < 0:
        raise ValueError("keyframe_budget must be non-negative.")
    if keyframe_budget == 0:
        return {}

    relevant_frames = get_relevant_frames(query, video_filename)
    events = segment_video_events(video_filename)
    if debug:
        print(f"Relevant frames: {len(relevant_frames)}")
        print(f"Events: {len(events)}")
    if not relevant_frames or not events:
        return {}

    total_relevant_frames = len(relevant_frames)
    result: Dict[int, List[Dict[str, Any]]] = {}
    remaining_budget = keyframe_budget
    total_keyframes = 0

    out_dir = Path(debug_dir) if debug else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for event in events:
        event_id = int(event["event"])
        first_frame = int(event["first_frame"])
        last_frame = int(event["last_frame"])

        event_frames = [
            frame
            for frame in relevant_frames
            if first_frame <= int(frame["frame_index"]) <= last_frame
        ]
        event_frames.sort(key=lambda item: float(item["score"]), reverse=True)

        raw_quota = (len(event_frames) / total_relevant_frames) * keyframe_budget
        num_keyframes = min(len(event_frames), round(raw_quota), remaining_budget)
        selected = event_frames[:num_keyframes]
        result[event_id] = selected
        remaining_budget -= num_keyframes
        total_keyframes += len(selected)

        if debug:
            print(
                f"Event {event_id}: {len(event_frames)} relevant frames, "
                f"{len(selected)} keyframes selected"
            )
            if out_dir is not None:
                for frame in selected:
                    image = frame.get("image")
                    if hasattr(image, "save"):
                        image.save(
                            out_dir / f"event_{event_id}_frame_{frame['frame_index']}.png"
                        )

    if debug:
        print(f"Total keyframes: {total_keyframes}")

    return result
