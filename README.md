# relevant-frames

A modular Python package to extract 1 FPS frames from a video and return up to 20 frames matching a text prompt using CLIP.

## Installation

```bash
pip install .
```

## Usage

### Prompt-based frame matching

```python
from relevant_frames import get_relevant_frames

matches = get_relevant_frames("a person riding a bicycle", "sample.mp4")
for match in matches:
    print(match["timestamp_sec"], match["score"])
```

### Video event segmentation

```python
from relevant_frames import segment_video_events

events = segment_video_events("sample.mp4", reduction_method="umap")
for event in events:
    print(event["event"], event["first_frame"], event["last_frame"])
```

### Keyframe selection

```python
from relevant_frames import get_keyframes

keyframes_by_event = get_keyframes(
    "sample.mp4",
    "a person riding a bicycle",
    keyframe_budget=10,
    debug=True,  # prints counts and saves selected frames to debug_keyframes/
)
for event_id, frames in keyframes_by_event.items():
    print(event_id, [f["frame_index"] for f in frames])
```
