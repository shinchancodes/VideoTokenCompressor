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
