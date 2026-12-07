"""Unit tests for keyframe selection."""

import pytest

from relevant_frames import keyframes


def test_get_keyframes_proportional_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Select top-scoring frames per event proportional to relevant frame counts."""
    sample_frames = [
        {"frame_index": 1, "timestamp_sec": 1.0, "score": 0.9, "image": "img1"},
        {"frame_index": 2, "timestamp_sec": 2.0, "score": 0.7, "image": "img2"},
        {"frame_index": 3, "timestamp_sec": 3.0, "score": 0.8, "image": "img3"},
        {"frame_index": 10, "timestamp_sec": 10.0, "score": 0.6, "image": "img10"},
        {"frame_index": 11, "timestamp_sec": 11.0, "score": 0.95, "image": "img11"},
        {"frame_index": 12, "timestamp_sec": 12.0, "score": 0.5, "image": "img12"},
    ]
    sample_events = [
        {"event": 1, "first_frame": 0, "last_frame": 5},
        {"event": 2, "first_frame": 6, "last_frame": 15},
    ]

    monkeypatch.setattr(keyframes, "get_relevant_frames", lambda q, v: sample_frames)
    monkeypatch.setattr(keyframes, "segment_video_events", lambda v: sample_events)

    result = keyframes.get_keyframes("dummy.mp4", "a person", keyframe_budget=4)

    assert set(result.keys()) == {1, 2}
    assert [f["frame_index"] for f in result[1]] == [1, 3]
    assert [f["frame_index"] for f in result[2]] == [11, 10]


def test_get_keyframes_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Handle empty inputs, zero budget, and negative budget."""
    with pytest.raises(ValueError, match="non-negative"):
        keyframes.get_keyframes("dummy.mp4", "query", keyframe_budget=-1)

    assert keyframes.get_keyframes("dummy.mp4", "query", keyframe_budget=0) == {}

    monkeypatch.setattr(keyframes, "get_relevant_frames", lambda q, v: [])
    monkeypatch.setattr(
        keyframes,
        "segment_video_events",
        lambda v: [{"event": 1, "first_frame": 0, "last_frame": 5}],
    )
    assert keyframes.get_keyframes("dummy.mp4", "query", keyframe_budget=3) == {}

    monkeypatch.setattr(
        keyframes,
        "get_relevant_frames",
        lambda q, v: [{"frame_index": 1, "timestamp_sec": 1.0, "score": 0.8, "image": "i"}],
    )
    monkeypatch.setattr(keyframes, "segment_video_events", lambda v: [])
    assert keyframes.get_keyframes("dummy.mp4", "query", keyframe_budget=3) == {}


def test_get_keyframes_debug(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print debug counts and save selected keyframe images when debug=True."""
    from PIL import Image

    img1 = Image.new("RGB", (4, 4), color="red")
    img2 = Image.new("RGB", (4, 4), color="blue")
    sample_frames = [
        {"frame_index": 1, "timestamp_sec": 1.0, "score": 0.9, "image": img1},
        {"frame_index": 2, "timestamp_sec": 2.0, "score": 0.7, "image": img2},
    ]
    sample_events = [{"event": 1, "first_frame": 0, "last_frame": 5}]

    monkeypatch.setattr(keyframes, "get_relevant_frames", lambda q, v: sample_frames)
    monkeypatch.setattr(keyframes, "segment_video_events", lambda v: sample_events)

    debug_dir = tmp_path / "dbg"
    result = keyframes.get_keyframes(
        "dummy.mp4", "query", keyframe_budget=1, debug=True, debug_dir=str(debug_dir)
    )

    assert len(result[1]) == 1
    out = capsys.readouterr().out
    assert "Relevant frames: 2" in out
    assert "Events: 1" in out
    assert "Event 1: 2 relevant frames, 1 keyframes selected" in out
    assert "Total keyframes: 1" in out
    assert (debug_dir / "event_1_frame_1.png").exists()
