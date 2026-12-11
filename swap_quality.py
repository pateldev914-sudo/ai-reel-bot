"""Pure face-swap quality gate shared by the worker and unit tests."""

MIN_SWAPPED_FRAME_RATIO = 0.20
INSUFFICIENT_FACE_MESSAGE = "Insufficient human face detection in reel; refusing to publish unswapped video."


def require_face_swap_coverage(total_frames: int, swapped_frames: int) -> float:
    ratio = swapped_frames / max(total_frames, 1)
    if swapped_frames == 0 or ratio < MIN_SWAPPED_FRAME_RATIO:
        raise ValueError(INSUFFICIENT_FACE_MESSAGE)
    return ratio
