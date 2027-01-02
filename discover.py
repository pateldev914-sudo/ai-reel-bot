"""Pre-render Reel discovery face-quality gates.

The same conservative gates are shared by the discovery pipeline (``main.py``)
and the CPU worker (``server.py``) so low-quality source Reels are skipped
before expensive InsightFace/GFPGAN rendering instead of producing a
plastic or half-swapped output:

* extreme head yaw ``> 32 degrees``
* tiny distant face ``< 110 px`` face width
* heavy motion blur
* hand/hair face occlusion

Only pure Python is required at import time; OpenCV/numpy are imported lazily
inside the image-metric helpers.
"""
from __future__ import annotations

import math

MAX_FACE_YAW_DEGREES = 32.0
MIN_FACE_WIDTH_PX = 110.0
MOTION_BLUR_LAPLACIAN_MIN = 25.0
MOTION_BLUR_ANISOTROPY_RATIO = 5.0
MOTION_BLUR_ANISOTROPY_LAPLACIAN_MAX = 90.0
MAX_FACE_OCCLUSION_RATIO = 0.08
MIN_QUALITY_FRAME_RATIO = 0.35
QUALITY_SAMPLE_FRAMES = 18

QUALITY_REJECTION_PREFIX = "Source Reel skipped by face quality gate"
REASON_LABELS = {
    "extreme_yaw": "extreme head yaw (> 32 degrees)",
    "tiny_face": "tiny distant face (< 110 px face width)",
    "motion_blur": "heavy motion blur",
    "occlusion": "hand/hair face occlusion",
    "no_face": "no clearly visible face",
}


def _bbox(face):
    bbox = getattr(face, "bbox", None)
    try:
        values = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return None
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        return None
    return values


def face_width(face):
    """Return the detected face bounding-box width in pixels."""
    bbox = _bbox(face)
    if bbox is None:
        return 0.0
    return max(0.0, bbox[2] - bbox[0])


def estimate_yaw_degrees(face):
    """Unsigned horizontal head yaw in degrees.

    InsightFace ``face.pose`` is ordered (pitch, yaw, roll). When pose metadata
    is missing, fall back to the ratio of eye-to-nose horizontal asymmetry
    mapped onto 0..90 degrees.
    """
    pose = getattr(face, "pose", None)
    if pose is not None:
        try:
            values = [float(value) for value in pose]
        except (TypeError, ValueError):
            values = []
        if len(values) == 3 and all(math.isfinite(value) for value in values):
            return abs(values[1])
    kps = getattr(face, "kps", None)
    if kps is None:
        return 0.0
    try:
        points = [[float(point[0]), float(point[1])] for point in kps]
    except (TypeError, ValueError, IndexError):
        return 0.0
    if len(points) < 3 or not all(math.isfinite(value) for p in points[:3] for value in p):
        return 0.0
    left_eye, right_eye, nose = points[0], points[1], points[2]
    eye_span = math.hypot(right_eye[0] - left_eye[0], right_eye[1] - left_eye[1])
    if eye_span <= 1e-3:
        return 0.0
    eye_mid_x = 0.5 * (left_eye[0] + right_eye[0])
    ratio = min(1.0, abs(nose[0] - eye_mid_x) * 2.0 / eye_span)
    return ratio * 90.0


def is_extreme_yaw(face, max_yaw_degrees=MAX_FACE_YAW_DEGREES):
    return estimate_yaw_degrees(face) > float(max_yaw_degrees)


def is_tiny_face(face, min_width_px=MIN_FACE_WIDTH_PX):
    return face_width(face) < float(min_width_px)


def _normalized_face_gray(frame, face, size=128):
    """Grayscale face crop resized to a stable 128 px analysis width."""
    import cv2
    import numpy as np

    bbox = _bbox(face)
    if bbox is None or frame is None:
        return None
    height, width = frame.shape[:2]
    x1 = max(0, int(math.floor(bbox[0])))
    y1 = max(0, int(math.floor(bbox[1])))
    x2 = min(width, int(math.ceil(bbox[2])))
    y2 = min(height, int(math.ceil(bbox[3])))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, int(size * max(gray.shape[0], 1) / max(gray.shape[1], 1))),
                      interpolation=cv2.INTER_AREA)
    return gray.astype(np.float32)


def face_sharpness(frame, face):
    """Laplacian variance of the normalized face crop (higher = sharper)."""
    try:
        import cv2
    except Exception:
        return None
    gray = _normalized_face_gray(frame, face)
    if gray is None:
        return None
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def face_blur_metrics(frame, face):
    """Return ``(laplacian_variance, anisotropy_ratio)`` for the face crop."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return None, None
    gray = _normalized_face_gray(frame, face)
    if gray is None:
        return None, None
    laplacian = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy_x = float(np.mean(dx * dx))
    energy_y = float(np.mean(dy * dy))
    stronger = max(energy_x, energy_y)
    weaker = min(energy_x, energy_y)
    anisotropy = stronger / max(weaker, 1e-3)
    return laplacian, anisotropy


def is_motion_blurred(frame, face):
    laplacian, anisotropy = face_blur_metrics(frame, face)
    if laplacian is None:
        return False
    if laplacian < MOTION_BLUR_LAPLACIAN_MIN:
        return True
    # Directional motion smear has strong energy along one axis only while
    # the overall Laplacian sharpness is already soft.
    if (anisotropy is not None and anisotropy >= MOTION_BLUR_ANISOTROPY_RATIO
            and laplacian < MOTION_BLUR_ANISOTROPY_LAPLACIAN_MAX):
        return True
    return False


def assess_face_quality(frame, face, occlusion_ratio=None):
    """Return ``(accepted, reason, metrics)`` for one detected face.

    ``occlusion_ratio`` is the fraction (0..1) of the face contour covered by
    the caller's hand/hair occluder matte. When ``None``, occlusion is not
    evaluated by this pure helper.
    """
    width = face_width(face)
    yaw = estimate_yaw_degrees(face)
    laplacian, anisotropy = face_blur_metrics(frame, face) if frame is not None else (None, None)
    metrics = {
        "face_width_px": round(width, 2),
        "yaw_degrees": round(yaw, 2),
        "laplacian": None if laplacian is None else round(laplacian, 2),
        "anisotropy": None if anisotropy is None else round(anisotropy, 2),
        "occlusion_ratio": None if occlusion_ratio is None else round(float(occlusion_ratio), 4),
    }
    reason = None
    if yaw > MAX_FACE_YAW_DEGREES:
        reason = "extreme_yaw"
    elif width < MIN_FACE_WIDTH_PX:
        reason = "tiny_face"
    elif frame is not None and is_motion_blurred(frame, face):
        reason = "motion_blur"
    elif occlusion_ratio is not None and float(occlusion_ratio) >= MAX_FACE_OCCLUSION_RATIO:
        reason = "occlusion"
    return reason is None, reason, metrics


def summarise_quality(samples):
    """Aggregate per-frame ``(accepted, reason)`` samples into a Reel verdict.

    Returns ``(accepted_ratio, dominant_reason)``. The Reel is renderable only
    when the accepted ratio reaches ``MIN_QUALITY_FRAME_RATIO``.
    """
    results = list(samples or ())
    if not results:
        return 0.0, "no_face"
    accepted = sum(1 for ok, _ in results if ok)
    ratio = accepted / len(results)
    counts: dict[str, int] = {}
    for ok, reason in results:
        if ok:
            continue
        key = reason or "no_face"
        counts[key] = counts.get(key, 0) + 1
    dominant = max(counts, key=counts.get) if counts else "no_face"
    return ratio, dominant


def source_rejection_message(reason):
    label = REASON_LABELS.get(str(reason), str(reason))
    return f"{QUALITY_REJECTION_PREFIX}: {label}. Refusing to render an unwatchable source Reel."


def is_source_quality_rejection(message):
    return QUALITY_REJECTION_PREFIX.casefold() in str(message or "").casefold()


def classify_rejection_reason(message):
    """Return the gate reason key (e.g. ``extreme_yaw``) for a skip message."""
    text = str(message or "").casefold()
    for key, label in REASON_LABELS.items():
        if label.casefold() in text:
            return key
    return "quality"


def _sample_indices(total_frames, count=QUALITY_SAMPLE_FRAMES):
    try:
        total = int(total_frames)
    except (TypeError, ValueError):
        total = 0
    if total <= 0:
        return None
    count = max(1, min(int(count), total))
    if count == 1:
        return [max(0, total // 2)]
    return sorted({int(round(index * (total - 1) / (count - 1))) for index in range(count)})


def assess_video_quality(video_source, analyzer, sample_count=QUALITY_SAMPLE_FRAMES,
                         occlusion_fn=None):
    """Sample frames from a Reel and aggregate the face-quality gate verdict.

    ``analyzer`` must provide ``get(frame) -> list[face]`` (for example an
    InsightFace ``FaceAnalysis`` instance). ``occlusion_fn(frame, face)``
    returns the hand/hair occlusion ratio in ``0..1`` if available. The
    returned dict contains ``accepted``, ``accepted_ratio``, ``reason``,
    ``message`` and per-sample metrics for logging/debugging.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_source))
    if not cap.isOpened():
        return {
            "accepted": True,
            "accepted_ratio": 1.0,
            "reason": None,
            "message": "",
            "samples": [],
            "sampled_frames": 0,
            "decoded_frames": 0,
        }
    samples = []
    sample_metrics = []
    decoded_frames = 0
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        indices = _sample_indices(total, sample_count)
        frames = []
        if indices is not None:
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append((index, frame))
                else:
                    # Some containers seek unreliably; decoders fall back below.
                    break
            if not frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not frames:
            step = None
            if total > 0 and sample_count > 0:
                step = max(1, total // max(1, int(sample_count)))
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if step is None or index % step == 0:
                    frames.append((index, frame))
                    if sample_count and len(frames) >= int(sample_count) and step is None:
                        break
                index += 1
                if sample_count and len(frames) >= max(1, int(sample_count)):
                    break
        decoded_frames = len(frames)
        for index, frame in frames:
            faces = analyzer.get(frame) or []
            if not faces:
                samples.append((False, "no_face"))
                sample_metrics.append({"frame": index, "accepted": False,
                                       "reason": "no_face", "metrics": {}})
                continue
            face = max(faces, key=face_width)
            occlusion = None
            if occlusion_fn is not None:
                try:
                    occlusion = float(occlusion_fn(frame, face))
                except Exception:
                    occlusion = None
            ok, reason, metrics = assess_face_quality(frame, face, occlusion_ratio=occlusion)
            samples.append((ok, reason))
            sample_metrics.append({"frame": index, "accepted": bool(ok),
                                   "reason": reason, "metrics": metrics})
    finally:
        cap.release()
    ratio, dominant = summarise_quality(samples)
    accepted = bool(samples) and ratio >= MIN_QUALITY_FRAME_RATIO
    if not samples:
        # Never reject a Reel only because the container could not report/read
        # sampled frames here; downstream rendering still validates coverage.
        accepted = True
        dominant = None
    return {
        "accepted": accepted,
        "accepted_ratio": round(float(ratio), 4),
        "reason": None if accepted else dominant,
        "message": "" if accepted else source_rejection_message(dominant),
        "samples": sample_metrics,
        "sampled_frames": len(samples),
        "decoded_frames": decoded_frames,
    }
