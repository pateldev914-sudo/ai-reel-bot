from __future__ import annotations
import hashlib, ipaddress, json, math, os, re, shutil, socket, subprocess, tempfile, threading, time, zipfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
import cv2, imageio_ffmpeg, insightface, numpy as np, requests
import discover
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis
from pydantic import BaseModel, HttpUrl
from swap_quality import require_face_swap_coverage

BASE = Path(__file__).resolve().parent
MODELS, STATIC, WORK = BASE / 'models', BASE / 'static', BASE / 'work'
for d in (MODELS, STATIC, WORK): d.mkdir(parents=True, exist_ok=True)
API_KEY = os.environ.get('REEL_API_KEY', '').strip()
if not API_KEY: raise RuntimeError('Set REEL_API_KEY before starting the server.')
SWAP_URL = 'https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx'
SWAP_SHA = 'e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af'
BUFFALO_URL = 'https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip'
BUFFALO_SHA = '80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f'
SWAPPER_FILE = MODELS / 'inswapper_128.onnx'
RESTORE_FILE = MODELS / 'GFPGANv1.4.onnx'
RESTORE_URL = 'https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx'
RESTORE_SHA = 'accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385'
RESTORE_MIN_BYTES, RESTORE_MAX_BYTES = 300*1024**2, 400*1024**2
GFPGAN_FACE_WEIGHT = 0.28
# Natural detail-preserving restoration: only 28% GFPGAN restored crop blended
# with 72% of the INTER_LANCZOS4-upscaled aligned swap so pores, lips, skin
# texture and scene lighting survive without the waxy GFPGAN look.
GFPGAN_RESTORED_BLEND = 0.28
GFPGAN_PRE_DETAIL_BLEND = 0.72
RESTORE_UNSHARP_AMOUNT = 0.22
RESTORE_UNSHARP_RADIUS = 1.0
RESTORE_DETAIL_SIGMA = 1.2
RESTORE_TEXTURE_SCALE_MIN = 0.25
RESTORE_TEXTURE_SCALE_MAX = 1.05
RESTORE_NOISE_SIGMA_MAX = 4.5
RESTORE_NOISE_MIN_SIGMA = 0.35
RESTORE_TEXTURE_BLEND_AMOUNT = 0.18
LAPLACIAN_PYRAMID_LEVELS = 4
TIGHT_MATTE_ERODE_RATIO = 0.035
TIGHT_MATTE_MIN_ERODE_PX = 2
TARGET_MICRO_DETAIL_BLEND = 0.18
TARGET_MICRO_DETAIL_SIGMA = 3.0
REFERENCE_AVERAGING_ENABLED_DEFAULT = False
MAX_VIDEO_BYTES, MAX_IMAGE_BYTES, MAX_SECONDS, MAX_LONG_EDGE = 400*1024**2, 30*1024**2, 90, 1920
lock, face_app, swapper, restorer = threading.Lock(), None, None, None

class SwapRequest(BaseModel):
    video_url: HttpUrl
    image_url: HttpUrl
    public_base_url: HttpUrl
    caption: str = ''
    account_id: str = ''
    reel_id: str = ''

def public_ip(value):
    return ipaddress.ip_address(value.split('%', 1)[0]).is_global

def check_host(host):
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    if not addresses or any(not public_ip(item[4][0]) for item in addresses):
        raise ValueError('Input URL resolves to a non-public address.')

DOWNLOAD_HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36', 'Accept': '*/*'}

def download(url, path, limit, label='input'):
    parsed = urlparse(url)
    if parsed.scheme != 'https' or not parsed.hostname: raise ValueError('Only HTTPS URLs are accepted.')
    check_host(parsed.hostname)
    # Instagram/CDN and public model hosts occasionally return 429/5xx even
    # after a successful URL probe. Retry those transient responses, but do
    # not retry permanent 4xx errors or silently accept partial downloads.
    last_failure = 'unknown error'
    for attempt in range(4):
        size = 0
        path.unlink(missing_ok=True)
        try:
            with requests.get(url, headers=DOWNLOAD_HEADERS, stream=True, timeout=(20, 120), allow_redirects=True) as response:
                final = urlparse(response.url)
                if final.scheme != 'https' or not final.hostname: raise ValueError('Redirect must remain HTTPS.')
                check_host(final.hostname)
                if response.status_code in (408, 425, 429) or response.status_code >= 500:
                    last_failure = f'HTTP {response.status_code}'
                    if attempt < 3:
                        time.sleep((2, 5, 12)[attempt])
                        continue
                response.raise_for_status()
                with path.open('wb') as output:
                    for chunk in response.iter_content(1024*1024):
                        if chunk:
                            size += len(chunk)
                            if size > limit: raise ValueError(f'Input exceeds {limit//1024**2} MB.')
                            output.write(chunk)
            if not size: raise ValueError('Downloaded input was empty.')
            return
        except requests.RequestException as exc:
            last_failure = type(exc).__name__
            path.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep((2, 5, 12)[attempt])
                continue
        except Exception:
            path.unlink(missing_ok=True)
            raise
    path.unlink(missing_ok=True)
    raise RuntimeError(f'{label} download failed after 4 attempts ({last_failure}); host={parsed.hostname}.')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def ensure_models():
    pack = MODELS / 'buffalo_l'
    if not (pack / 'det_10g.onnx').exists():
        archive = WORK / 'buffalo_l.zip'
        download(BUFFALO_URL, archive, 400*1024**2, 'InsightFace buffalo_l model')
        if digest(archive) != BUFFALO_SHA:
            archive.unlink(missing_ok=True); raise RuntimeError('buffalo_l SHA-256 check failed.')
        pack.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(archive) as z:
                for item in z.infolist():
                    name = Path(item.filename).name
                    if name.endswith('.onnx'):
                        with z.open(item) as source, (pack/name).open('wb') as target: shutil.copyfileobj(source, target)
        finally: archive.unlink(missing_ok=True)
    if not SWAPPER_FILE.exists():
        tmp = WORK / 'inswapper_128.onnx.download'
        download(SWAP_URL, tmp, 700*1024**2, 'InsightFace swapper model')
        if digest(tmp) != SWAP_SHA:
            tmp.unlink(missing_ok=True); raise RuntimeError('inswapper SHA-256 check failed.')
        tmp.replace(SWAPPER_FILE)
    if not RESTORE_FILE.exists() or not RESTORE_MIN_BYTES <= RESTORE_FILE.stat().st_size <= RESTORE_MAX_BYTES or digest(RESTORE_FILE) != RESTORE_SHA:
        tmp = WORK / 'GFPGANv1.4.onnx.download'
        try:
            download(RESTORE_URL, tmp, RESTORE_MAX_BYTES, 'GFPGAN face restoration model')
            if not RESTORE_MIN_BYTES <= tmp.stat().st_size <= RESTORE_MAX_BYTES or digest(tmp) != RESTORE_SHA:
                raise RuntimeError('GFPGAN size or SHA-256 check failed.')
            tmp.replace(RESTORE_FILE)
        finally:
            tmp.unlink(missing_ok=True)

class _FeatheredFaceSwapper:
    """Paste an aligned InsightFace swap back through a smooth face matte.

    InsightFace's built-in ``paste_back=True`` warps the whole aligned 128x128
    square into the frame, replacing hair/background inside that square.  This
    wrapper requests the aligned fake face plus affine matrix and performs an
    inverse warp with a feathered elliptical matte clipped to [0, 1] before a
    rounded, clipped float composite.
    """

    def __init__(self, model):
        self.model = model

    def get(self, frame, target_face, source_face, paste_back=True):
        if not paste_back:
            return self.model.get(frame, target_face, source_face, paste_back=False)
        try:
            result = self.model.get(frame, target_face, source_face, paste_back=False)
        except Exception:
            return self.model.get(frame, target_face, source_face, paste_back=True)
        if not (isinstance(result, tuple) and len(result) == 2):
            return result
        fake, matrix = result
        fake = np.asarray(fake)
        if fake.ndim != 3 or fake.shape[2] != 3 or matrix is None:
            return self.model.get(frame, target_face, source_face, paste_back=True)
        height, width = frame.shape[:2]
        size = int(fake.shape[0])
        inverse = cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float64))
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        nx = (xx - (size - 1) * 0.5) / max(size * 0.43, 1.0)
        ny = (yy - (size - 1) * 0.52) / max(size * 0.48, 1.0)
        radius = np.sqrt(nx * nx + ny * ny)
        matte = np.clip((1.04 - radius) / 0.18, 0.0, 1.0)
        matte = (matte * matte * (3.0 - 2.0 * matte)).astype(np.float32)
        warped_fake = cv2.warpAffine(fake, inverse, (width, height),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        warped_matte = cv2.warpAffine(matte, inverse, (width, height),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        warped_matte = np.clip(warped_matte, 0.0, 1.0)[:, :, None]
        blended = (warped_fake.astype(np.float32) * warped_matte
                   + frame.astype(np.float32) * (1.0 - warped_matte))
        return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def load_models():
    global face_app, swapper, restorer
    if face_app is None:
        ensure_models()
        face_app = FaceAnalysis(name='buffalo_l', root=str(BASE), providers=['CPUExecutionProvider'])
        face_app.prepare(ctx_id=-1, det_size=(640, 640))
        raw_swapper = insightface.model_zoo.get_model(
            str(SWAPPER_FILE), providers=['CPUExecutionProvider'])
        swapper = _FeatheredFaceSwapper(raw_swapper)
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        restorer = ort.InferenceSession(str(RESTORE_FILE), sess_options=options, providers=['CPUExecutionProvider'])
    return face_app, swapper

REFERENCE_EMBEDDING_MIN_NORM = 1e-4
MAX_REFERENCE_IMAGES = 8


def _normalized_reference_embedding(face):
    """Return the unit-length InsightFace embedding for one reference face."""
    embedding = getattr(face, 'normed_embedding', None)
    if embedding is None:
        return None
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vector.size == 0 or not np.isfinite(vector).all():
        return None
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < REFERENCE_EMBEDDING_MIN_NORM:
        return None
    return (vector / norm).astype(np.float32)


def _average_reference_embedding(faces):
    """L2-normalize each valid reference embedding, average and re-normalize.

    Averaging multiple angles of the same character yields a pose-stable
    identity vector for InsightFace's inswapper latch.
    """
    vectors = []
    for face in faces or ():
        vector = _normalized_reference_embedding(face)
        if vector is not None:
            vectors.append(vector)
    if not vectors:
        return None
    dimension = vectors[0].shape
    vectors = [vector for vector in vectors if vector.shape == dimension]
    if not vectors:
        return None
    mean = np.mean(np.stack(vectors, axis=0), axis=0)
    norm = float(np.linalg.norm(mean))
    if not math.isfinite(norm) or norm < REFERENCE_EMBEDDING_MIN_NORM:
        return None
    return (mean / norm).astype(np.float32)


def _largest_face(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: float(
        max(0.0, f.bbox[2] - f.bbox[0]) * max(0.0, f.bbox[3] - f.bbox[1])))


def _decode_reference_image(image):
    """Decode one reference (array, path or encoded bytes); return None if unreadable."""
    if image is None:
        return None
    if isinstance(image, np.ndarray):
        return image if image.size else None
    try:
        if isinstance(image, (bytes, bytearray)):
            buffer = np.frombuffer(bytes(image), dtype=np.uint8)
            return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        decoded = cv2.imread(str(image))
        return decoded if decoded is not None and decoded.size else None
    except (OSError, TypeError, ValueError):
        return None


def _build_source_face(analysis, primary_image, reference_images=None,
                       allow_references=REFERENCE_AVERAGING_ENABLED_DEFAULT):
    """Build the identity source face from the clean real primary image.

    Synthetic/GFPGAN reference sheets must never be averaged into the identity:
    they flatten skin texture and shift the embedding toward the generator's
    average face. Extra ``reference_images`` (arrays, paths or encoded bytes)
    are therefore ignored by default and only averaged when the caller
    explicitly opts in (``allow_references=True``) with genuine unedited
    multi-angle photos of the same person.
    """
    primary_refs = analysis.get(primary_image) or []
    if not primary_refs:
        raise ValueError('No face found in the character image.')
    primary_face = _largest_face(primary_refs)
    reference_faces = [primary_face]
    if allow_references:
        extra_sources = list(reference_images or ())[:MAX_REFERENCE_IMAGES]
        for extra in extra_sources:
            decoded = _decode_reference_image(extra)
            if decoded is None:
                continue
            try:
                extra_refs = analysis.get(decoded) or []
            except Exception:
                extra_refs = []
            extra_face = _largest_face(extra_refs)
            if extra_face is not None:
                reference_faces.append(extra_face)
    averaged = _average_reference_embedding(reference_faces) if len(reference_faces) > 1 else None
    fallback = _normalized_reference_embedding(primary_face)
    embedding = averaged if averaged is not None else fallback
    if embedding is None:
        raise ValueError('No valid face embedding found in the character image.')
    # InsightFace inswapper consumes only source_face.normed_embedding.
    return SimpleNamespace(
        bbox=np.asarray(getattr(primary_face, 'bbox', np.zeros(4, dtype=np.float32)), dtype=np.float32),
        kps=getattr(primary_face, 'kps', None),
        normed_embedding=embedding,
        det_score=float(getattr(primary_face, 'det_score', 0.0) or 0.0),
        reference_count=len(reference_faces),
    )

NO_AUDIBLE_AUDIO_MESSAGE = 'Candidate Reel has no audible audio track'
AUDIO_MEAN_VOLUME_MIN_DB = -65.0


def _ffprobe_executable():
    executable = shutil.which('ffprobe')
    if executable:
        return executable
    sibling = Path(imageio_ffmpeg.get_ffmpeg_exe()).with_name(
        'ffprobe.exe' if os.name == 'nt' else 'ffprobe')
    return str(sibling) if sibling.is_file() else ''


def _has_audio_stream(path):
    """Return True only when ffprobe finds an audio stream (codec_type == 'audio')."""
    ffprobe = _ffprobe_executable()
    if not ffprobe:
        raise RuntimeError('ffprobe is required to verify Reel audio.')
    try:
        result = subprocess.run(
            [ffprobe, '-v', 'error', '-select_streams', 'a',
             '-show_entries', 'stream=codec_type', '-of', 'json', str(path)],
            capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    if result.returncode:
        return False
    try:
        streams = (json.loads(result.stdout or '{}') or {}).get('streams') or []
    except (TypeError, ValueError, AttributeError):
        return False
    return any(isinstance(stream, dict) and stream.get('codec_type') == 'audio'
               for stream in streams)


def _mean_audio_volume_db(path):
    """Read ffmpeg volumedetect mean_volume (dB), or None if unmeasurable."""
    try:
        result = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-nostats', '-i', str(path),
             '-map', '0:a:0', '-af', 'volumedetect', '-f', 'null', '-'],
            capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode:
        return None
    match = re.search(r'mean_volume:\s*(-?(?:inf|\d+(?:\.\d+)?))\s*dB',
                      result.stderr or '', re.IGNORECASE)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _require_audible_audio(path):
    """Reject audio-less or silent videos before and after the face-swap."""
    if not _has_audio_stream(path):
        raise RuntimeError(NO_AUDIBLE_AUDIO_MESSAGE)
    mean_volume = _mean_audio_volume_db(path)
    if mean_volume is None or not math.isfinite(mean_volume) or mean_volume <= AUDIO_MEAN_VOLUME_MIN_DB:
        raise RuntimeError(NO_AUDIBLE_AUDIO_MESSAGE)

def _face_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2-x1) * max(0.0, y2-y1)
    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return intersection / max(area_a + area_b - intersection, 1.0)

ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.05
ONE_EURO_D_CUTOFF = 1.0
SCENE_CUT_JUMP_RATIO = 0.35
TRACK_HOLD_MAX_FRAMES = 6
TRACK_HOLD_DECAY = 0.992
TEMPORAL_EMA_ALPHA = 0.75


def _one_euro_alpha(cutoff, dt):
    """Low-pass alpha for a cutoff frequency (Hz) at frame interval dt (s)."""
    cutoff = np.maximum(np.asarray(cutoff, dtype=np.float32), 1e-6)
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / max(float(dt), 1e-9))


def _ema_smooth(current, previous, alpha=TEMPORAL_EMA_ALPHA):
    """Exponential moving average: alpha * current + (1 - alpha) * previous."""
    current = np.asarray(current, dtype=np.float32)
    if previous is None:
        return current.copy()
    previous = np.asarray(previous, dtype=np.float32)
    if previous.shape != current.shape or not np.isfinite(previous).all():
        return current.copy()
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return (alpha * current + (1.0 - alpha) * previous).astype(np.float32)


class OneEuroFilter2D:
    """2D One-Euro adaptive low-pass filter (Casiez et al., CHI 2012).

    A low min_cutoff suppresses static detector wobble while the cutoff rises
    with the low-passed speed (beta * |dx|), so fast head turns are tracked
    with negligible latency instead of the lag of a fixed EMA.
    """

    def __init__(self, min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA,
                 d_cutoff=ONE_EURO_D_CUTOFF):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self):
        self._x = None
        self._raw = None
        self._dx = None
        self._t = None
        return self

    def filter(self, points, timestamp):
        points = np.asarray(points, dtype=np.float32)
        if points.size == 0:
            return points.copy()
        if self._x is None or self._x.shape != points.shape:
            self._x = points.copy()
            self._raw = points.copy()
            self._dx = np.zeros_like(points)
            self._t = float(timestamp)
            return self._x.copy()
        dt = float(timestamp) - self._t
        if dt <= 1e-9:
            return self._x.copy()
        raw_dx = (points - self._raw) / dt
        alpha_d = _one_euro_alpha(self.d_cutoff, dt)
        self._dx = alpha_d * raw_dx + (1.0 - alpha_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        alpha = _one_euro_alpha(cutoff, dt)
        self._x = alpha * points + (1.0 - alpha) * self._x
        self._raw = points.copy()
        self._t = float(timestamp)
        return self._x.copy()


def _smooth_face_keypoints(face, previous_tracks, used_tracks=None, frame_width=None, timestamp=0.0,
                           reset_ratio=SCENE_CUT_JUMP_RATIO,
                           min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA,
                           d_cutoff=ONE_EURO_D_CUTOFF):
    """Apply a per-face 2D One-Euro filter to keypoints and 106 landmarks.

    Filter state travels with the face track and is reset only on a genuine
    scene cut (detected face centre jumping > 35% of frame width).
    """
    used_tracks = used_tracks if used_tracks is not None else set()
    bbox = np.asarray(face.bbox, dtype=np.float32)
    keypoints = np.asarray(face.kps, dtype=np.float32)
    landmarks = getattr(face, 'landmark_2d_106', None)
    landmarks = np.asarray(landmarks, dtype=np.float32) if landmarks is not None else None
    if landmarks is not None and (landmarks.shape != (106, 2) or not np.isfinite(landmarks).all()):
        landmarks = None
    center = (bbox[:2] + bbox[2:]) / 2.0
    diagonal = max(float(np.linalg.norm(bbox[2:] - bbox[:2])), 1.0)
    width_px = max(float(frame_width), 1.0) if frame_width is not None else None
    candidates = []
    for index, previous_track in enumerate(previous_tracks):
        if index in used_tracks:
            continue
        old_box = np.asarray(previous_track.get('raw_bbox', previous_track['bbox']), dtype=np.float32)
        old_center = (old_box[:2] + old_box[2:]) / 2.0
        jump_px = float(np.linalg.norm(center - old_center))
        center_distance = jump_px / diagonal
        old_size = np.maximum(old_box[2:] - old_box[:2], 1.0)
        size = np.maximum(bbox[2:] - bbox[:2], 1.0)
        area_ratio = float(np.prod(old_size) / np.prod(size))
        overlap = _face_iou(bbox, old_box)
        # Keep tracking through fast head turns (up to 35% of frame width) so
        # moderate jumps never discard the adaptive filter state. Larger jumps
        # still pair with the previous track, but are flagged as scene cuts.
        if 0.5 <= area_ratio <= 2.0 and (width_px is not None or overlap >= 0.15 or center_distance <= 0.20):
            candidates.append((overlap - center_distance * 0.1, index, previous_track, jump_px))
    previous = None
    jump_px = 0.0
    if candidates:
        _, index, previous, jump_px = max(candidates, key=lambda item: item[0])
        used_tracks.add(index)
    scene_cut = (previous is not None and width_px is not None
                 and jump_px > reset_ratio * width_px)
    if (previous is None or scene_cut or 'kps_filter' not in previous
            or 'landmark_filter' not in previous):
        kps_filter = OneEuroFilter2D(min_cutoff, beta, d_cutoff)
        landmark_filter = OneEuroFilter2D(min_cutoff, beta, d_cutoff)
    else:
        kps_filter = previous['kps_filter']
        landmark_filter = previous['landmark_filter']
    filtered_kps = kps_filter.filter(keypoints, timestamp)
    face.kps = np.asarray(filtered_kps, dtype=np.float32)
    filtered_landmarks = None
    landmark_shape_ema = None
    if landmarks is not None:
        filtered_landmarks = landmark_filter.filter(landmarks, timestamp)
        # EMA-alpha 0.75 smooths the landmark geometry (shape relative to its
        # centroid) across frames, while the adaptive OneEuro filter carries
        # the centroid so fast head turns stay lag-free.
        landmark_shape = landmarks - landmarks.mean(axis=0)
        previous_shape = None if scene_cut or previous is None else previous.get('landmark_shape_ema')
        landmark_shape_ema = _ema_smooth(landmark_shape, previous_shape, TEMPORAL_EMA_ALPHA)
        filtered_landmarks = landmark_shape_ema + np.asarray(filtered_landmarks, dtype=np.float32).mean(axis=0)
        face.landmark_2d_106 = np.asarray(filtered_landmarks, dtype=np.float32)
    previous_bbox = None if scene_cut or previous is None else previous.get('bbox')
    smoothed_bbox = _ema_smooth(bbox, previous_bbox, TEMPORAL_EMA_ALPHA)
    face.bbox = np.asarray(smoothed_bbox, dtype=np.float32)
    return {
        'bbox': smoothed_bbox,
        'raw_bbox': bbox.copy(),
        'kps': np.asarray(face.kps, dtype=np.float32).copy(),
        'center': (smoothed_bbox[:2] + smoothed_bbox[2:]) / 2.0,
        'landmark_2d_106': None if filtered_landmarks is None else np.asarray(filtered_landmarks, dtype=np.float32).copy(),
        'landmark_shape_ema': None if landmark_shape_ema is None else np.asarray(landmark_shape_ema, dtype=np.float32).copy(),
        'kps_filter': kps_filter,
        'landmark_filter': landmark_filter,
        'lab_stats': None if scene_cut or previous is None else previous.get('lab_stats'),
        'skin_stats': None if scene_cut or previous is None else previous.get('skin_stats'),
        'timestamp': float(timestamp),
        'scene_cut': bool(scene_cut),
        'upright_angle': float(previous.get('upright_angle', 0.0)) if previous is not None else 0.0,
        'missed_frames': 0,
    }


def _held_face_from_track(track, age):
    """Build a face-like target from the last smoothed track for 1-6 missed frames."""
    try:
        age = int(age)
    except (TypeError, ValueError):
        return None
    if track is None or age < 1 or age > TRACK_HOLD_MAX_FRAMES:
        return None
    kps = np.asarray(track.get('kps'), dtype=np.float32)
    bbox = np.asarray(track.get('bbox'), dtype=np.float32)
    landmarks = track.get('landmark_2d_106')
    if landmarks is not None:
        landmarks = np.asarray(landmarks, dtype=np.float32)
        if landmarks.shape != (106, 2) or not np.isfinite(landmarks).all():
            landmarks = None
    if (kps.shape != (5, 2) or bbox.shape != (4,)
            or not np.isfinite(kps).all() or not np.isfinite(bbox).all()):
        return None
    # Keep the last smoothed pose so the swap does not drift behind the
    # occluder; hold strength decays gently across the missed frames.
    return SimpleNamespace(
        bbox=bbox.copy(),
        kps=kps.copy(),
        landmark_2d_106=None if landmarks is None else landmarks.copy(),
        hold_age=age,
        hold_decay=float(TRACK_HOLD_DECAY ** age),
    )

def _match_face_skin_tone(target_frame, swapped_frame, face, strength=0.7):
    """Match swapped face luminance/chroma to the target and feather the correction."""
    height, width = target_frame.shape[:2]
    x1, y1, x2, y2 = np.asarray(face.bbox, dtype=np.int32)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x2-x1 < 4 or y2-y1 < 4:
        return swapped_frame
    target_roi = target_frame[y1:y2, x1:x2]
    swap_roi = swapped_frame[y1:y2, x1:x2]
    rh, rw = target_roi.shape[:2]
    yy, xx = np.ogrid[:rh, :rw]
    ellipse = (((xx-rw*0.5)/(rw*0.40))**2 + ((yy-rh*0.52)/(rh*0.44))**2) <= 1.0
    target_ycc = cv2.cvtColor(target_roi, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    swap_ycc = cv2.cvtColor(swap_roi, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    def skin_mask(ycc):
        return ellipse & (ycc[:, :, 0] > 25) & (ycc[:, :, 1] >= 125) & (ycc[:, :, 1] <= 190) & (ycc[:, :, 2] >= 65) & (ycc[:, :, 2] <= 145)
    target_mask, swap_mask = skin_mask(target_ycc), skin_mask(swap_ycc)
    if int(target_mask.sum()) < 12 or int(swap_mask.sum()) < 12:
        target_mask, swap_mask = ellipse, ellipse
    if int(target_mask.sum()) < 12 or int(swap_mask.sum()) < 12:
        return swapped_frame
    target_values, swap_values = target_ycc[target_mask], swap_ycc[swap_mask]
    target_mean, target_std = target_values.mean(axis=0), target_values.std(axis=0)
    swap_mean, swap_std = swap_values.mean(axis=0), np.maximum(swap_values.std(axis=0), 1.0)
    corrected = (swap_ycc - swap_mean) * (target_std / swap_std) + target_mean
    corrected = np.clip(swap_ycc * (1.0-strength) + corrected * strength, 0, 255).astype(np.uint8)
    corrected_bgr = cv2.cvtColor(corrected, cv2.COLOR_YCrCb2BGR)
    result = swapped_frame.copy()
    mask = np.clip(cv2.GaussianBlur(ellipse.astype(np.uint8)*255, (0, 0),
                                    max(1.0, min(rw, rh)*0.035)).astype(np.float32) / 255.0,
                   0.0, 1.0)[:, :, None]
    blended = (corrected_bgr.astype(np.float32)*mask
               + swap_roi.astype(np.float32)*(1.0 - mask))
    result[y1:y2, x1:x2] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return result

# FFHQ five-point alignment template, in normalized crop coordinates.
FFHQ_512 = np.array([[.37691676, .46864664], [.62285697, .46912813],
                     [.50123859, .61331904], [.39308822, .72541100],
                     [.61150205, .72490465]], dtype=np.float32) * 512

FRAME_UPRIGHT_ROLL_DEG = 18.0

def _eye_roll_degrees(points):
    """Return the eye-line roll in degrees (positive = right eye lower)."""
    left, right = np.asarray(points[0], dtype=np.float32), np.asarray(points[1], dtype=np.float32)
    return math.degrees(math.atan2(float(right[1] - left[1]), float(right[0] - left[0])))

def _dominant_face_roll(faces):
    """Eye-line roll of the largest detected face (degrees), or None."""
    best_roll, best_area = None, -1.0
    for face in faces or ():
        kps = np.asarray(getattr(face, 'kps', []), dtype=np.float32)
        if kps.shape != (5, 2) or not np.isfinite(kps).all():
            continue
        bbox = np.asarray(getattr(face, 'bbox', []), dtype=np.float32)
        area = 0.0
        if bbox.shape == (4,):
            area = float(max(0.0, bbox[2]-bbox[0]) * max(0.0, bbox[3]-bbox[1]))
        if best_roll is None or area > best_area:
            best_roll, best_area = _eye_roll_degrees(kps), area
    return best_roll

def _upright_rotation_for_roll(roll):
    """Exact corrective rotation (degrees) for a rolled frame.

    _eye_roll_degrees reports positive roll when the right eye is lower in
    image coordinates (y grows downward). OpenCV rotates counter-clockwise for
    positive angles, so applying the exact roll levels the eye line at 0.0 deg.
    """
    if roll is None:
        return 0.0
    roll = float(roll)
    if not math.isfinite(roll) or abs(roll) <= FRAME_UPRIGHT_ROLL_DEG:
        return 0.0
    return roll

def _is_quarter_turn(angle):
    return abs(angle - round(angle / 90.0) * 90.0) < 1e-9

def _rotation_canvas_size(width, height, angle):
    """Expanded bounding box that preserves all four corners after rotation."""
    radians = math.radians(float(angle))
    cos_a, sin_a = abs(math.cos(radians)), abs(math.sin(radians))
    # Subtract a tiny float tolerance so quarter turns stay exact pixel sizes.
    return (max(1, int(math.ceil(width * cos_a + height * sin_a - 1e-7))),
            max(1, int(math.ceil(width * sin_a + height * cos_a - 1e-7))))

def _expanded_rotation_matrix(width, height, angle, output_size):
    output_w, output_h = output_size
    matrix = cv2.getRotationMatrix2D(((width - 1) * 0.5, (height - 1) * 0.5),
                                     float(angle), 1.0)
    matrix[0, 2] += (output_w - width) * 0.5
    matrix[1, 2] += (output_h - height) * 0.5
    return matrix

def _rotate_frame_upright(frame, angle):
    """Rotate the whole frame by an exact angle on an expanded canvas."""
    if not math.isfinite(float(angle)):
        return frame
    normalized = float(angle) % 360.0
    if normalized < 1e-9 or 360.0 - normalized < 1e-9:
        return frame
    if _is_quarter_turn(normalized):
        turns = int(round(normalized / 90.0)) % 4
        if turns == 1:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if turns == 2:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if turns == 3:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    height, width = frame.shape[:2]
    output_size = _rotation_canvas_size(width, height, normalized)
    matrix = _expanded_rotation_matrix(width, height, normalized, output_size)
    return cv2.warpAffine(frame, matrix, output_size, flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)

def _restore_upright_frame(frame, angle, size=None):
    """Rotate back by -angle and crop to the original (width, height)."""
    if not math.isfinite(float(angle)):
        return frame
    normalized = float(angle) % 360.0
    if normalized < 1e-9 or 360.0 - normalized < 1e-9:
        return frame
    if _is_quarter_turn(normalized):
        turns = int(round(normalized / 90.0)) % 4
        if turns == 1:
            restored = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif turns == 2:
            restored = cv2.rotate(frame, cv2.ROTATE_180)
        else:
            restored = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if size is not None:
            target_w, target_h = int(size[0]), int(size[1])
            if restored.shape[:2] != (target_h, target_w):
                x = max(0, (restored.shape[1] - target_w) // 2)
                y = max(0, (restored.shape[0] - target_h) // 2)
                restored = restored[y:y + target_h, x:x + target_w]
        return restored
    if size is None:
        height, width = frame.shape[:2]
        matrix = cv2.getRotationMatrix2D(((width - 1) * 0.5, (height - 1) * 0.5),
                                         -normalized, 1.0)
        return cv2.warpAffine(frame, matrix, (width, height), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    width, height = int(size[0]), int(size[1])
    current_h, current_w = frame.shape[:2]
    forward = _expanded_rotation_matrix(width, height, normalized, (current_w, current_h))
    inverse = cv2.invertAffineTransform(forward)
    return cv2.warpAffine(frame, inverse, (width, height), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)

def _hf_luma(image):
    """Return the high-frequency luminance residual used for camera matching."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), RESTORE_DETAIL_SIGMA)


def _camera_texture_stats(image, sample_mask=None):
    """Estimate high-frequency detail (RMS) and robust sensor noise (MAD sigma)."""
    residual = _hf_luma(image)
    if sample_mask is not None and int(np.count_nonzero(sample_mask)) >= 32:
        values = residual[sample_mask]
    else:
        values = residual.reshape(-1)
    detail = float(np.sqrt(np.mean(values * values)))
    median = float(np.median(values))
    noise = float(1.4826 * np.median(np.abs(values - median)))
    return detail, noise


def _laplacian_sharpness(image, sample_mask=None):
    """RMS Laplacian edge sharpness used to match target face-region detail."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    if sample_mask is not None and int(np.count_nonzero(sample_mask)) >= 32:
        values = laplacian[sample_mask]
    else:
        values = laplacian.reshape(-1)
    return float(np.sqrt(np.mean(values * values)))


def _blend_target_microtexture(matched, target, amount=RESTORE_TEXTURE_BLEND_AMOUNT):
    """Blend subtle target high-frequency luminance grain into a restored crop.

    The target frame's pores, fabric grain and camera noise are added as a
    luminance-only (zero-mean) residual so the GFPGAN face keeps natural
    micro-texture instead of looking like a smooth AI overlay.
    """
    if amount <= 0.0:
        return matched
    texture = _hf_luma(target)
    return matched + float(amount) * texture[..., None]


def _match_camera_texture(restored, target, sample_mask=None):
    """Match restored Laplacian sharpness, micro-texture and sensor grain.

    GFPGAN output is crisp but synthetic; real phone cameras add subtle sensor
    noise and softer high-frequency detail. A gentle unsharp pass runs first,
    then the high-frequency band is scaled until the face-region Laplacian
    sharpness reaches the target patch, subtle target luminance micro-texture
    is blended in (15-20%), and finally luminance/chroma grain is added when
    the target is still noisier than the matched crop.
    """
    _, target_noise = _camera_texture_stats(target, sample_mask)
    target_sharpness = _laplacian_sharpness(target, sample_mask)
    softened = cv2.GaussianBlur(restored, (0, 0), RESTORE_UNSHARP_RADIUS)
    sharpened = cv2.addWeighted(restored.astype(np.float32), 1.0 + RESTORE_UNSHARP_AMOUNT,
                                softened.astype(np.float32), -RESTORE_UNSHARP_AMOUNT, 0)
    sharpened = np.clip(sharpened, 0, 255)
    low_frequency = cv2.GaussianBlur(sharpened, (0, 0), RESTORE_DETAIL_SIGMA)
    high_frequency = sharpened - low_frequency
    if target_sharpness > 1e-3:
        for _ in range(2):
            restored_sharpness = _laplacian_sharpness(
                np.clip(low_frequency + high_frequency, 0, 255), sample_mask)
            if restored_sharpness <= 1e-3:
                break
            gain = float(np.clip(target_sharpness / restored_sharpness,
                                 RESTORE_TEXTURE_SCALE_MIN, RESTORE_TEXTURE_SCALE_MAX))
            high_frequency = high_frequency * gain
    matched = np.clip(low_frequency + high_frequency, 0, 255)
    matched = _blend_target_microtexture(matched, target)
    _, matched_noise = _camera_texture_stats(
        np.clip(matched, 0, 255).astype(np.uint8), sample_mask)
    noise_sigma = float(np.clip(target_noise - matched_noise, 0.0, RESTORE_NOISE_SIGMA_MAX))
    if noise_sigma > RESTORE_NOISE_MIN_SIGMA:
        seed = int(np.sum(target[::16, ::16].astype(np.uint64))) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        luma_noise = rng.normal(0.0, noise_sigma, matched.shape[:2]).astype(np.float32)
        chroma_noise = rng.normal(0.0, noise_sigma * 0.35, matched.shape).astype(np.float32)
        matched = matched + luma_noise[..., None] + chroma_noise
    return np.clip(matched, 0, 255).astype(np.uint8)


def _restore_face(frame, face, session):
    """Restore a five-point aligned swapped crop, then feather it into the frame.

    Rolled frames are rotated upright as whole frames before detection and
    inference, then restored at the end of the frame, so GFPGAN always receives
    an upright aligned crop here without a second per-face rotation.
    """
    points = np.asarray(face.kps, dtype=np.float32)
    if points.shape != (5, 2):
        return frame
    size = (frame.shape[1], frame.shape[0])
    matrix, _ = cv2.estimateAffinePartial2D(points, FFHQ_512, method=cv2.LMEDS)
    if matrix is None:
        return frame
    # INTER_LANCZOS4 keeps the aligned swap crisp so the 72% swap contribution
    # carries real pore/lip/lash detail instead of a soft bilinear upscale.
    crop = cv2.warpAffine(frame, matrix, (512, 512), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REFLECT_101)
    tensor = ((crop[:, :, ::-1].astype(np.float32) / 127.5) - 1).transpose(2, 0, 1)[None].copy()
    inputs = {}
    for spec in session.get_inputs():
        if spec.name == 'input':
            inputs[spec.name] = tensor
        elif spec.name == 'weight':
            dtype = np.float64 if spec.type == 'tensor(double)' else np.float32
            inputs[spec.name] = np.array([GFPGAN_FACE_WEIGHT], dtype=dtype)
        else:
            raise RuntimeError(f'Unsupported GFPGAN input: {spec.name}')
    output = np.asarray(session.run(None, inputs)[0])[0]
    if output.shape != (3, 512, 512) or not np.isfinite(output).all():
        raise RuntimeError('Invalid GFPGAN output tensor.')
    restored = np.clip((output.transpose(1, 2, 0)[:, :, ::-1] + 1) * 127.5, 0, 255).astype(np.uint8)
    target_crop = crop
    yy, xx = np.ogrid[:512, :512]
    texture_mask = ((((xx - 256) / 165) ** 2 + ((yy - 307) / 199) ** 2) <= 1)
    # Photorealism blend: 28% GFPGAN + 72% INTER_LANCZOS4-upscaled swap.
    restored = np.clip(
        GFPGAN_RESTORED_BLEND * restored.astype(np.float32)
        + GFPGAN_PRE_DETAIL_BLEND * target_crop.astype(np.float32),
        0.0, 255.0).astype(np.uint8)
    # Match the target face-region Laplacian sharpness and high-frequency
    # luminance grain before inverse-warp compositing into the frame.
    restored = _match_camera_texture(restored, target_crop, sample_mask=texture_mask)
    mask = cv2.GaussianBlur(texture_mask.astype(np.float32), (0, 0), 12)
    inverse = cv2.invertAffineTransform(matrix)
    patch = cv2.warpAffine(restored, inverse, size, flags=cv2.INTER_LANCZOS4,
                           borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(mask, inverse, size, flags=cv2.INTER_LANCZOS4) * 0.75
    alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
    blended = (frame.astype(np.float32) * (1.0 - alpha)
               + patch.astype(np.float32) * alpha)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)

FACE_UPPER_CONTOUR_SCALE = 1.0
FACE_LOWER_CONTOUR_SCALE = 0.93
FACE_UPPER_CONTOUR_RIDGE_RATIO = 0.25
FEATURE_LOCK_DILATE_PX = 2


def _face_contour_mask(face, shape):
    """Build a frame-sized inner-face mask from detected landmarks."""
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    landmarks = getattr(face, 'landmark_2d_106', None)
    points = np.asarray(landmarks, dtype=np.float32) if landmarks is not None else np.empty((0, 2))
    if points.shape == (106, 2) and np.isfinite(points).all():
        hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
        # Keep the upper brow/forehead ridge at full landmark scale (1.00) so
        # original eyebrows and bindis are completely covered, and contract
        # only the lower jaw/chin boundary slightly instead.
        center = hull.mean(axis=0)
        span = max(float(np.ptp(hull[:, 1])), 1.0)
        upper = np.clip((center[1] - hull[:, 1]) / (FACE_UPPER_CONTOUR_RIDGE_RATIO * span),
                        0.0, 1.0)
        scales = FACE_LOWER_CONTOUR_SCALE + (
            FACE_UPPER_CONTOUR_SCALE - FACE_LOWER_CONTOUR_SCALE) * upper
        hull = center + (hull - center) * scales[:, None]
    else:
        kps = np.asarray(getattr(face, 'kps', []), dtype=np.float32)
        if kps.shape != (5, 2) or not np.isfinite(kps).all():
            return mask
        matrix, _ = cv2.estimateAffinePartial2D(FFHQ_512 / 512, kps, method=cv2.LMEDS)
        if matrix is None:
            return mask
        # Five-point aligned inner-face boundary, used only without dense landmarks.
        angles = np.linspace(0, 2*np.pi, 48, endpoint=False)
        template = np.stack([0.5 + 0.29*np.cos(angles), 0.57 + 0.36*np.sin(angles)], axis=1)
        hull = cv2.transform(template.astype(np.float32)[None], matrix)[0]
    if len(hull) < 3 or not np.isfinite(hull).all():
        return mask
    hull = np.rint(hull).astype(np.int32)
    hull[:, 0] = np.clip(hull[:, 0], 0, width-1)
    hull[:, 1] = np.clip(hull[:, 1], 0, height-1)
    cv2.fillConvexPoly(mask, hull, 255, lineType=cv2.LINE_AA)
    return mask

FEATURE_LOCK_LANDMARK_RANGES = (
    (33, 43), (87, 97),      # inner eye polygons
    (43, 52), (97, 106),     # eyebrow polygons
    (52, 64), (64, 72),      # outer and inner lip polygons
    (72, 87),                # nose-bridge / nose polygon
)
OCCLUSION_MIN_FACE_AREA_RATIO = 0.045
OCCLUSION_LUMA_THRESHOLD_MIN = 26.0
OCCLUSION_LUMA_THRESHOLD_RATIO = 2.5
OCCLUSION_CHROMA_THRESHOLD_MIN = 14.0
OCCLUSION_CHROMA_THRESHOLD_RATIO = 2.5
CHEEK_REF_CURRENT_WEIGHT = 0.8
OCCLUSION_FEATHER_MIN_SIGMA = 7.0
OCCLUSION_FEATHER_WIDTH_RATIO = 0.05
YAW_PROFILE_FADE_START = 0.55
YAW_EXTREME_RATIO = 0.65
YAW_PROFILE_FADE_END = 0.80
YAW_PROFILE_FEATHER_BOOST = 1.5
YAW_POSE_MAX_DEGREES = 90.0


def _estimate_face_yaw_ratio(face):
    """Estimate horizontal head yaw in 0..1 from eye-to-nose asymmetry.

    Five-point kps are preferred: a frontal face centers the nose between the
    eyes (ratio 0) while an extreme side profile moves the nose toward one eye
    (ratio approaching 1). Falls back to face.pose yaw in degrees.
    """
    kps = np.asarray(getattr(face, 'kps', []), dtype=np.float32)
    if kps.shape == (5, 2) and np.isfinite(kps).all():
        left_eye, right_eye, nose = kps[0], kps[1], kps[2]
        eye_span = float(np.linalg.norm(right_eye - left_eye))
        if eye_span > 1e-3:
            eye_mid_x = 0.5 * (float(left_eye[0]) + float(right_eye[0]))
            offset = abs(float(nose[0]) - eye_mid_x)
            return float(np.clip((2.0 * offset) / eye_span, 0.0, 1.0))
    pose = np.asarray(getattr(face, 'pose', []), dtype=np.float32)
    if pose.shape == (3,) and np.isfinite(pose).all():
        return float(np.clip(abs(float(pose[1])) / YAW_POSE_MAX_DEGREES, 0.0, 1.0))
    return 0.0


def _yaw_blend_multiplier(yaw_ratio):
    """Smooth 1 -> 0 swap alpha attenuation across yaw ratio 0.55..0.80."""
    ratio = float(np.clip(yaw_ratio, 0.0, 1.0))
    if ratio <= YAW_PROFILE_FADE_START:
        return 1.0
    if ratio >= YAW_PROFILE_FADE_END:
        return 0.0
    t = ((ratio - YAW_PROFILE_FADE_START) /
         (YAW_PROFILE_FADE_END - YAW_PROFILE_FADE_START))
    smoothstep = t * t * (3.0 - 2.0 * t)
    return float(1.0 - smoothstep)


HEAD_POSE_TAPER_START_DEG = 55.0
HEAD_POSE_TAPER_END_DEG = 80.0


def _estimate_head_pose_degrees(face):
    """Return unsigned (yaw_degrees, pitch_degrees) for the target face.

    InsightFace ``face.pose`` is ordered (pitch, yaw, roll) in degrees when
    available. Without pose metadata, yaw comes from the five-point asymmetry
    ratio mapped onto 0..90 degrees and pitch from the vertical nose placement
    between the eye line and mouth.
    """
    pose = getattr(face, 'pose', None)
    if pose is not None:
        pose_arr = np.asarray(pose, dtype=np.float32)
        if pose_arr.shape == (3,) and np.isfinite(pose_arr).all():
            return float(abs(float(pose_arr[1]))), float(abs(float(pose_arr[0])))
    yaw_ratio = _estimate_face_yaw_ratio(face)
    yaw_degrees = float(np.clip(yaw_ratio * YAW_POSE_MAX_DEGREES, 0.0, YAW_POSE_MAX_DEGREES))
    pitch_degrees = 0.0
    kps = np.asarray(getattr(face, 'kps', []), dtype=np.float32)
    if kps.shape == (5, 2) and np.isfinite(kps).all():
        eye_mid = 0.5 * (kps[0] + kps[1])
        mouth_mid = 0.5 * (kps[3] + kps[4])
        eye_to_mouth = mouth_mid - eye_mid
        span = float(np.linalg.norm(eye_to_mouth))
        if span > 1e-3:
            nose_vertical = float(kps[2][1] - eye_mid[1])
            # Frontal faces place the nose slightly above the eye-mouth midpoint.
            deviation = abs(nose_vertical / max(float(eye_to_mouth[1]), 1.0) - 0.46)
            pitch_degrees = float(np.clip(deviation / 0.30 * 75.0, 0.0, 90.0))
    return yaw_degrees, pitch_degrees


def _head_pose_blend_multiplier(yaw_degrees, pitch_degrees):
    """Smooth 1 -> 0 opacity taper when |yaw| or |pitch| exceeds 55 deg."""
    yaw = abs(float(yaw_degrees))
    pitch = abs(float(pitch_degrees))
    if not math.isfinite(yaw) or not math.isfinite(pitch):
        return 1.0
    angle = max(yaw, pitch)
    if angle <= HEAD_POSE_TAPER_START_DEG:
        return 1.0
    if angle >= HEAD_POSE_TAPER_END_DEG:
        return 0.0
    t = ((angle - HEAD_POSE_TAPER_START_DEG) /
         (HEAD_POSE_TAPER_END_DEG - HEAD_POSE_TAPER_START_DEG))
    smoothstep = t * t * (3.0 - 2.0 * t)
    return float(1.0 - smoothstep)


def _feature_lock_mask(face, shape):
    """Boolean mask of inner eye, eyebrow, nose-bridge and outer-lip polygons.

    These landmarks are locked at swapped alpha 1.0 so eyes, lips and small
    bindis never get occluder holes.
    """
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    landmarks = getattr(face, 'landmark_2d_106', None)
    points = np.asarray(landmarks, dtype=np.float32) if landmarks is not None else np.empty((0, 2), dtype=np.float32)
    if points.shape == (106, 2) and np.isfinite(points).all():
        for start, end in FEATURE_LOCK_LANDMARK_RANGES:
            polygon = points[start:end]
            if len(polygon) < 3:
                continue
            hull = cv2.convexHull(polygon.astype(np.float32)).reshape(-1, 2)
            if len(hull) < 3:
                continue
            pts = np.rint(hull).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
            cv2.fillConvexPoly(mask, pts, 255, lineType=cv2.LINE_AA)
        left_brow, right_brow = points[43:52], points[97:106]
        if len(left_brow) >= 3 and len(right_brow) >= 3:
            # Small bindi/forehead-glint lock between the inner brow ends.
            # Do NOT convex-hull both brows into one band: that locked the
            # whole forehead/hair-fringe area and cut angular holes in bangs.
            left_inner = float(left_brow[:, 0].max())
            right_inner = float(right_brow[:, 0].min())
            if right_inner < left_inner:
                left_inner, right_inner = right_inner, left_inner
            gap = max(right_inner - left_inner, 4.0)
            y_top = float(min(left_brow[:, 1].min(), right_brow[:, 1].min()))
            y_bottom = float(max(left_brow[:, 1].max(), right_brow[:, 1].max()))
            brow_height = max(y_bottom - y_top, 3.0)
            center = (int(round((left_inner + right_inner) * 0.5)), int(round(y_top)))
            axes = (max(3, int(round(gap * 0.62))),
                    max(4, int(round(brow_height * 1.8 + 3.0))))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
        if FEATURE_LOCK_DILATE_PX > 0:
            size = FEATURE_LOCK_DILATE_PX * 2 + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        # Locks may only force swapped alpha inside the face contour.  Letting
        # the brow band or bindi ellipse protrude past the contour pasted face
        # pixels over hair/forehead outside the swappable face region.
        face_contour = _face_contour_mask(face, shape) > 0
        return np.asarray(mask > 0, dtype=bool) & face_contour
    kps = np.asarray(getattr(face, 'kps', []), dtype=np.float32)
    if kps.shape != (5, 2) or not np.isfinite(kps).all():
        return mask > 0
    eye_span = max(float(np.linalg.norm(kps[1] - kps[0])), 4.0)
    eye_rx, eye_ry = max(2, int(round(eye_span * 0.18))), max(2, int(round(eye_span * 0.10)))
    for eye in (kps[0], kps[1]):
        center = (int(round(float(eye[0]))), int(round(float(eye[1]))))
        cv2.ellipse(mask, center, (eye_rx, eye_ry), 0, 0, 360, 255, -1, cv2.LINE_AA)
        brow = (center[0], center[1] - int(round(eye_ry * 1.6)))
        cv2.ellipse(mask, brow, (max(2, int(round(eye_rx * 1.15))), max(1, int(round(eye_ry * 0.7)))),
                    0, 0, 360, 255, -1, cv2.LINE_AA)
    eye_mid = (kps[0] + kps[1]) * 0.5
    cv2.line(mask, (int(round(float(eye_mid[0]))), int(round(float(eye_mid[1])))),
             (int(round(float(kps[2][0]))), int(round(float(kps[2][1])))),
             255, thickness=max(3, int(round(eye_span * 0.14))), lineType=cv2.LINE_AA)
    cv2.ellipse(mask,
                (int(round(float(eye_mid[0]))), int(round(float(eye_mid[1] - eye_ry * 2.0)))),
                (max(2, int(round(eye_span * 0.22))), max(2, int(round(eye_ry * 1.6)))),
                0, 0, 360, 255, -1, cv2.LINE_AA)
    mouth_center = (kps[3] + kps[4]) * 0.5
    mouth_half = max(3.0, float(np.linalg.norm(kps[4] - kps[3])) * 0.5)
    cv2.ellipse(mask, (int(round(float(mouth_center[0]))), int(round(float(mouth_center[1])))),
                (max(2, int(round(mouth_half * 1.15))), max(2, int(round(mouth_half * 0.55)))),
                0, 0, 360, 255, -1, cv2.LINE_AA)
    face_contour = _face_contour_mask(face, shape) > 0
    return np.asarray(mask > 0, dtype=bool) & face_contour


def _robust_lab_reference(values):
    """Median/MAD LAB center and spread, robust to a partial hand occluder."""
    values = np.asarray(values, dtype=np.float32)
    mean = np.median(values, axis=0).astype(np.float32)
    spread = np.median(np.abs(values - mean), axis=0).astype(np.float32) * 1.4826
    return mean, np.maximum(spread, 4.0)


def _tracked_cheek_reference(target, sample_mask, previous_stats=None):
    """Temporally smoothed cheek/skin LAB reference for occluder detection."""
    if sample_mask is not None and int(np.count_nonzero(sample_mask)) >= 12:
        lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
        mean, std = _robust_lab_reference(lab[sample_mask])
        if (isinstance(previous_stats, dict) and 'cheek_mean' in previous_stats
                and 'cheek_std' in previous_stats):
            prev_mean = np.asarray(previous_stats['cheek_mean'], dtype=np.float32)
            prev_std = np.asarray(previous_stats['cheek_std'], dtype=np.float32)
            if prev_mean.shape == mean.shape and prev_std.shape == std.shape:
                mean = CHEEK_REF_CURRENT_WEIGHT * mean + (1.0 - CHEEK_REF_CURRENT_WEIGHT) * prev_mean
                std = CHEEK_REF_CURRENT_WEIGHT * std + (1.0 - CHEEK_REF_CURRENT_WEIGHT) * prev_std
        return mean, std
    if isinstance(previous_stats, dict) and 'cheek_mean' in previous_stats and 'cheek_std' in previous_stats:
        return (np.asarray(previous_stats['cheek_mean'], dtype=np.float32),
                np.asarray(previous_stats['cheek_std'], dtype=np.float32))
    return None


def _foreground_occluder_mask(frame, face, feature_mask=None, reference=None):
    """Feathered foreground alpha (0..1) for large hands/arms/hair over the face."""
    height, width = frame.shape[:2]
    face_mask = _face_contour_mask(face, frame.shape) > 0
    if not face_mask.any():
        return np.zeros((height, width), dtype=np.float32)
    if feature_mask is None:
        locked = _feature_lock_mask(face, frame.shape)
    else:
        locked = np.asarray(feature_mask)
        if locked.shape != (height, width):
            locked = np.zeros((height, width), dtype=bool)
        else:
            locked = locked.astype(bool)
    region = face_mask & ~locked
    if not region.any():
        return np.zeros((height, width), dtype=np.float32)
    # Detect the occluder across the whole face contour (including feature
    # polygons) so large hands/brows/bindis cannot split a hand component into
    # pieces below the area threshold. Feature locks are still forced to swapped
    # alpha 1.0 by the caller, so an occluder never punches holes in them.
    face_region = face_mask
    bbox = np.asarray(getattr(face, 'bbox', []), dtype=np.float32)
    contour_x, contour_y, contour_w, contour_h = cv2.boundingRect(face_mask.astype(np.uint8))
    if bbox.shape == (4,) and np.isfinite(bbox).all() and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
        face_width = max(float(bbox[2] - bbox[0]), 1.0)
        face_box_area = max(face_width * float(bbox[3] - bbox[1]), 1.0)
    else:
        face_width = max(float(contour_w), 1.0)
        face_box_area = max(float(contour_w * contour_h), 1.0)
    sigma = max(OCCLUSION_FEATHER_MIN_SIGMA, face_width * OCCLUSION_FEATHER_WIDTH_RATIO)
    pad = int(math.ceil(2.5 * sigma)) + 2
    left = max(0, contour_x - pad)
    top = max(0, contour_y - pad)
    right = min(width, contour_x + contour_w + pad)
    bottom = min(height, contour_y + contour_h + pad)
    region_roi = region[top:bottom, left:right]
    face_roi = face_region[top:bottom, left:right]
    if int(np.count_nonzero(region_roi)) < 12:
        return np.zeros((height, width), dtype=np.float32)
    lab = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2LAB).astype(np.float32)
    if reference is None:
        ref_mean, ref_std = _robust_lab_reference(lab[region_roi])
    else:
        ref_mean = np.asarray(reference[0], dtype=np.float32)
        ref_std = np.asarray(reference[1], dtype=np.float32)
        if ref_mean.shape != (3,) or ref_std.shape != (3,) or not np.isfinite(ref_mean).all():
            ref_mean, ref_std = _robust_lab_reference(lab[region_roi])
    result = np.zeros((height, width), dtype=np.float32)
    # Soft foreground hair matte: dark original hair/bangs inside the face
    # contour stay in front of the swap and blend into the surrounding hair,
    # instead of letting the contour slice a straight seam across the fringe.
    ref_luma = float(ref_mean[0])
    hair_hi = max(30.0, 0.62 * ref_luma)
    hair_lo = max(10.0, 0.36 * ref_luma)
    darkness = np.clip((hair_hi - lab[:, :, 0]) / max(hair_hi - hair_lo, 1.0), 0.0, 1.0)
    darkness = (darkness * darkness * (3.0 - 2.0 * darkness)).astype(np.float32)
    neutral_chroma = np.sqrt((lab[:, :, 1] - 128.0) ** 2 + (lab[:, :, 2] - 128.0) ** 2)
    ref_chroma = max(float(np.hypot(ref_mean[1] - 128.0, ref_mean[2] - 128.0)), 12.0)
    chroma_limit = min(28.0, ref_chroma * 0.68)
    chroma_gate = np.clip((chroma_limit - neutral_chroma)
                          / max(chroma_limit * 0.35, 5.0), 0.0, 1.0)
    chroma_gate = (chroma_gate * chroma_gate * (3.0 - 2.0 * chroma_gate)).astype(np.float32)
    darkness *= chroma_gate
    lock_radius = max(2, int(round(face_width * 0.025)))
    locked_roi = locked[top:bottom, left:right].astype(np.uint8)
    if lock_radius > 0:
        locked_roi = cv2.dilate(
            locked_roi,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (lock_radius * 2 + 1, lock_radius * 2 + 1)))
    hair_gate = face_roi & (locked_roi == 0)
    hair = darkness * hair_gate.astype(np.float32)
    hair = cv2.GaussianBlur(hair, (0, 0), max(1.0, min(2.5, face_width * 0.008)))
    result[top:bottom, left:right] = np.clip(hair, 0.0, 1.0)
    luma_delta = np.abs(lab[:, :, 0] - ref_mean[0])
    chroma_delta = np.sqrt((lab[:, :, 1] - ref_mean[1]) ** 2 + (lab[:, :, 2] - ref_mean[2]) ** 2)
    luma_threshold = min(60.0, max(OCCLUSION_LUMA_THRESHOLD_MIN,
                                   OCCLUSION_LUMA_THRESHOLD_RATIO * float(ref_std[0])))
    chroma_threshold = min(32.0, max(OCCLUSION_CHROMA_THRESHOLD_MIN,
                                     OCCLUSION_CHROMA_THRESHOLD_RATIO * float(np.hypot(ref_std[1], ref_std[2]))))
    # A real foreground object (hand/arm/phone) must have non-skin colour and
    # must not be dark hair/brow shadow.  Warm, skin-like original facial
    # details (brow tails, eyeliner, lips, shaded cheek edges) diverge from the
    # cheek reference numerically but are NOT occluders; treating them as such
    # pasted parts of the old face over the swap and created double eyebrows.
    roi_bgr = frame[top:bottom, left:right]
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    roi_ycc = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    h_ch, s_ch, v_ch = roi_hsv[:, :, 0], roi_hsv[:, :, 1], roi_hsv[:, :, 2]
    y_ch, cr_ch, cb_ch = roi_ycc[:, :, 0], roi_ycc[:, :, 1], roi_ycc[:, :, 2]
    skin_like = ((v_ch >= 45) & (s_ch >= 18) & (s_ch <= 190)
                 & ((h_ch <= 25) | (h_ch >= 160))
                 & (y_ch >= 35) & (cr_ch >= 133) & (cr_ch <= 173)
                 & (cb_ch >= 77) & (cb_ch <= 127))
    dark_hair = ((v_ch < 80)
                 & ((lab[:, :, 0] * (100.0 / 255.0)) < 38.0))
    occluder_colour = (~skin_like) & (~dark_hair) & (v_ch >= 50)
    diverged = (face_roi & occluder_colour
                & ((luma_delta > luma_threshold) | (chroma_delta > chroma_threshold)))
    if int(np.count_nonzero(diverged)) < 12:
        return result
    candidate = (diverged.astype(np.uint8) * 255)
    close_size = max(5, int(round(face_width * 0.06)) | 1)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE,
                                 np.ones((close_size, close_size), np.uint8))
    candidate = (candidate > 0) & face_roi
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    min_area = OCCLUSION_MIN_FACE_AREA_RATIO * face_box_area
    kept = np.zeros(candidate.shape, dtype=np.uint8)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area:
            kept[labels == label] = 255
    if not kept.any():
        return result
    binary = kept.astype(np.float32) / 255.0
    blurred = cv2.GaussianBlur(binary, (0, 0), sigmaX=sigma, sigmaY=sigma)
    # Edge-aware feathering: the wide Gaussian softens the occluder boundary,
    # while the tracked-cheek colour evidence keeps surrounding target skin at
    # alpha 0 so the swapped face stays locked underneath with no unswapped halo.
    luma_ratio = luma_delta / max(float(luma_threshold), 1e-3)
    chroma_ratio = chroma_delta / max(float(chroma_threshold), 1e-3)
    divergence_ratio = np.maximum(luma_ratio, chroma_ratio)
    evidence = np.clip((divergence_ratio - 0.85) / 0.50, 0.0, 1.0).astype(np.float32)
    occluder_evidence = binary * evidence
    gate_sigma = max(1.5, min(3.0, sigma * 0.38))
    edge_gate = cv2.GaussianBlur(occluder_evidence, (0, 0), sigmaX=gate_sigma, sigmaY=gate_sigma)
    feathered = np.clip(blurred * 2.0 * edge_gate, 0.0, 1.0).astype(np.float32)
    # Keep the morphologically closed hand interior fully opaque even for thin
    # fingers whose width is comparable to the feather sigma.
    interior = cv2.distanceTransform((kept > 0).astype(np.uint8), cv2.DIST_L2, 5) >= 2.5
    feathered = np.where(interior, 1.0, feathered).astype(np.float32)
    result[top:bottom, left:right] = np.maximum(result[top:bottom, left:right], feathered)
    return result


LAB_MATCH_STRENGTH = 0.78
BLEND_EDGE_BAND_RATIO = 0.12
LAB_STATS_CURRENT_WEIGHT = 0.8
FACE_UPPER_FEATHER_SIGMA = 2.5
FACE_LOWER_FEATHER_SIGMA = 6.0
FACE_LOWER_FEATHER_SECONDARY_RATIO = 0.5
FACE_LOWER_FEATHER_ROW_START = 0.58
FACE_LOWER_FEATHER_ROW_END = 0.80

def _match_face_lab(target, patch, sample_mask, strength=LAB_MATCH_STRENGTH,
                    previous_stats=None, return_stats=False):
    """Match LAB stats to the target, smoothing same-track stats over time."""
    if sample_mask is None or int(np.count_nonzero(sample_mask)) < 12:
        return (patch, previous_stats) if return_stats else patch
    target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    target_values = target_lab[sample_mask]
    patch_values = patch_lab[sample_mask]
    current_stats = {
        'target_mean': target_values.mean(axis=0),
        'target_std': target_values.std(axis=0),
        'patch_mean': patch_values.mean(axis=0),
        'patch_std': np.maximum(patch_values.std(axis=0), 1.0),
    }
    stats = {}
    for name, current in current_stats.items():
        previous = None if previous_stats is None else previous_stats.get(name)
        stats[name] = (current if previous is None else
                       LAB_STATS_CURRENT_WEIGHT * current + (1.0 - LAB_STATS_CURRENT_WEIGHT) * previous)
    target_mean, target_std = stats['target_mean'], stats['target_std']
    patch_mean, patch_std = stats['patch_mean'], stats['patch_std']
    scale = np.clip(target_std / patch_std, 0.5, 2.0)
    matched = (patch_lab - patch_mean) * scale + target_mean
    matched = patch_lab * (1.0 - strength) + matched * strength
    matched = np.clip(np.rint(matched), 0.0, 255.0).astype(np.uint8)
    result = cv2.cvtColor(matched, cv2.COLOR_LAB2BGR)
    return (result, stats) if return_stats else result


SKIN_TONE_TRANSFER_STRENGTH = 0.65
SKIN_TONE_MAX_L_SHIFT = 16.0
SKIN_TONE_MAX_AB_SHIFT = 9.0
SKIN_TONE_L_SCALE_MIN = 0.88
SKIN_TONE_L_SCALE_MAX = 1.12
SKIN_TONE_STATS_EMA_ALPHA = TEMPORAL_EMA_ALPHA
SKIN_TONE_FEATHER_MIN_SIGMA = 2.0


def _inner_skin_transfer_mask(face, target, shape, exclude_mask=None):
    """Boolean inner-cheek/forehead skin mask, excluding brows/eyes/lips/hair."""
    height, width = shape[:2]
    contour = _face_contour_mask(face, shape) > 0
    if not contour.any():
        return np.zeros((height, width), dtype=bool)
    ys, xs = np.nonzero(contour)
    top, bottom = int(ys.min()), int(ys.max())
    left, right = int(xs.min()), int(xs.max())
    box_w = max(right - left + 1, 1)
    box_h = max(bottom - top + 1, 1)
    center_x = 0.5 * (left + right)
    yy, xx = np.ogrid[:height, :width]

    def ellipse(center_y, half_x, half_y):
        return (((xx - center_x) / max(half_x, 1.0)) ** 2
                + ((yy - center_y) / max(half_y, 1.0)) ** 2) <= 1.0

    forehead = ellipse(top + 0.16 * box_h, 0.28 * box_w, 0.11 * box_h)
    left_cheek = ellipse(top + 0.54 * box_h, 0.16 * box_w, 0.14 * box_h) & (xx < center_x)
    right_cheek = ellipse(top + 0.54 * box_h, 0.16 * box_w, 0.14 * box_h) & (xx > center_x)
    region = (forehead | left_cheek | right_cheek) & contour
    locked = _feature_lock_mask(face, shape)
    lab_luma = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)[:, :, 0]
    contour_luma = lab_luma[contour]
    median_luma = float(np.median(contour_luma)) if contour_luma.size else 128.0
    hair = lab_luma < max(20.0, 0.42 * median_luma)
    mask = region & ~locked & ~hair
    if exclude_mask is not None:
        exclude = np.asarray(exclude_mask, dtype=bool)
        if exclude.shape == mask.shape:
            mask &= ~exclude
    if int(np.count_nonzero(mask)) < 12:
        dist = cv2.distanceTransform(contour.astype(np.uint8), cv2.DIST_L2, 5)
        core = dist >= max(1.0, 0.08 * min(box_w, box_h))
        mask = contour & core & ~locked & ~hair
        if exclude_mask is not None:
            exclude = np.asarray(exclude_mask, dtype=bool)
            if exclude.shape == mask.shape:
                mask &= ~exclude
    return np.asarray(mask, dtype=bool)


def _transfer_skin_tone_lab(target, patch, face, strength=SKIN_TONE_TRANSFER_STRENGTH,
                            previous_stats=None, return_stats=False):
    """Softly transfer inner-skin LAB L*/a*/b* from target frame onto swapped face.

    Shifts are bounded per channel (lighting + tint) with a bounded L contrast
    scale and an EMA alpha of 0.75 over consecutive-frame transfer statistics,
    then feathered through the inner cheek/forehead skin mask.
    """
    skin_mask = _inner_skin_transfer_mask(face, target, target.shape)
    if int(np.count_nonzero(skin_mask)) < 12:
        return (patch, previous_stats) if return_stats else patch
    x, y, w, h = cv2.boundingRect(skin_mask.astype(np.uint8))
    if w < 4 or h < 4:
        return (patch, previous_stats) if return_stats else patch
    sigma = max(SKIN_TONE_FEATHER_MIN_SIGMA, 0.04 * min(w, h))
    pad = int(math.ceil(2.5 * sigma)) + 2
    height, width = target.shape[:2]
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(width, x + w + pad), min(height, y + h + pad)
    roi_mask = skin_mask[top:bottom, left:right]
    target_lab = cv2.cvtColor(target[top:bottom, left:right], cv2.COLOR_BGR2LAB).astype(np.float32)
    patch_lab = cv2.cvtColor(patch[top:bottom, left:right], cv2.COLOR_BGR2LAB).astype(np.float32)
    target_values = target_lab[roi_mask]
    patch_values = patch_lab[roi_mask]
    current = {
        'skin_target_mean': target_values.mean(axis=0),
        'skin_target_std': np.maximum(target_values.std(axis=0), 1.0),
        'skin_patch_mean': patch_values.mean(axis=0),
        'skin_patch_std': np.maximum(patch_values.std(axis=0), 1.0),
    }
    stats = {}
    for name, value in current.items():
        previous = None if previous_stats is None else previous_stats.get(name)
        stats[name] = _ema_smooth(value, previous, SKIN_TONE_STATS_EMA_ALPHA)
    target_mean, target_std = stats['skin_target_mean'], stats['skin_target_std']
    patch_mean, patch_std = stats['skin_patch_mean'], stats['skin_patch_std']
    delta = target_mean - patch_mean
    delta[0] = float(np.clip(delta[0], -SKIN_TONE_MAX_L_SHIFT, SKIN_TONE_MAX_L_SHIFT))
    delta[1] = float(np.clip(delta[1], -SKIN_TONE_MAX_AB_SHIFT, SKIN_TONE_MAX_AB_SHIFT))
    delta[2] = float(np.clip(delta[2], -SKIN_TONE_MAX_AB_SHIFT, SKIN_TONE_MAX_AB_SHIFT))
    l_scale = float(np.clip(target_std[0] / max(float(patch_std[0]), 1e-3),
                            SKIN_TONE_L_SCALE_MIN, SKIN_TONE_L_SCALE_MAX))
    transferred = patch_lab.copy()
    transferred[:, :, 0] += float(strength) * (
        delta[0] + (l_scale - 1.0) * (patch_lab[:, :, 0] - patch_mean[0]))
    transferred[:, :, 1] += float(strength) * delta[1]
    transferred[:, :, 2] += float(strength) * delta[2]
    transferred = np.clip(transferred, 0.0, 255.0)
    transferred_bgr = cv2.cvtColor(
        np.rint(transferred).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    feather = cv2.GaussianBlur(roi_mask.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    feather = np.clip(feather, 0.0, 1.0)[:, :, None]
    patch_roi = patch[top:bottom, left:right].astype(np.float32)
    blended = transferred_bgr * feather + patch_roi * (1.0 - feather)
    result = patch.copy()
    result[top:bottom, left:right] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    stats['skin_delta'] = delta.astype(np.float32)
    stats['skin_l_scale'] = np.float32(l_scale)
    return (result, stats) if return_stats else result


def _dual_zone_face_alpha(contour, dist, feature_lock, edge_band, sigma,
                          upper_sigma=FACE_UPPER_FEATHER_SIGMA):
    """Asymmetric dual-zone face blend: tight upper face, soft jaw/chin.

    Upper brow/forehead ridge uses a tight sigma (2.5) and every eyebrow,
    glabella, eye, nose and mouth feature polygon is locked at alpha 1.0 so
    original brows/bindis can never ghost into the swapped face. The wider
    sigma (6.0) is restricted to the lower jawline/chin rows so that edge
    stays seamless.
    """
    contour = np.clip(np.asarray(contour, dtype=np.float32), 0.0, 1.0)
    sigma = max(0.1, float(sigma))
    upper_sigma = max(0.1, float(upper_sigma))
    alpha_upper = cv2.GaussianBlur(contour, (0, 0), sigmaX=upper_sigma, sigmaY=upper_sigma)
    alpha_lower = cv2.GaussianBlur(contour, (0, 0), sigmaX=sigma, sigmaY=sigma)
    alpha_lower = cv2.GaussianBlur(
        alpha_lower, (0, 0),
        sigmaX=max(1.0, sigma * FACE_LOWER_FEATHER_SECONDARY_RATIO),
        sigmaY=max(1.0, sigma * FACE_LOWER_FEATHER_SECONDARY_RATIO))
    rows = np.flatnonzero(np.any(contour > 0.5, axis=1))
    if rows.size:
        top, bottom = int(rows[0]), int(rows[-1])
        span = max(bottom - top, 1)
        t = np.clip((np.arange(contour.shape[0], dtype=np.float32) - top) / span, 0.0, 1.0)
        blend = np.clip((t - FACE_LOWER_FEATHER_ROW_START)
                        / (FACE_LOWER_FEATHER_ROW_END - FACE_LOWER_FEATHER_ROW_START), 0.0, 1.0)
        lower_weight = (blend * blend * (3.0 - 2.0 * blend))[:, None]
    else:
        lower_weight = np.zeros((contour.shape[0], 1), dtype=np.float32)
    alpha = alpha_upper * (1.0 - lower_weight) + alpha_lower * lower_weight
    core = dist >= edge_band
    alpha = np.where(core, 1.0, alpha)
    # Feature locks are hard only inside the facial contour; outside it the
    # normal feathered contour falloff must remain in charge.
    inside = (contour > 0.5) & (dist > 0.0)
    feature_lock = np.asarray(feature_lock, dtype=bool) & inside
    alpha = np.where(feature_lock, 1.0, alpha)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _laplacian_pyramid_blend(target, swapped, mask, levels=LAPLACIAN_PYRAMID_LEVELS):
    """Blend two same-size BGR patches with a multi-level Laplacian pyramid.

    ``mask`` is 1 where the swapped face appears and 0 where the original
    target frame is kept. Laplacian pyramid blending matches low-frequency
    lighting across bands while preserving target/frame texture detail.
    """
    levels = max(1, int(levels))
    target_image = target.astype(np.float32)
    swapped_image = swapped.astype(np.float32)
    mask_image = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    if mask_image.ndim == 3:
        mask_image = mask_image[:, :, 0]
    gp_target = [target_image]
    gp_swapped = [swapped_image]
    gp_mask = [mask_image]
    for _ in range(levels):
        if min(gp_target[-1].shape[:2]) < 4:
            break
        gp_target.append(cv2.pyrDown(gp_target[-1]))
        gp_swapped.append(cv2.pyrDown(gp_swapped[-1]))
        gp_mask.append(cv2.pyrDown(gp_mask[-1]))
    depth = len(gp_target) - 1
    lp_target, lp_swapped = [], []
    for index in range(depth):
        size = (gp_target[index].shape[1], gp_target[index].shape[0])
        lp_target.append(gp_target[index] - cv2.pyrUp(gp_target[index + 1], dstsize=size))
        lp_swapped.append(gp_swapped[index] - cv2.pyrUp(gp_swapped[index + 1], dstsize=size))
    lp_target.append(gp_target[-1])
    lp_swapped.append(gp_swapped[-1])
    fused = []
    for index in range(depth + 1):
        weight = gp_mask[index]
        if weight.ndim == 2:
            weight = weight[:, :, None]
        fused.append(lp_swapped[index] * weight + lp_target[index] * (1.0 - weight))
    blended = fused[-1]
    for index in range(depth - 1, -1, -1):
        size = (fused[index].shape[1], fused[index].shape[0])
        blended = cv2.pyrUp(blended, dstsize=size) + fused[index]
    return np.clip(blended, 0.0, 255.0).astype(np.float32)


def _tight_inner_face_matte(contour, feature_lock=None):
    """Landmark-eroded inner-face matte: 1 inside the core, 0 on contour rim."""
    binary = (np.asarray(contour) > 0.5).astype(np.uint8)
    ys, xs = np.nonzero(binary)
    if not ys.size:
        return np.zeros(binary.shape, dtype=np.float32)
    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)
    radius = max(TIGHT_MATTE_MIN_ERODE_PX,
                 int(round(min(width, height) * TIGHT_MATTE_ERODE_RATIO)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (radius * 2 + 1, radius * 2 + 1))
    eroded = cv2.erode(binary, kernel, iterations=1)
    soft = cv2.GaussianBlur(eroded.astype(np.float32), (0, 0), max(1.0, radius * 0.5))
    if feature_lock is not None:
        lock = np.asarray(feature_lock, dtype=bool)
        if lock.shape == binary.shape:
            # Locked eye/brow/lip/nose polygons stay solid inside the contour.
            soft = np.maximum(soft, (lock & (binary > 0)).astype(np.float32))
    return np.clip(soft, 0.0, 1.0).astype(np.float32)


def _blend_target_micro_detail(target, patch, amount=TARGET_MICRO_DETAIL_BLEND,
                               sigma=TARGET_MICRO_DETAIL_SIGMA, mask=None):
    """Blend subtle target micro-detail (eye-socket shadow, eyelid crease,
    lip-corner shading) into the swapped face as luminance-only detail.

    ``mask`` (optional 0..1) restricts the pass to open skin so old target
    eyes/brows/bindis and foreground hands never ghost through the feature
    locks as a dark/bright halo.
    """
    if amount <= 0.0:
        return patch
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), float(sigma))
    if mask is not None:
        weight = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
        if weight.ndim == 3:
            weight = weight[:, :, 0]
        detail = detail * weight
    return patch.astype(np.float32) + float(amount) * detail[:, :, None]


def _protect_face_blend(original, swapped, face, previous_stats=None, return_stats=False, debug=None):
    """Composite the swapped face inside a tight landmark-eroded inner-face matte.

    The matched swapped patch receives a subtle target micro-detail pass
    (eye-socket shadow, eyelid crease, lip-corner shading) and is fused with
    the original frame through a 4-level Laplacian pyramid, so low-frequency
    lighting gradients blend seamlessly while only the tight inner-face core
    is replaced. Locked eye/brow/lip/nose polygons stay solid and foreground
    hands/arms/hair remain in front.
    """
    mask = _face_contour_mask(face, original.shape)
    x, y, w, h = cv2.boundingRect(mask)
    if w < 4 or h < 4:
        return (original, previous_stats) if return_stats else original
    yaw_ratio = _estimate_face_yaw_ratio(face)
    yaw_multiplier = _yaw_blend_multiplier(yaw_ratio)
    pose_yaw_degrees, pose_pitch_degrees = _estimate_head_pose_degrees(face)
    pose_multiplier = _head_pose_blend_multiplier(pose_yaw_degrees, pose_pitch_degrees)
    blend_multiplier = float(np.clip(yaw_multiplier * pose_multiplier, 0.0, 1.0))
    sigma = float(FACE_LOWER_FEATHER_SIGMA)
    sigma *= 1.0 + YAW_PROFILE_FEATHER_BOOST * (1.0 - yaw_multiplier)
    pad = int(np.ceil(3.0 * sigma))
    height, width = original.shape[:2]
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(width, x + w + pad), min(height, y + h + pad)
    target = original[top:bottom, left:right]
    patch = swapped[top:bottom, left:right]
    contour = (mask[top:bottom, left:right] > 0).astype(np.float32)
    dist = cv2.distanceTransform(contour.astype(np.uint8), cv2.DIST_L2, 5)
    edge_band = max(2.0, min(float(w), float(h)) * BLEND_EDGE_BAND_RATIO)
    core = dist >= edge_band
    locked_full = _feature_lock_mask(face, original.shape)
    feature_lock = locked_full[top:bottom, left:right]
    sample_mask = core & ~feature_lock
    if int(np.count_nonzero(sample_mask)) < 12:
        sample_mask = core if int(np.count_nonzero(core)) >= 12 else contour > 0
    matched, stats = _match_face_lab(target, patch, sample_mask,
                                     previous_stats=previous_stats, return_stats=True)
    reference = _tracked_cheek_reference(target, sample_mask, previous_stats)
    if reference is not None and isinstance(stats, dict):
        stats['cheek_mean'], stats['cheek_std'] = reference
    # Large hands, arms or hair crossing the cheek/jaw stay in front; locked
    # feature polygons never get occluder holes.
    foreground = _foreground_occluder_mask(original, face, feature_mask=locked_full,
                                           reference=reference)
    foreground = np.where(feature_lock, 0.0, foreground[top:bottom, left:right])
    # Tight landmark-eroded inner-face matte: the face contour rim keeps the
    # target frame and only the eroded core receives the swapped face.
    matte = _tight_inner_face_matte(contour, feature_lock)
    matte = np.where(feature_lock, matte, matte * (1.0 - np.clip(foreground, 0.0, 1.0)))
    # Smoothly attenuate the entire swapped face (including locked features)
    # on extreme yaw/pitch turns (>55 deg) so side profiles blend naturally
    # without stretched cheek/jaw seams.
    matte = np.clip(matte * blend_multiplier, 0.0, 1.0)
    # Subtle target micro-detail pass (eye-socket shadow, eyelid crease,
    # lip-corner shading) before pyramid compositing. Restrict it to open
    # skin: locked features stay pure swapped pixels (no old eye/brow/bindi
    # ghosting) and a dilated occluder halo suppresses hand-edge ringing.
    detail_mask = (~feature_lock).astype(np.float32)
    if float(foreground.max()) > 1e-4:
        halo = int(max(3, round(TARGET_MICRO_DETAIL_SIGMA * 3.0)))
        occluder = (foreground > 0.02).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (halo * 2 + 1, halo * 2 + 1))
        near_occluder = cv2.dilate(occluder, kernel) > 0
        detail_mask[near_occluder] = 0.0
    detail_mask *= (matte > 0.5).astype(np.float32)
    detailed = _blend_target_micro_detail(target, matched,
                                          amount=TARGET_MICRO_DETAIL_BLEND,
                                          sigma=TARGET_MICRO_DETAIL_SIGMA,
                                          mask=detail_mask)
    detailed = np.clip(detailed, 0.0, 255.0)
    pyramid = _laplacian_pyramid_blend(target, detailed, matte,
                                       levels=LAPLACIAN_PYRAMID_LEVELS)
    # Keep the solid core byte-exact on the swapped patch and pixels outside
    # the matte byte-identical to the target frame. The pyramid is used only
    # for the soft matte transition band, so coarse pyramid levels cannot
    # bleed target cheek/occluder color across a solid core or locked feature.
    solid = matte >= 0.99
    empty = matte <= 0.005
    # Gate the pyramid's low-frequency bands by the full-resolution tight matte
    # so coarse levels cannot spill swapped skin past the matte rim.
    gated = (target.astype(np.float32)
             + matte[:, :, None] * (pyramid - target.astype(np.float32)))
    blended = np.where(solid[:, :, None], detailed,
                       np.where(empty[:, :, None], target.astype(np.float32), gated))
    blended = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
    result = original.copy()
    result[top:bottom, left:right] = blended
    if debug is not None:
        full_alpha = np.zeros(original.shape[:2], dtype=np.float32)
        full_alpha[top:bottom, left:right] = matte
        debug['face_alpha'] = full_alpha
        debug['face_contour_mask'] = mask.copy()
        debug['feature_lock_mask'] = locked_full.copy()
        debug['foreground_alpha'] = np.zeros(original.shape[:2], dtype=np.float32)
        debug['foreground_alpha'][top:bottom, left:right] = foreground
    if isinstance(stats, dict):
        stats['yaw_ratio'] = yaw_ratio
        stats['yaw_blend'] = yaw_multiplier
        stats['pose_yaw_degrees'] = pose_yaw_degrees
        stats['pose_pitch_degrees'] = pose_pitch_degrees
        stats['pose_blend'] = pose_multiplier
        stats['blend_multiplier'] = blend_multiplier
        stats['matte_area'] = int(np.count_nonzero(matte > 0.5))
    return (result, stats) if return_stats else result

def _leading_black_trim_frames(cap, fps, max_seconds=0.2, threshold=8.0):
    """Skip only a short black fade at the head and leave later frames untouched."""
    limit = max(1, int(round(float(fps) * max_seconds)))
    first_visible = None
    for index in range(limit + 1):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray)) >= threshold:
            first_visible = index
            break
    if first_visible is None or first_visible == 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return 0
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, first_visible):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return 0
    return first_visible


def _polish_frame(frame):
    """Apply restrained full-resolution sharpening and vibrance without resizing."""
    blurred = cv2.GaussianBlur(frame, (0, 0), 0.8)
    crisp = cv2.addWeighted(frame, 1.10, blurred, -0.10, 0)
    hsv = cv2.cvtColor(crisp, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * 1.025, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# Deterministic per-account visual identity: every account gets a gentle
# natural-fabric outfit shift plus a mask-free global cinematic grade while
# skin, face and dark hair/shadows stay untouched.
VISUAL_IDENTITY_PALETTES = (
    # name, gentle signed OpenCV hue shift (degrees / 2), saturation scale,
    # value contrast, value lift. Kept within +-10 hue units and ~1.0x
    # saturation so clothes never turn neon purple or green.
    ('terracotta', 9, 1.03, 1.03, 1.5),
    ('indigo', 7, 1.02, 1.03, 1.0),
    ('rosewood', 5, 1.03, 1.04, 1.5),
    ('plum', 3, 1.02, 1.03, 1.0),
    ('teal', 1, 1.02, 1.03, 1.5),
    ('amber', -1, 1.03, 1.04, 1.5),
    ('olive', -3, 1.01, 1.03, 1.0),
    ('coral', -5, 1.04, 1.04, 1.5),
    ('sage', -7, 1.01, 1.03, 1.5),
    ('slate', -9, 1.02, 1.03, 1.0),
)
VISUAL_SKIN_YCRCB_Y_MIN = 35
VISUAL_SKIN_YCRCB_CR_MIN = 133
VISUAL_SKIN_YCRCB_CR_MAX = 173
VISUAL_SKIN_YCRCB_CB_MIN = 77
VISUAL_SKIN_YCRCB_CB_MAX = 127
VISUAL_SKIN_HSV_H_MAX = 25
VISUAL_SKIN_HSV_H_WRAP_MIN = 160
VISUAL_SKIN_HSV_S_MIN = 18
VISUAL_SKIN_HSV_S_MAX = 190
VISUAL_SKIN_HSV_V_MIN = 45
VISUAL_SKIN_DILATE_PX = 5
VISUAL_SKIN_FEATHER_SIGMA = 2.0
VISUAL_OUTFIT_HUE_JITTER = 0.4
VISUAL_OUTFIT_SATURATION_JITTER = 0.02
VISUAL_OUTFIT_SATURATION_MIN = 0.98
VISUAL_OUTFIT_SATURATION_MAX = 1.06
VISUAL_OUTFIT_DARK_V_MIN = 80
VISUAL_OUTFIT_DARK_L_MAX = 38.0
VISUAL_OUTFIT_FEATHER_SIGMA = 6.0
VISUAL_BACKGROUND_TEMP_MAX = 0.16
VISUAL_BACKGROUND_TINT_MAX = 0.12
VISUAL_BACKGROUND_CONTRAST_MIN = 0.96
VISUAL_BACKGROUND_CONTRAST_MAX = 1.08
VISUAL_VIGNETTE_MIN = 0.12
VISUAL_VIGNETTE_MAX = 0.22


def _visual_unit(digest, offset):
    """Map two digest bytes to a deterministic -1..1 float."""
    value = int.from_bytes(digest[offset:offset + 2], 'big')
    return (value / 65535.0) * 2.0 - 1.0


def _visual_account_number(account_id):
    digits = ''
    for char in reversed(str(account_id or '').strip()):
        if char.isdigit():
            digits = char + digits
        else:
            break
    return int(digits) if digits else 0


def build_visual_identity(seed='', account_id=''):
    """Deterministic per-account/reel look parameters (no global RNG state)."""
    key = f"{str(account_id or '').strip().lower()}|{str(seed or '').strip()}"
    digest = hashlib.sha256(key.encode('utf-8')).digest()
    number = _visual_account_number(account_id)
    if number > 0:
        palette = VISUAL_IDENTITY_PALETTES[(number - 1) % len(VISUAL_IDENTITY_PALETTES)]
    else:
        palette = VISUAL_IDENTITY_PALETTES[digest[0] % len(VISUAL_IDENTITY_PALETTES)]
    name, base_hue, base_saturation, base_contrast, base_lift = palette
    hue_jitter = _visual_unit(digest, 1) * VISUAL_OUTFIT_HUE_JITTER
    saturation_jitter = _visual_unit(digest, 3) * VISUAL_OUTFIT_SATURATION_JITTER
    contrast_mix = (_visual_unit(digest, 9) + 1.0) * 0.5
    vignette_mix = (_visual_unit(digest, 11) + 1.0) * 0.5
    return {
        'name': name,
        'outfit_hue': int(round(base_hue + hue_jitter)),
        'outfit_saturation': float(min(
            VISUAL_OUTFIT_SATURATION_MAX,
            max(VISUAL_OUTFIT_SATURATION_MIN, base_saturation + saturation_jitter))),
        'outfit_contrast': float(base_contrast),
        'outfit_lift': float(base_lift),
        'background_temperature': float(_visual_unit(digest, 5) * VISUAL_BACKGROUND_TEMP_MAX),
        'background_tint': float(_visual_unit(digest, 7) * VISUAL_BACKGROUND_TINT_MAX),
        'background_contrast': float(
            VISUAL_BACKGROUND_CONTRAST_MIN
            + (VISUAL_BACKGROUND_CONTRAST_MAX - VISUAL_BACKGROUND_CONTRAST_MIN) * contrast_mix),
        'background_lift': float(_visual_unit(digest, 13) * 3.0),
        'vignette': float(VISUAL_VIGNETTE_MIN
                          + (VISUAL_VIGNETTE_MAX - VISUAL_VIGNETTE_MIN) * vignette_mix),
    }


def _skin_protection_mask(frame, tracks=None):
    """Feathered matte (1 = skin/face, excluded from outfit hue shifting).

    Combines a YCrCb + HSV human-skin detector (hands, arms, any visible skin)
    with tracked face contours and neck/upper-chest polygons so the face and
    neck keep their natural tone through the outfit recolour pass.  The global
    grade is applied uniformly afterwards, so this mask no longer creates an
    ungraded/pasted boundary around hair or background.
    """
    height, width = frame.shape[:2]
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    y_ch, cr_ch, cb_ch = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ycc_skin = ((y_ch >= VISUAL_SKIN_YCRCB_Y_MIN)
                & (cr_ch >= VISUAL_SKIN_YCRCB_CR_MIN) & (cr_ch <= VISUAL_SKIN_YCRCB_CR_MAX)
                & (cb_ch >= VISUAL_SKIN_YCRCB_CB_MIN) & (cb_ch <= VISUAL_SKIN_YCRCB_CB_MAX))
    hsv_skin = (((h_ch <= VISUAL_SKIN_HSV_H_MAX) | (h_ch >= VISUAL_SKIN_HSV_H_WRAP_MIN))
                & (s_ch >= VISUAL_SKIN_HSV_S_MIN) & (s_ch <= VISUAL_SKIN_HSV_S_MAX)
                & (v_ch >= VISUAL_SKIN_HSV_V_MIN))
    skin = (ycc_skin & hsv_skin).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    protected = skin
    for track in tracks or ():
        if not isinstance(track, dict):
            continue
        bbox = np.asarray(track.get('bbox', []), dtype=np.float32)
        if bbox.shape == (4,) and np.isfinite(bbox).all():
            x1, y1, x2, y2 = (float(value) for value in bbox)
            face_w = max(x2 - x1, 1.0)
            face_h = max(y2 - y1, 1.0)
            neck = np.array([
                [x1 + 0.24 * face_w, y2 - 0.20 * face_h],
                [x2 - 0.24 * face_w, y2 - 0.20 * face_h],
                [x2 + 0.08 * face_w, y2 + 0.52 * face_h],
                [x1 - 0.08 * face_w, y2 + 0.52 * face_h],
            ], dtype=np.int32)
            cv2.fillConvexPoly(protected, neck, 255, lineType=cv2.LINE_AA)
        face = SimpleNamespace(
            bbox=track.get('bbox'),
            kps=track.get('kps'),
            landmark_2d_106=track.get('landmark_2d_106'),
        )
        protected = np.maximum(protected, _face_contour_mask(face, frame.shape))
    binary = (protected > 0).astype(np.uint8) * 255
    if VISUAL_SKIN_DILATE_PX > 0:
        size = int(VISUAL_SKIN_DILATE_PX) * 2 + 1
        binary = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    alpha = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (0, 0), VISUAL_SKIN_FEATHER_SIGMA)
    # Keep the whole protection matte smooth (no hard max() step at the binary
    # boundary); this mask is only used to exclude skin from outfit colour
    # shifting, never to paste ungraded pixels back over the global grade.
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _visual_face_anchor(shape, tracks=None):
    """Organic face anchor from landmarks/keypoints (never a rectangular box)."""
    height, width = shape[:2]
    center_x = width * 0.5
    face_top = height * 0.12
    face_bottom = height * 0.42
    face_width = width * 0.42
    best_area = -1.0
    for track in tracks or ():
        if not isinstance(track, dict):
            continue
        landmarks = np.asarray(track.get('landmark_2d_106', []), dtype=np.float32)
        if landmarks.shape == (106, 2) and np.isfinite(landmarks).all():
            xs, ys = landmarks[:, 0], landmarks[:, 1]
            width_est = max(float(np.ptp(xs)), width * 0.08)
            height_est = max(float(np.ptp(ys)), height * 0.08)
            if width_est * height_est > best_area:
                best_area = width_est * height_est
                center_x = float(xs.mean())
                face_top = float(ys.min())
                face_bottom = float(ys.max())
                face_width = width_est
            continue
        kps = np.asarray(track.get('kps', []), dtype=np.float32)
        if kps.shape == (5, 2) and np.isfinite(kps).all():
            eye_span = max(float(np.linalg.norm(kps[1] - kps[0])), 2.0)
            width_est = eye_span * 3.2
            height_est = eye_span * 4.0
            if width_est * height_est > best_area:
                best_area = width_est * height_est
                center_x = float((kps[0][0] + kps[1][0] + kps[2][0]) / 3.0)
                face_top = float(min(kps[0][1], kps[1][1])) - eye_span * 1.35
                face_bottom = float(max(kps[3][1], kps[4][1])) + eye_span * 0.55
                face_width = width_est
    center_x = float(np.clip(center_x, width * 0.12, width * 0.88))
    face_width = float(np.clip(face_width, width * 0.12, width * 0.78))
    face_top = float(np.clip(face_top, 0.0, height - 1.0))
    face_bottom = float(np.clip(max(face_bottom, face_top + height * 0.08), 0.0, height - 1.0))
    face_height = max(face_bottom - face_top, height * 0.08)
    shoulder_y = float(np.clip(face_bottom + face_height * 0.02, 0.0, float(height)))
    return {
        'center_x': center_x,
        'face_width': face_width,
        'face_height': face_height,
        'face_top': face_top,
        'face_bottom': face_bottom,
        'shoulder_y': shoulder_y,
    }


def _head_region_mask(shape, tracks=None):
    """Smooth organic head + hair ellipse above the shoulder line (0..1)."""
    height, width = shape[:2]
    anchor = _visual_face_anchor(shape, tracks)
    mask = np.zeros((height, width), dtype=np.uint8)
    center_x = int(round(anchor['center_x']))
    center_y = int(round(anchor['face_top'] + 0.38 * anchor['face_height']))
    rx = max(2, int(round(anchor['face_width'] * 0.72)))
    ry = max(2, int(round(anchor['face_height'] * 0.72)))
    cv2.ellipse(mask, (center_x, center_y), (rx, ry), 0, 0, 360, 255, -1, cv2.LINE_AA)
    limit = int(round(min(max(anchor['shoulder_y'], 0.0), float(height))))
    if limit < height:
        mask[limit:, :] = 0
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3.0)
    return np.clip(soft, 0.0, 1.0).astype(np.float32)


def _selfie_segmentation_mask(frame):
    """Optional MediaPipe SelfieSegmentation person mask (0..1), else None.

    The optional dependency is imported lazily and its segmenter is cached for
    the process so per-frame video processing does not re-initialise it.
    """
    mp = globals().get('_MEDIAPIPE_CACHE', 'unloaded')
    if mp == 'unloaded':
        try:
            import mediapipe as mp
        except Exception:
            mp = None
        globals()['_MEDIAPIPE_CACHE'] = mp
    if not mp:
        return None
    try:
        segmenter = globals().get('_SELFIE_SEGMENTER_CACHE')
        if segmenter is None:
            selfie = getattr(getattr(getattr(mp, 'solutions', None), 'selfie_segmentation', None),
                             'SelfieSegmentation', None)
            if selfie is None:
                return None
            segmenter = selfie(model_selection=1)
            globals()['_SELFIE_SEGMENTER_CACHE'] = segmenter
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = segmenter.process(rgb)
        mask = getattr(result, 'segmentation_mask', None)
        if mask is None:
            return None
        mask = np.asarray(mask, dtype=np.float32)
        if mask.shape[:2] != frame.shape[:2]:
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        return np.clip(mask, 0.0, 1.0)
    except Exception:
        return None


def _torso_cloth_mask(frame, protected, tracks=None, head_mask=None):
    """Smooth torso-only clothing mask; excludes head/hair, dark pixels and skin."""
    height, width = frame.shape[:2]
    anchor = _visual_face_anchor(frame.shape, tracks)
    center_x = float(anchor['center_x'])
    face_width = float(anchor['face_width'])
    face_height = float(anchor['face_height'])
    top_y = float(min(height - 1.0, max(0.0, anchor['shoulder_y'])))
    shoulder_full = float(min(height - 1.0, top_y + 0.10 * face_height))
    half_top = max(face_width * 0.52, width * 0.08)
    half_shoulder = min(width * 0.48, max(face_width * 0.95, width * 0.18))
    half_waist = min(width * 0.50, max(face_width * 1.25, width * 0.28))
    torso = np.array([
        [center_x - half_top, top_y],
        [center_x + half_top, top_y],
        [center_x + half_shoulder, shoulder_full],
        [center_x + half_waist, height + 2.0],
        [center_x - half_waist, height + 2.0],
        [center_x - half_shoulder, shoulder_full],
    ], dtype=np.float32)
    binary = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(binary, np.rint(torso).astype(np.int32), 255, lineType=cv2.LINE_AA)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    torso_soft = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (0, 0),
                                  VISUAL_OUTFIT_FEATHER_SIGMA)
    person = _selfie_segmentation_mask(frame)
    if person is not None:
        person_soft = np.asarray(person, dtype=np.float32)
        if person_soft.shape[:2] != (height, width):
            person_soft = cv2.resize(person_soft, (width, height), interpolation=cv2.INTER_LINEAR)
        person_soft = np.clip(person_soft, 0.0, 1.0)
        person_soft = cv2.GaussianBlur(person_soft, (0, 0), max(1.0, VISUAL_OUTFIT_FEATHER_SIGMA * 0.5))
        torso_soft = np.minimum(torso_soft, person_soft)
    if head_mask is None:
        head_mask = _head_region_mask(frame.shape, tracks)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    value = hsv[:, :, 2]
    lstar = lab[:, :, 0] * (100.0 / 255.0)
    # Soft shadow gate: exactly zero at/below the dark thresholds, then a
    # smoothstep ramp over a small band.  A binary dark cutoff sliced gradient
    # fabric into a blocky patch.
    dark_gate = np.clip((value - float(VISUAL_OUTFIT_DARK_V_MIN)) / 32.0, 0.0, 1.0)
    dark_gate *= np.clip((lstar - float(VISUAL_OUTFIT_DARK_L_MAX)) / 8.0, 0.0, 1.0)
    dark_gate = dark_gate * dark_gate * (3.0 - 2.0 * dark_gate)
    gate = 1.0 - np.clip(np.asarray(protected, dtype=np.float32), 0.0, 1.0)
    gate *= 1.0 - np.clip(np.asarray(head_mask, dtype=np.float32), 0.0, 1.0)
    gate *= dark_gate
    # Background exclusion from a border colour model in LAB.  This keeps
    # walls/floors inside the loose torso prior from receiving cloth hue shift
    # without introducing a rectangular subject mask or requiring MediaPipe.
    # The distance field is evaluated on a small LAB copy and resized smoothly.
    small_w = max(8, width // 4)
    small_h = max(8, height // 4)
    small_lab = cv2.resize(lab, (small_w, small_h), interpolation=cv2.INTER_AREA)
    edge_y = max(2, small_h // 24)
    edge_x = max(2, small_w // 24)
    top_border = small_lab[:max(edge_y * 2, 3), :, :].reshape(-1, 3)
    side_border = np.concatenate([
        small_lab[:, :edge_x, :].reshape(-1, 3),
        small_lab[:, -edge_x:, :].reshape(-1, 3),
    ], axis=0)
    border_samples = np.concatenate([top_border, side_border], axis=0)
    quant = (border_samples // 16.0) * 16.0 + 8.0
    bins, counts = np.unique(quant, axis=0, return_counts=True)
    top_bins = bins[np.argsort(counts)[::-1][:24]].astype(np.float32)
    flat = small_lab.reshape(-1, 3).astype(np.float32)
    if top_bins.size:
        best = np.full(flat.shape[0], 1e9, dtype=np.float32)
        for centre in top_bins:
            delta = flat - centre
            np.minimum(best, np.sum(delta * delta, axis=1), out=best)
        distance = np.sqrt(best).reshape(small_h, small_w)
        bg_gate = np.clip((distance - 12.0) / 14.0, 0.0, 1.0)
        bg_gate = bg_gate * bg_gate * (3.0 - 2.0 * bg_gate)
        bg_gate = cv2.resize(bg_gate.astype(np.float32), (width, height),
                             interpolation=cv2.INTER_LINEAR)
        gate *= np.clip(bg_gate, 0.0, 1.0)
    return np.clip(torso_soft * gate, 0.0, 1.0).astype(np.float32)


def _shift_outfit_colors(frame, outfit_alpha, identity, head_mask=None):
    """Disabled: preserve real source clothing colours and scene lighting.

    The old per-account HSV outfit shift tinted fabric independently of the
    face and produced an artificial pasted/synthetic skin-to-outfit boundary.
    """
    return frame


def _grade_background(frame, background_alpha=None, identity=None):
    """Disabled: no artificial LUT/vignette grade after face swap.

    Keeping the original exposure, white balance and lighting continuity is
    what makes the swapped face sit naturally in the real smartphone frame.
    """
    return frame


def _restore_track_coordinates(tracks, shape):
    """Map upright-frame tracks back into the restored output frame coordinates.

    ``swap_video`` uprights a rolled frame for face swapping, then restores the
    original orientation; the saved tracks still use the upright frame space.
    """
    height, width = shape[:2]
    adjusted = []
    for track in tracks or ():
        if not isinstance(track, dict):
            continue
        angle = float(track.get('upright_angle', 0.0) or 0.0) % 360.0
        if not math.isfinite(angle) or angle < 1e-9 or 360.0 - angle < 1e-9:
            adjusted.append(track)
            continue
        rotated_width, rotated_height = _rotation_canvas_size(width, height, angle)
        forward = _expanded_rotation_matrix(width, height, angle, (rotated_width, rotated_height))
        inverse = cv2.invertAffineTransform(forward)
        mapped = dict(track)
        bbox = np.asarray(track.get('bbox', []), dtype=np.float32)
        if bbox.shape == (4,) and np.isfinite(bbox).all():
            corners = np.array([[bbox[0], bbox[1]], [bbox[2], bbox[1]],
                                [bbox[2], bbox[3]], [bbox[0], bbox[3]]], dtype=np.float32)
            moved = cv2.transform(corners[None], inverse)[0]
            mapped['bbox'] = np.array([moved[:, 0].min(), moved[:, 1].min(),
                                       moved[:, 0].max(), moved[:, 1].max()], dtype=np.float32)
        for key in ('kps', 'landmark_2d_106'):
            points = track.get(key)
            if points is None:
                continue
            points = np.asarray(points, dtype=np.float32)
            if points.ndim == 2 and points.size and np.isfinite(points).all():
                mapped[key] = cv2.transform(points[None], inverse)[0]
        adjusted.append(mapped)
    return adjusted


def _apply_visual_identity(frame, identity=None, tracks=None, debug=None):
    """Preserve the real frame's clothing colours, skin tone and lighting.

    Post-swap LUT grading and outfit hue shifting are intentionally disabled:
    they were the main source of synthetic-looking skin/lighting.  The debug
    mattes are still computed so the diagnostic stage frames remain available,
    but the returned image is the untouched composited frame.
    """
    if identity is None:
        identity = build_visual_identity()
    tracks = _restore_track_coordinates(tracks, frame.shape)
    protected = _skin_protection_mask(frame, tracks)
    head = _head_region_mask(frame.shape, tracks)
    outfit_alpha = _torso_cloth_mask(frame, protected, tracks, head)
    if debug is not None:
        debug['outfit_alpha'] = outfit_alpha.copy()
        debug['protected_alpha'] = protected.copy()
        debug['head_mask'] = head.copy()
    return frame.copy()


def _swap_frame(frame, timestamp, width, previous_tracks, analysis, model,
                source_face, restorer, debug=None):
    """Detect, track/hold, swap, restore and blend one frame."""
    # Capture the target output height before upright rotation expands/transposes
    # the working frame; restoration must crop back to the original dimensions.
    height = int(frame.shape[0])
    if debug is not None:
        debug['original_frame'] = frame.copy()
        debug['upright_angle'] = 0.0
    frame_swapped = False
    next_tracks = []
    used_tracks = set()
    faces = analysis.get(frame) or []
    upright_angle = 0.0
    rotation = _upright_rotation_for_roll(_dominant_face_roll(faces))
    if not faces and previous_tracks:
        rotation = float(previous_tracks[0].get('upright_angle', 0.0) or 0.0)
    if rotation:
        upright_frame = _rotate_frame_upright(frame, rotation)
        upright_faces = analysis.get(upright_frame) or []
        if upright_faces or not faces:
            frame, faces, upright_angle = upright_frame, upright_faces, rotation
    if debug is not None:
        debug['upright_angle'] = float(upright_angle)
    targets = []
    for target_face in faces:
        track = _smooth_face_keypoints(
            target_face, previous_tracks, used_tracks,
            frame_width=width, timestamp=timestamp)
        track['upright_angle'] = float(upright_angle)
        track['missed_frames'] = 0
        targets.append((target_face, track))
    # Hold tracks across brief hand/motion detection dropouts (up to 6 frames).
    # A frame with only brand-new unmatched detections is a scene change and
    # must not ghost-hold stale tracks.
    if not (faces and not used_tracks):
        for index, previous in enumerate(previous_tracks):
            if index in used_tracks:
                continue
            age = int(previous.get('missed_frames', 0) or 0) + 1
            target_face = _held_face_from_track(previous, age)
            if target_face is None:
                continue
            held_track = dict(previous)
            held_track['missed_frames'] = age
            held_track['timestamp'] = float(timestamp)
            held_track['upright_angle'] = float(upright_angle)
            targets.append((target_face, held_track))
    for target_face, track in targets:
        swapped_frame = model.get(frame, target_face, source_face, paste_back=True)
        if swapped_frame is not None:
            if debug is not None and 'raw_face_swap' not in debug:
                debug['raw_face_swap'] = swapped_frame.copy()
            restored_frame = _restore_face(swapped_frame, target_face, restorer)
            matched = _match_face_skin_tone(frame, restored_frame, target_face)
            matched, skin_stats = _transfer_skin_tone_lab(
                frame, matched, target_face,
                previous_stats=track.get('skin_stats'), return_stats=True)
            track['skin_stats'] = skin_stats
            blend_debug = debug if (debug is not None and 'face_alpha' not in debug) else None
            if blend_debug is None:
                frame, track['lab_stats'] = _protect_face_blend(
                    frame, matched, target_face,
                    previous_stats=track.get('lab_stats'), return_stats=True)
            else:
                frame, track['lab_stats'] = _protect_face_blend(
                    frame, matched, target_face,
                    previous_stats=track.get('lab_stats'), return_stats=True, debug=blend_debug)
            frame_swapped = True
        next_tracks.append(track)
    if upright_angle:
        if debug is not None and 'face_alpha' in debug:
            restored_alpha = _restore_upright_frame(debug['face_alpha'], upright_angle, (width, height))
            debug['face_alpha'] = np.clip(restored_alpha, 0.0, 1.0).astype(np.float32)
        if debug is not None and 'raw_face_swap' in debug:
            debug['raw_face_swap'] = _restore_upright_frame(
                debug['raw_face_swap'], upright_angle, (width, height))
        frame = _restore_upright_frame(frame, upright_angle, (width, height))
    return frame, next_tracks, frame_swapped


def _debug_render_enabled():
    return os.environ.get('DEBUG_RENDER_FRAMES', '').strip().lower() in ('1', 'true', 'yes', 'on')


def _debug_output_dir():
    raw = os.environ.get('DEBUG_RENDER_DIR', '').strip()
    directory = Path(raw).expanduser() if raw else WORK / 'debug_frames'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _debug_uint8(image):
    array = np.asarray(image)
    if array.dtype == np.uint8:
        return array
    if np.issubdtype(array.dtype, np.floating):
        array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
        peak = float(array.max()) if array.size else 0.0
        floor = float(array.min()) if array.size else 0.0
        if floor >= 0.0 and peak <= 1.0:
            array = array * 255.0
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def _debug_save_png(directory, name, image):
    if image is None:
        return False
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(directory / name), _debug_uint8(image)))


def _debug_extract_encoded_frame(video_path, frame_index):
    """Decode the exact output frame index from the final H.264 MP4."""
    target = max(int(frame_index), 0)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        decoded = None
        for index in range(target + 1):
            ok, current = cap.read()
            if not ok:
                break
            if index == target:
                decoded = current
        if decoded is not None:
            return decoded
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, current = cap.read()
        return current if ok else None
    finally:
        cap.release()


def _write_debug_stage_frames(directory, captured, final_path):
    """Save the 01-07 stage PNGs plus shape/dtype/range metadata."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    trace = captured.get('swap_trace') or {}
    identity = captured.get('identity_trace') or {}
    raw_swap = trace.get('raw_face_swap')
    if raw_swap is None:
        raw_swap = trace.get('original_frame')
    face_alpha = trace.get('face_alpha')
    clothing_mask = identity.get('outfit_alpha')
    composited = captured.get('composited_frame')
    if composited is None:
        composited = trace.get('original_frame')
    after_identity = captured.get('after_identity')
    if after_identity is None:
        after_identity = captured.get('after_polish')
    final_frame = _debug_extract_encoded_frame(final_path, captured.get('frame_index', 0))
    stages = {
        '01_original_frame.png': trace.get('original_frame'),
        '02_raw_face_swap.png': raw_swap,
        '03_face_alpha_matte.png': face_alpha,
        '04_face_composited.png': composited,
        '05_clothing_hair_mask.png': clothing_mask,
        '06_after_identity_grading.png': after_identity,
        '07_final_encoded_frame.png': final_frame,
    }
    saved = {name: _debug_save_png(directory, name, image) for name, image in stages.items()}
    meta = {
        'frame_index': int(captured.get('frame_index', 0)),
        'timestamp': float(captured.get('timestamp', 0.0)),
        'fps': float(captured.get('fps', 0.0)),
        'upright_angle': float(trace.get('upright_angle', 0.0) or 0.0),
        'swapped': bool(captured.get('frame_swapped', False)),
        'saved': saved,
        'shapes': {name: list(np.asarray(image).shape) for name, image in stages.items() if image is not None},
        'dtypes': {name: str(np.asarray(image).dtype) for name, image in stages.items() if image is not None},
    }
    if face_alpha is not None:
        alpha_values = np.asarray(face_alpha, dtype=np.float32)
        meta['face_alpha_range'] = [float(alpha_values.min()), float(alpha_values.max())]
    if clothing_mask is not None:
        mask_values = np.asarray(clothing_mask, dtype=np.float32)
        meta['clothing_mask_range'] = [float(mask_values.min()), float(mask_values.max())]
    (directory / 'debug_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return saved


def _source_face_occlusion_ratio(frame, face):
    """Fraction of the face contour covered by hand/hair foreground occluders."""
    contour = _face_contour_mask(face, frame.shape) > 0
    area = int(np.count_nonzero(contour))
    if area < 16:
        return 0.0
    locked = _feature_lock_mask(face, frame.shape)
    foreground = _foreground_occluder_mask(frame, face, feature_mask=locked)
    covered = np.clip(foreground, 0.0, 1.0)[contour]
    return float(covered.mean()) if covered.size else 0.0


def _enforce_source_quality_gate(source, analysis):
    """Reject source Reels with extreme yaw, tiny/blurred/occluded faces.

    The gate runs on sampled source frames before any swap/GFPGAN render work
    so an unwatchable Reel never consumes CPU minutes or produces a plastic
    half-swapped output.
    """
    verdict = discover.assess_video_quality(
        source, analysis, sample_count=discover.QUALITY_SAMPLE_FRAMES,
        occlusion_fn=_source_face_occlusion_ratio)
    if not verdict.get('accepted', True):
        raise ValueError(verdict.get('message') or discover.source_rejection_message(
            verdict.get('reason')))
    return verdict


def swap_video(source, image_file, silent, final, audio_source=None, seed='', account_id='',
               reference_files=None):
    audio_source = audio_source or source
    _require_audible_audio(audio_source)
    visual_identity = build_visual_identity(seed=seed, account_id=account_id)
    debug_enabled = _debug_render_enabled()
    debug_dir = _debug_output_dir() if debug_enabled else None
    raw_debug_frame = os.environ.get('DEBUG_RENDER_FRAME', '').strip()
    debug_frame_index = int(raw_debug_frame) if raw_debug_frame.isdigit() else None
    debug_captured = None
    final.unlink(missing_ok=True)
    image = cv2.imread(str(image_file))
    if image is None: raise ValueError('Character image could not be decoded.')
    analysis, model = load_models()
    # Reference averaging stays off unless genuine multi-angle photos are
    # explicitly supplied by the caller (main.py filters out the synthetic
    # assets/reference_faces sheets). FACE_REFERENCE_AVERAGING=0 is a hard
    # kill switch; =1 forces averaging when files are present.
    reference_mode = os.environ.get('FACE_REFERENCE_AVERAGING', '').strip().lower()
    if reference_mode in ('0', 'false', 'no', 'off'):
        allow_references = False
    elif reference_mode in ('1', 'true', 'yes', 'on'):
        allow_references = True
    else:
        allow_references = bool(reference_files)
    source_face = _build_source_face(analysis, image, reference_files,
                                     allow_references=allow_references)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise ValueError('Source video could not be decoded.')
    # Pre-render face quality gate: extreme yaw, tiny faces, motion blur or
    # hand/hair occlusion reject the whole Reel before any frame is rendered.
    _enforce_source_quality_gate(source, analysis)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if not 0 < fps <= 120 or not width or not height:
        cap.release(); raise ValueError('Source video has invalid FPS or dimensions.')
    if reported and reported/fps > MAX_SECONDS+0.1:
        cap.release(); raise ValueError('Source exceeds 90 seconds; no trimming was performed.')
    trim_frames = _leading_black_trim_frames(cap, fps)
    audio_offset = trim_frames / fps
    if max(width, height) > MAX_LONG_EDGE:
        scale = MAX_LONG_EDGE/max(width, height)
        width, height = round(width*scale/2)*2, round(height*scale/2)*2
    width, height = max(2, width), max(2, height)
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened(): cap.release(); raise RuntimeError('Could not create intermediate MP4.')
    total_frames = 0
    swapped_frames = 0
    previous_tracks = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            if total_frames/fps >= MAX_SECONDS: raise ValueError('Source exceeds 90 seconds; no trimming was performed.')
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            trace_frame = (
                debug_enabled and debug_captured is None
                and (debug_frame_index is None or total_frames == debug_frame_index))
            swap_trace = {} if trace_frame else None
            frame, previous_tracks, frame_swapped = _swap_frame(
                frame, total_frames / fps, width, previous_tracks,
                analysis, model, source_face, restorer, debug=swap_trace)
            if frame_swapped: swapped_frames += 1
            identity_trace = {} if trace_frame else None
            composited = frame.copy() if trace_frame else None
            frame = _apply_visual_identity(
                frame, visual_identity, previous_tracks,
                debug=identity_trace if trace_frame else None)
            if trace_frame and debug_captured is None and (
                    debug_frame_index is not None or frame_swapped):
                debug_captured = {
                    'frame_index': total_frames,
                    'timestamp': total_frames / fps,
                    'fps': fps,
                    'frame_swapped': bool(frame_swapped),
                    'swap_trace': swap_trace,
                    'identity_trace': identity_trace,
                    'composited_frame': composited,
                    'after_identity': frame.copy(),
                }
            frame = _polish_frame(frame)
            if debug_captured is not None and debug_captured.get('frame_index') == total_frames:
                debug_captured['after_polish'] = frame.copy()
            writer.write(frame); total_frames += 1
    finally:
        cap.release(); writer.release()
    try:
        require_face_swap_coverage(total_frames, swapped_frames)
    except ValueError:
        silent.unlink(missing_ok=True); final.unlink(missing_ok=True)
        raise
    duration = total_frames/fps
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-hide_banner', '-loglevel', 'error',
           '-i', str(silent), '-ss', f'{audio_offset:.6f}', '-i', str(audio_source),
           '-map', '0:v:0', '-map', '1:a?', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '192k', '-ac', '2', '-af', 'aresample=async=1:first_pts=0',
           '-t', f'{duration:.6f}', '-movflags', '+faststart', str(final)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode or not final.exists() or not final.stat().st_size:
        final.unlink(missing_ok=True)
        raise RuntimeError('Audio/video mux failed: '+result.stderr[-2000:])
    try:
        _require_audible_audio(final)
    except RuntimeError:
        final.unlink(missing_ok=True)
        raise
    if debug_enabled and debug_captured is not None:
        try:
            _write_debug_stage_frames(debug_dir, debug_captured, final)
        except Exception as exc:
            print(f'Debug frame dump failed: {exc}', flush=True)
    return duration, total_frames, swapped_frames, True

app = FastAPI(title='Local Reel Face Swap', version='1.0')
app.mount('/static', StaticFiles(directory=str(STATIC)), name='static')

@app.get('/health')
def health(): return {'status': 'ok', 'models_loaded': face_app is not None}

@app.post('/swap')
def swap(request: SwapRequest, authorization: str | None = Header(default=None)):
    if authorization != f'Bearer {API_KEY}': raise HTTPException(status_code=401, detail='Invalid API key')
    if not lock.acquire(blocking=False): raise HTTPException(status_code=429, detail='A swap is already running')
    temp = Path(tempfile.mkdtemp(prefix='swap-', dir=WORK))
    try:
        video, image = temp/'source_video', temp/'character_image'
        download(str(request.video_url), video, MAX_VIDEO_BYTES, 'Source video')
        download(str(request.image_url), image, MAX_IMAGE_BYTES, 'Character image')
        output = STATIC/'output.mp4'; output.unlink(missing_ok=True)
        duration, frames, swapped_frames, has_audio = swap_video(
            video, image, temp/'swapped_silent.mp4', output,
            seed=request.reel_id, account_id=request.account_id)
        base = str(request.public_base_url).rstrip('/')
        return {'output': f'{base}/static/output.mp4', 'caption': request.caption, 'duration_seconds': round(duration, 3),
                'frames_processed': frames, 'swapped_frames': swapped_frames,
                'swapped_ratio': round(swapped_frames/max(frames, 1), 4), 'audio_muxed': has_audio}
    except HTTPException: raise
    except Exception as exc: raise HTTPException(status_code=500, detail=f'Swap failed: {exc}') from exc
    finally:
        shutil.rmtree(temp, ignore_errors=True); lock.release()

def _save_upload(upload: UploadFile, destination: Path, max_bytes: int, label: str):
    size = 0
    with destination.open('wb') as output:
        while True:
            chunk = upload.file.read(1024*1024)
            if not chunk: break
            size += len(chunk)
            if size > max_bytes:
                destination.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f'{label} exceeds the upload limit.')
            output.write(chunk)
    if not size:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f'{label} is empty.')

def _run_swap_files(video: Path, image: Path, temp: Path,
                    caption: str, audio_source: Path | None = None,
                    account_id: str = '', reel_id: str = '',
                    reference_files: list[Path] | None = None):
    output = STATIC/'output.mp4'
    output.unlink(missing_ok=True)
    duration, frames, swapped_frames, has_audio = swap_video(
        video, image, temp/'swapped_silent.mp4', output, audio_source=audio_source or video,
        seed=reel_id, account_id=account_id,
        reference_files=reference_files,
    )
    # This worker runs beside the pipeline in GitHub Actions. The caller uploads
    # this file to a GitHub Release; no public tunnel or URL is needed here.
    return {'output': str(output), 'caption': caption,
            'duration_seconds': round(duration, 3), 'frames_processed': frames,
            'swapped_frames': swapped_frames, 'swapped_ratio': round(swapped_frames/max(frames, 1), 4),
            'audio_muxed': has_audio}

@app.post('/swap-files')
def swap_files(video_file: UploadFile = File(...), image_file: UploadFile = File(...),
               original_audio_file: UploadFile | None = File(default=None),
               reference_files: list[UploadFile] | None = File(default=None),
               caption: str = Form(default=''),
               account_id: str = Form(default=''),
               reel_id: str = Form(default=''),
               authorization: str | None = Header(default=None)):
    if authorization != f'Bearer {API_KEY}': raise HTTPException(status_code=401, detail='Invalid API key')
    if not lock.acquire(blocking=False): raise HTTPException(status_code=429, detail='A swap is already running')
    temp = Path(tempfile.mkdtemp(prefix='swap-upload-', dir=WORK))
    try:
        video, image = temp/'motion-video.mp4', temp/'character-image'
        _save_upload(video_file, video, MAX_VIDEO_BYTES, 'Motion video')
        _save_upload(image_file, image, MAX_IMAGE_BYTES, 'Character image')
        audio_source = video
        if original_audio_file is not None:
            audio_source = temp/'original-audio-video'
            _save_upload(original_audio_file, audio_source, MAX_VIDEO_BYTES, 'Original audio source')
        reference_paths = []
        for index, upload in enumerate(reference_files or ()):
            suffix = Path(getattr(upload, 'filename', '') or '').suffix.lower()
            if suffix not in {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}:
                suffix = '.png'
            destination = temp / f'reference-{index}{suffix}'
            _save_upload(upload, destination, MAX_IMAGE_BYTES, 'Reference image')
            reference_paths.append(destination)
        return _run_swap_files(video, image, temp, caption, audio_source,
                               account_id=account_id, reel_id=reel_id,
                               reference_files=reference_paths)
    except HTTPException: raise
    except Exception as exc: raise HTTPException(status_code=500, detail=f'Swap failed: {exc}') from exc
    finally:
        shutil.rmtree(temp, ignore_errors=True); lock.release()

@app.post('/validate-files')
def validate_files(video_file: UploadFile = File(...),
                   authorization: str | None = Header(default=None)):
    if authorization != f'Bearer {API_KEY}': raise HTTPException(status_code=401, detail='Invalid API key')
    temp = Path(tempfile.mkdtemp(prefix='face-check-', dir=WORK))
    try:
        video = temp/'candidate-video.mp4'
        _save_upload(video_file, video, MAX_VIDEO_BYTES, 'Candidate video')
        analysis, _ = load_models()
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened(): raise HTTPException(status_code=422, detail='Candidate video could not be decoded.')
        total_frames = detected_frames = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok: break
                total_frames += 1
                if analysis.get(frame): detected_frames += 1
        finally:
            cap.release()
        try:
            ratio = require_face_swap_coverage(total_frames, detected_frames)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {'valid': True, 'frames_processed': total_frames, 'face_detected_frames': detected_frames,
                'face_detected_ratio': round(ratio, 4)}
    except HTTPException: raise
    except Exception as exc: raise HTTPException(status_code=500, detail=f'Face validation failed: {exc}') from exc
    finally:
        shutil.rmtree(temp, ignore_errors=True)
