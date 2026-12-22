from __future__ import annotations
import hashlib, ipaddress, os, shutil, socket, subprocess, tempfile, threading, time, zipfile
from pathlib import Path
from urllib.parse import urlparse
import cv2, imageio_ffmpeg, insightface, numpy as np, requests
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
MAX_VIDEO_BYTES, MAX_IMAGE_BYTES, MAX_SECONDS, MAX_LONG_EDGE = 400*1024**2, 30*1024**2, 90, 1920
lock, face_app, swapper, restorer = threading.Lock(), None, None, None

class SwapRequest(BaseModel):
    video_url: HttpUrl
    image_url: HttpUrl
    public_base_url: HttpUrl
    caption: str = ''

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

def load_models():
    global face_app, swapper, restorer
    if face_app is None:
        ensure_models()
        face_app = FaceAnalysis(name='buffalo_l', root=str(BASE), providers=['CPUExecutionProvider'])
        face_app.prepare(ctx_id=-1, det_size=(640, 640))
        swapper = insightface.model_zoo.get_model(str(SWAPPER_FILE), providers=['CPUExecutionProvider'])
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        restorer = ort.InferenceSession(str(RESTORE_FILE), sess_options=options, providers=['CPUExecutionProvider'])
    return face_app, swapper

def _has_audio_stream(path):
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-i', str(path)],
                            capture_output=True, text=True, timeout=60)
    return 'Audio:' in (result.stderr or '')

def _face_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2-x1) * max(0.0, y2-y1)
    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return intersection / max(area_a + area_b - intersection, 1.0)

def _smooth_face_keypoints(face, previous_tracks, used_tracks=None, alpha=0.25):
    """EMA-smooth keypoints only when a nearby track plausibly represents the same face."""
    used_tracks = used_tracks if used_tracks is not None else set()
    bbox = np.asarray(face.bbox, dtype=np.float32)
    keypoints = np.asarray(face.kps, dtype=np.float32)
    candidates = []
    for index, previous in enumerate(previous_tracks):
        if index in used_tracks:
            continue
        old_box = np.asarray(previous['bbox'], dtype=np.float32)
        old_center = (old_box[:2] + old_box[2:]) / 2
        center = (bbox[:2] + bbox[2:]) / 2
        diagonal = max(float(np.linalg.norm(bbox[2:] - bbox[:2])), 1.0)
        center_distance = float(np.linalg.norm(center - old_center)) / diagonal
        old_size = np.maximum(old_box[2:] - old_box[:2], 1)
        size = np.maximum(bbox[2:] - bbox[:2], 1)
        area_ratio = float(np.prod(old_size) / np.prod(size))
        overlap = _face_iou(bbox, old_box)
        if (overlap >= 0.15 or center_distance <= 0.20) and 0.5 <= area_ratio <= 2.0:
            candidates.append((overlap - center_distance * 0.1, index, previous, center_distance))
    if candidates:
        _, index, previous, velocity = max(candidates, key=lambda item: item[0])
        old_points = np.asarray(previous['kps'], dtype=np.float32)
        if old_points.shape == keypoints.shape:
            if velocity <= 0.08:
                face.kps = alpha * old_points + (1.0 - alpha) * keypoints
            used_tracks.add(index)
            keypoints = np.asarray(face.kps, dtype=np.float32)
    return {'bbox': bbox.copy(), 'kps': keypoints.copy()}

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
    mask = cv2.GaussianBlur(ellipse.astype(np.uint8)*255, (0, 0), max(1.0, min(rw, rh)*0.035)).astype(np.float32)[:, :, None] / 255.0
    result[y1:y2, x1:x2] = (corrected_bgr.astype(np.float32)*mask + swap_roi.astype(np.float32)*(1-mask)).astype(np.uint8)
    return result

# FFHQ five-point alignment template, in normalized crop coordinates.
FFHQ_512 = np.array([[.37691676, .46864664], [.62285697, .46912813],
                     [.50123859, .61331904], [.39308822, .72541100],
                     [.61150205, .72490465]], dtype=np.float32) * 512

def _restore_face(frame, face, session):
    """Restore a five-point aligned swapped crop, then feather it into the frame."""
    points = np.asarray(face.kps, dtype=np.float32)
    if points.shape != (5, 2):
        return frame
    matrix, _ = cv2.estimateAffinePartial2D(points, FFHQ_512, method=cv2.LMEDS)
    if matrix is None:
        return frame
    crop = cv2.warpAffine(frame, matrix, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    tensor = ((crop[:, :, ::-1].astype(np.float32) / 127.5) - 1).transpose(2, 0, 1)[None].copy()
    inputs = {}
    for spec in session.get_inputs():
        if spec.name == 'input':
            inputs[spec.name] = tensor
        elif spec.name == 'weight':
            dtype = np.float64 if spec.type == 'tensor(double)' else np.float32
            inputs[spec.name] = np.array([0.7], dtype=dtype)
        else:
            raise RuntimeError(f'Unsupported GFPGAN input: {spec.name}')
    output = np.asarray(session.run(None, inputs)[0])[0]
    if output.shape != (3, 512, 512) or not np.isfinite(output).all():
        raise RuntimeError('Invalid GFPGAN output tensor.')
    restored = np.clip((output.transpose(1, 2, 0)[:, :, ::-1] + 1) * 127.5, 0, 255).astype(np.uint8)
    yy, xx = np.ogrid[:512, :512]
    mask = ((((xx - 256) / 165) ** 2 + ((yy - 307) / 199) ** 2) <= 1).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), 12)
    inverse = cv2.invertAffineTransform(matrix)
    size = (frame.shape[1], frame.shape[0])
    alpha = cv2.warpAffine(mask, inverse, size, flags=cv2.INTER_LINEAR)[:, :, None] * 0.75
    patch = cv2.warpAffine(restored, inverse, size, flags=cv2.INTER_LINEAR)
    return np.clip(frame.astype(np.float32) * (1-alpha) + patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

def _face_contour_mask(face, shape):
    """Build a frame-sized inner-face mask from detected landmarks."""
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    landmarks = getattr(face, 'landmark_2d_106', None)
    points = np.asarray(landmarks, dtype=np.float32) if landmarks is not None else np.empty((0, 2))
    if points.shape == (106, 2) and np.isfinite(points).all():
        hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
        # Inset the hull slightly to avoid sampling beyond the visible jaw.
        center = hull.mean(axis=0)
        hull = center + (hull - center) * 0.97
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

def _protect_face_blend(original, swapped, face):
    """Protect likely foreground occlusions and blend within the facial contour."""
    mask = _face_contour_mask(face, original.shape)
    x, y, w, h = cv2.boundingRect(mask)
    if w < 4 or h < 4:
        return original
    # Restrict all filtering and cloning to a padded region.
    pad = max(4, round(min(w, h)*0.06))
    height, width = original.shape[:2]
    left, top = max(0, x-pad), max(0, y-pad)
    right, bottom = min(width, x+w+pad), min(height, y+h+pad)
    target = original[top:bottom, left:right]
    patch = swapped[top:bottom, left:right]
    contour = mask[top:bottom, left:right].copy()
    ycc = cv2.cvtColor(target, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(target, cv2.COLOR_BGR2HSV)
    skin = ((ycc[:, :, 0] > 20) & (ycc[:, :, 1] >= 125) & (ycc[:, :, 1] <= 190)
            & (ycc[:, :, 2] >= 65) & (ycc[:, :, 2] <= 145)
            & (hsv[:, :, 1] < 220))
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    # Preserve facial features so eyes and lips are not mistaken for occlusions.
    features = np.zeros(contour.shape, dtype=np.uint8)
    kps = np.asarray(getattr(face, 'kps', []), dtype=np.float32)
    if kps.shape == (5, 2) and np.isfinite(kps).all():
        radius = max(2, round(min(w, h)*0.09))
        for px, py in kps:
            cv2.circle(features, (round(float(px-left)), round(float(py-top))), radius, 255, -1)
    edges = (gradient > 85) & (features == 0)
    barriers = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # Non-skin pixels and strong edges retain the original foreground.
    allowed = (skin | (features > 0)) & ~barriers
    protection = cv2.GaussianBlur(allowed.astype(np.float32), (0, 0), 0.8)
    contour = np.clip(contour.astype(np.float32) * protection, 0, 255).astype(np.uint8)
    if cv2.countNonZero(contour) < 8:
        return original
    feather = cv2.GaussianBlur(contour.astype(np.float32)/255, (0, 0), max(1., min(w, h)*0.015))[:, :, None]
    blended = np.clip(target.astype(np.float32)*(1-feather) + patch.astype(np.float32)*feather, 0, 255).astype(np.uint8)
    # OpenCV requires a complete mask bounding box inside the destination.
    bx, by, bw, bh = cv2.boundingRect(contour)
    cx, cy = bx + bw//2, by + bh//2
    safe = (bx > 0 and by > 0 and bx+bw < target.shape[1] and by+bh < target.shape[0])
    if safe:
        try:
            cloned = cv2.seamlessClone(patch, target, contour, (cx, cy), cv2.NORMAL_CLONE)
            # Keep the protected foreground and a soft outer boundary intact.
            blended = np.clip(target.astype(np.float32)*(1-feather) + cloned.astype(np.float32)*feather, 0, 255).astype(np.uint8)
        except cv2.error:
            pass
    result = original.copy()
    result[top:bottom, left:right] = blended
    return result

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


def swap_video(source, image_file, silent, final, audio_source=None):
    audio_source = audio_source or source
    final.unlink(missing_ok=True)
    image = cv2.imread(str(image_file))
    if image is None: raise ValueError('Character image could not be decoded.')
    analysis, model = load_models()
    refs = analysis.get(image)
    if not refs: raise ValueError('No face found in the character image.')
    source_face = max(refs, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise ValueError('Source video could not be decoded.')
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
            frame_swapped = False
            next_tracks = []
            used_tracks = set()
            for target_face in analysis.get(frame) or []:
                next_tracks.append(_smooth_face_keypoints(target_face, previous_tracks, used_tracks))
                swapped_frame = model.get(frame, target_face, source_face, paste_back=True)
                if swapped_frame is not None:
                    restored_frame = _restore_face(swapped_frame, target_face, restorer)
                    matched = _match_face_skin_tone(frame, restored_frame, target_face)
                    frame = _protect_face_blend(frame, matched, target_face)
                    frame_swapped = True
            previous_tracks = next_tracks
            if frame_swapped: swapped_frames += 1
            frame = _polish_frame(frame)
            writer.write(frame); total_frames += 1
    finally:
        cap.release(); writer.release()
    try:
        require_face_swap_coverage(total_frames, swapped_frames)
    except ValueError:
        silent.unlink(missing_ok=True); final.unlink(missing_ok=True)
        raise
    duration = total_frames/fps
    source_has_audio = _has_audio_stream(audio_source)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-hide_banner', '-loglevel', 'error',
           '-i', str(silent), '-ss', f'{audio_offset:.6f}', '-i', str(audio_source),
           '-map', '0:v:0', '-map', '1:a?', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '192k', '-ac', '2', '-af', 'aresample=async=1:first_pts=0',
           '-t', f'{duration:.6f}', '-movflags', '+faststart', str(final)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode or not final.exists() or not final.stat().st_size:
        final.unlink(missing_ok=True)
        raise RuntimeError('Audio/video mux failed: '+result.stderr[-2000:])
    final_has_audio = _has_audio_stream(final)
    if source_has_audio and not final_has_audio:
        final.unlink(missing_ok=True)
        raise RuntimeError('Original audio track could not be preserved in the swapped MP4.')
    return duration, total_frames, swapped_frames, source_has_audio and final_has_audio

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
        duration, frames, swapped_frames, has_audio = swap_video(video, image, temp/'swapped_silent.mp4', output)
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
                    caption: str, audio_source: Path | None = None):
    output = STATIC/'output.mp4'
    output.unlink(missing_ok=True)
    duration, frames, swapped_frames, has_audio = swap_video(
        video, image, temp/'swapped_silent.mp4', output, audio_source=audio_source or video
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
               caption: str = Form(default=''),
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
        return _run_swap_files(video, image, temp, caption, audio_source)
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
