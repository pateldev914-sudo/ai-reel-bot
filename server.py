from __future__ import annotations
import hashlib, ipaddress, os, shutil, socket, subprocess, tempfile, threading, time, zipfile
from pathlib import Path
from urllib.parse import urlparse
import cv2, imageio_ffmpeg, insightface, requests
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
MAX_VIDEO_BYTES, MAX_IMAGE_BYTES, MAX_SECONDS, MAX_LONG_EDGE = 400*1024**2, 30*1024**2, 90, 960
lock, face_app, swapper = threading.Lock(), None, None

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

def load_models():
    global face_app, swapper
    if face_app is None:
        ensure_models()
        face_app = FaceAnalysis(name='buffalo_l', root=str(BASE), providers=['CPUExecutionProvider'])
        face_app.prepare(ctx_id=-1, det_size=(320, 320))
        swapper = insightface.model_zoo.get_model(str(SWAPPER_FILE), providers=['CPUExecutionProvider'])
    return face_app, swapper

def _has_audio_stream(path):
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-i', str(path)],
                            capture_output=True, text=True, timeout=60)
    return 'Audio:' in (result.stderr or '')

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
    if max(width, height) > MAX_LONG_EDGE:
        scale = MAX_LONG_EDGE/max(width, height)
        width, height = round(width*scale/2)*2, round(height*scale/2)*2
    width, height = max(2, width), max(2, height)
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened(): cap.release(); raise RuntimeError('Could not create intermediate MP4.')
    total_frames = 0
    swapped_frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            if total_frames/fps >= MAX_SECONDS: raise ValueError('Source exceeds 90 seconds; no trimming was performed.')
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frame_swapped = False
            for target_face in analysis.get(frame) or []:
                swapped_frame = model.get(frame, target_face, source_face, paste_back=True)
                if swapped_frame is not None:
                    frame = swapped_frame
                    frame_swapped = True
            if frame_swapped: swapped_frames += 1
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
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-hide_banner', '-loglevel', 'error', '-i', str(silent), '-i', str(audio_source),
           '-map', '0:v:0', '-map', '1:a?', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p',
           '-c:a', 'aac', '-b:a', '128k', '-t', f'{duration:.6f}', '-movflags', '+faststart', str(final)]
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

def _run_swap_files(video: Path, image: Path, temp: Path, public_base_url: str,
                    caption: str, audio_source: Path | None = None):
    parsed = urlparse(public_base_url)
    if parsed.scheme != 'https' or not parsed.hostname:
        raise HTTPException(status_code=422, detail='public_base_url must be HTTPS.')
    output = STATIC/'output.mp4'
    output.unlink(missing_ok=True)
    duration, frames, swapped_frames, has_audio = swap_video(
        video, image, temp/'swapped_silent.mp4', output, audio_source=audio_source or video
    )
    return {'output': f'{public_base_url.rstrip("/")}/static/output.mp4', 'caption': caption,
            'duration_seconds': round(duration, 3), 'frames_processed': frames,
            'swapped_frames': swapped_frames, 'swapped_ratio': round(swapped_frames/max(frames, 1), 4),
            'audio_muxed': has_audio}

@app.post('/swap-files')
def swap_files(video_file: UploadFile = File(...), image_file: UploadFile = File(...),
               original_audio_file: UploadFile | None = File(default=None),
               public_base_url: str = Form(...), caption: str = Form(default=''),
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
        return _run_swap_files(video, image, temp, public_base_url, caption, audio_source)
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
