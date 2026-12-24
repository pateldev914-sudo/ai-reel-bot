"""Schema-discovered adapters for the optional Hugging Face Gradio stages."""
from __future__ import annotations

import logging
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("ai_reel_bot.hf")

DEFAULT_OUTFIT_SPACE_ID = "yanze/PuLID-FLUX"
DEFAULT_MOTION_SPACE_IDS = (
    "Cesimbingol54/wan-animate-demo",
    "UBandant/Wan_Animate_2_motion_transfer_V2V",
    "ez1232/motion-transfer",
)
DEFAULT_MOTION_SPACE_ID = ",".join(DEFAULT_MOTION_SPACE_IDS)
DEFAULT_FACE_SPACE_ID = ""

# Verified against the public Space source/API on 2026-12-12:
# PuLID-FLUX uses bare @spaces.GPU (60s default), ez1232's Wan Animate 2
# wrappers reserve up to 150s; ez1232 defaults to 120s at large size, and the
# face Space is CPU Basic. This lists per-request reservations, not total retry cost.
# These are maximum reservations, not measured inference times.
DEFAULT_STAGE_GPU_RESERVATION_SECONDS = {"outfit": 60, "motion": 150, "face": 0}
MAX_DEFAULT_GPU_RESERVATION_SECONDS = 210

OUTFIT_PROMPTS = (
    "Photorealistic full-body portrait of the same adult Indian woman, wearing a refined pastel silk saree with tasteful jewelry, in a sunlit heritage courtyard, natural editorial fashion photography.",
    "Photorealistic full-body portrait of the same adult Indian woman, wearing a modern emerald green Indo-western outfit, in a bright contemporary cafe, soft daylight, realistic fashion editorial.",
    "Photorealistic full-body portrait of the same adult Indian woman, wearing a cream blazer and tailored trousers, in a minimal modern studio with warm neutral lighting, realistic fashion photography.",
    "Photorealistic full-body portrait of the same adult Indian woman, wearing a stylish denim streetwear look, on a clean urban pedestrian street at golden hour, natural realistic photography.",
    "Photorealistic full-body portrait of the same adult Indian woman, wearing a tasteful red anarkali suit, in a bright garden courtyard with soft greenery, realistic editorial photography.",
    "Photorealistic full-body portrait of the same adult Indian woman, wearing a chic black western evening outfit, in a softly lit modern loft, natural proportions and realistic fashion photography.",
    "Photorealistic full-body portrait of the same adult Indian woman, wearing a light blue kurta set with subtle embroidery, in a calm sunlit home interior, clean realistic photography.",
    "Photorealistic full-body portrait of the same adult Indian woman, wearing a contemporary white and gold festive outfit, in a bright elegant studio with a simple warm background, realistic editorial photography.",
)

OUTFIT_NEGATIVE_PROMPT = "child, underage, extra people, duplicate body, cropped feet, out of frame, deformed hands, extra fingers, extra limbs, distorted face, text, watermark, low quality, blurry"
MOTION_NEGATIVE_PROMPT = "original performer, original clothing, original background, extra people, duplicate body, deformed limbs, extra fingers, flicker, ghosting, blurry, low quality, watermark, text"


class HFPipelineError(RuntimeError):
    """A required motion or output stage could not produce a usable video."""


class HFSpaceQuotaError(HFPipelineError):
    """A Space request cannot run with the configured Hugging Face quota."""


def _is_space_quota_error(exc: Exception) -> bool:
    message = str(exc).casefold()
    return any(phrase in message for phrase in (
        "zerogpu quota",
        "zerogpu runs limit",
        "gpu duration",
        "gpu quota",
    ))


def _transient_space_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
    if status in {408, 425, 429, 500, 502, 503, 504}:
        return True
    message = str(exc).casefold()
    return bool(re.search(r"\b(?:408|425|429|500|502|503|504)\b", message)) or any(
        phrase in message for phrase in (
            "returned no ",
            "returned an empty ",
            "temporarily unavailable",
            "service unavailable",
            "try again",
            "timed out",
            "timeout",
        )
    )


def parse_hf_tokens(value: str | None) -> list[str]:
    """Parse HF_TOKEN as a comma/newline separated token list, preserving order."""
    if not value:
        return []
    return list(dict.fromkeys(token.strip() for token in re.split(r"[\r\n,]+", value) if token.strip()))


def _safe_space_error(exc: Exception, token: str) -> str:
    message = " ".join(str(exc).split())
    if token:
        message = message.replace(token, "<redacted>")
    return message[:1000] or type(exc).__name__


def _component(parameter: dict[str, Any]) -> str:
    return str(parameter.get("component") or "").casefold()


def _label(parameter: dict[str, Any]) -> str:
    return str(parameter.get("label") or parameter.get("parameter_name") or "").casefold()


def _is_video(parameter: dict[str, Any]) -> bool:
    component = _component(parameter)
    return component == "video" or (component in {"file", "filepath"} and "video" in _label(parameter))


def _is_image(parameter: dict[str, Any]) -> bool:
    if _is_video(parameter):
        return False
    component = _component(parameter)
    label = _label(parameter)
    has_image_label = any(
        word in label for word in ("image", "photo", "face", "character", "reference")
    )
    return component == "image" or (
        component in {"file", "filepath", "gallery"} and has_image_label
    )


def _is_prompt_field(parameter: dict[str, Any]) -> bool:
    label = _label(parameter)
    parameter_name = str(parameter.get("parameter_name") or "").casefold()
    return _component(parameter) in {"textbox", "text"} and (
        parameter_name in {"prompt", "positive_prompt", "motion_prompt"}
        or any(word in label for word in ("prompt", "identity", "background", "pose", "motion"))
    )


def _endpoints(api_info: dict[str, Any]) -> list[tuple[str | None, int | None, dict[str, Any]]]:
    endpoints: list[tuple[str | None, int | None, dict[str, Any]]] = []
    for name, schema in (api_info.get("named_endpoints") or {}).items():
        endpoints.append((str(name), None, schema))
    for index, schema in (api_info.get("unnamed_endpoints") or {}).items():
        try:
            numeric_index = int(index)
        except (TypeError, ValueError):
            continue
        endpoints.append((None, numeric_index, schema))
    return endpoints


def _choose_endpoint(api_info: dict[str, Any], stage: str) -> tuple[str | None, int | None, dict[str, Any]]:
    required = {"image"} if stage == "outfit" else {"image", "video"}
    candidates = []
    for name, index, schema in _endpoints(api_info):
        parameters = schema.get("parameters") or []
        has_image = any(_is_image(p) for p in parameters)
        has_video = any(_is_video(p) for p in parameters)
        has_prompt = any(_is_prompt_field(p) for p in parameters)
        if ("image" in required and not has_image) or ("video" in required and not has_video):
            continue
        if stage == "outfit" and not has_prompt:
            continue
        score = int(has_image) + int(has_video) + int(has_prompt)
        candidates.append((score, name is not None, name, index, schema))
    if not candidates:
        raise HFPipelineError(f"{stage} Space has no compatible image/video API endpoint.")
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, name, index, schema = candidates[0]
    return name, index, schema


def _default_value(parameter: dict[str, Any]) -> Any:
    label = _label(parameter)
    if "trim" in label or "seconds" in label:
        return 0
    if parameter.get("parameter_has_default") and parameter.get("parameter_default") is not None:
        return parameter["parameter_default"]
    component = _component(parameter)
    if component == "checkbox":
        return False
    if component in {"slider", "number"}:
        value = parameter.get("example_input")
        return value if isinstance(value, (int, float)) else 0
    if component in {"dropdown", "radio"}:
        return parameter.get("example_input")
    if "seed" in label:
        return "-1"
    if component in {"textbox", "text"}:
        return ""
    return None


def _build_arguments(schema: dict[str, Any], stage: str, *,
                     image_file: Any, video_file: Any = None,
                     positive_prompt: str = "", motion_prompt: str = "") -> list[Any]:
    args = []
    got_image = False
    got_video = False
    for parameter in schema.get("parameters") or []:
        label = _label(parameter)
        component = _component(parameter)
        if _is_video(parameter) and video_file is not None:
            args.append(video_file)
            got_video = True
        elif _is_image(parameter) and not got_image:
            if component == "gallery":
                # Wan Animate 2's public API accepts a Gallery of reference
                # images rather than a standalone Image component.
                args.append([{"image": image_file, "caption": None}])
            else:
                args.append(image_file)
            got_image = True
        elif component in {"textbox", "text"} and any(word in label for word in ("negative", "avoid")):
            args.append(OUTFIT_NEGATIVE_PROMPT if stage == "outfit" else MOTION_NEGATIVE_PROMPT)
        elif _is_prompt_field(parameter):
            if stage == "outfit":
                args.append(positive_prompt)
            elif str(parameter.get("parameter_name") or "").casefold() == "prompt":
                args.append(" ".join(text for text in (positive_prompt, motion_prompt) if text).strip())
            elif any(word in label for word in ("identity", "background", "positive")):
                args.append(positive_prompt)
            else:
                args.append(motion_prompt)
        elif stage == "motion" and "quality" in label and component in {"dropdown", "radio"}:
            choices = (parameter.get("type") or {}).get("enum") or []
            preferred = ("1080p", "1080", "HD", "720p", "720")
            args.append(next((choice for choice in preferred if choice in choices), _default_value(parameter)))
        else:
            default = _default_value(parameter)
            if default is None and not parameter.get("parameter_has_default", True):
                raise HFPipelineError(f"Unsupported required input in {stage} Space: {parameter.get('label', 'unnamed')}.")
            args.append(default)
    if not got_image or (stage != "outfit" and not got_video):
        raise HFPipelineError(f"{stage} Space schema did not map required image/video inputs.")
    return args


def _output_component_index(schema: dict[str, Any], kind: str) -> int:
    for index, output in enumerate(schema.get("returns") or []):
        component = str(output.get("component") or "").casefold()
        label = str(output.get("label") or "").casefold()
        if component == kind or kind in label:
            return index
    raise HFPipelineError(f"Space endpoint has no {kind} output.")


def _materialize_file(value: Any, kind: str, output_dir: Path, *, index: int) -> Path:
    from urllib.parse import urlparse
    import requests

    def find_candidate(item: Any, seen: set[int] | None = None) -> Any:
        seen = seen or set()
        if isinstance(item, (str, Path)):
            candidate = str(item)
            parsed = urlparse(candidate)
            if (parsed.scheme in {"http", "https"} and parsed.hostname) or Path(candidate).is_file():
                return item
            return None
        if isinstance(item, (tuple, list)):
            item_id = id(item)
            if item_id in seen:
                return None
            seen.add(item_id)
            for nested in item:
                candidate = find_candidate(nested, seen)
                if candidate is not None:
                    return candidate
            return None
        if isinstance(item, dict):
            item_id = id(item)
            if item_id in seen:
                return None
            seen.add(item_id)
            for key in ("path", "url", "file", "video", "image", "data", "value", "output"):
                if key in item:
                    candidate = find_candidate(item[key], seen)
                    if candidate is not None:
                        return candidate
            for nested in item.values():
                candidate = find_candidate(nested, seen)
                if candidate is not None:
                    return candidate
        return None

    value = find_candidate(value)
    if value is None:
        raise HFPipelineError(f"Space returned no {kind} path.")
    if not isinstance(value, (str, Path)):
        raise HFPipelineError(f"Space returned an unsupported {kind} output.")
    candidate_path = Path(str(value))
    if candidate_path.is_file():
        return candidate_path
    url = str(value)
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HFPipelineError(f"Space returned an unreadable {kind} file.")
    extension = ".mp4" if kind == "video" else ".png"
    destination = output_dir / f"stage-{index}{extension}"
    with requests.get(url, stream=True, timeout=(20, 300), allow_redirects=True) as response:
        if response.url.startswith("https://") is False:
            raise HFPipelineError("Space output redirect was not HTTPS.")
        response.raise_for_status()
        with destination.open("wb") as target:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    target.write(chunk)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise HFPipelineError(f"Space returned an empty {kind} file.")
    return destination


def _run_space(space_id: str, stage: str, *, image_path: Path,
               video_path: Path | None, output_dir: Path, token: str,
               positive_prompt: str, motion_prompt: str,
               client_factory: Callable[..., Any] | None = None,
               file_handler: Callable[[str], Any] | None = None) -> Path:
    if client_factory is None or file_handler is None:
        from gradio_client import Client, handle_file
        client_factory = client_factory or (lambda sid, **kwargs: Client(sid, **kwargs))
        file_handler = file_handler or handle_file
    for attempt in range(3):
        client = None
        try:
            client = client_factory(space_id, hf_token=token or None, verbose=False)
            api_info = client.view_api(return_format="dict", print_info=False)
            api_name, fn_index, schema = _choose_endpoint(api_info, stage)
            image_arg = file_handler(str(image_path))
            video_arg = file_handler(str(video_path)) if video_path is not None else None
            args = _build_arguments(schema, stage, image_file=image_arg, video_file=video_arg,
                                    positive_prompt=positive_prompt, motion_prompt=motion_prompt)
            predict_kwargs = {"api_name": api_name} if api_name is not None else {"fn_index": fn_index}
            result = client.predict(*args, **predict_kwargs)
            if isinstance(result, (tuple, list)):
                for output in result:
                    if isinstance(output, str) and "Traceback (most recent call last)" in output:
                        traceback_tail = "\n".join(output.replace("```", "").strip().splitlines()[-12:])
                        raise HFPipelineError(
                            f"Hugging Face {stage} Space {space_id} runtime traceback: "
                            f"{_safe_space_error(RuntimeError(traceback_tail), token)}"
                        )
            output_index = _output_component_index(schema, "video" if stage != "outfit" else "image")
            if isinstance(result, (tuple, list)):
                candidates = []
                if output_index < len(result):
                    candidates.append(result[output_index])
                candidates.append(result)
            else:
                candidates = [result]

            materialize_errors = []
            kind = "video" if stage != "outfit" else "image"
            for candidate_index, candidate in enumerate(candidates):
                try:
                    return _materialize_file(
                        candidate, kind, output_dir,
                        index={"outfit": 0, "motion": 1, "face": 2}[stage],
                    )
                except HFPipelineError as exc:
                    materialize_errors.append(exc)
                    if candidate_index == len(candidates) - 1:
                        break
            raise HFPipelineError(
                f"{stage} Space returned no usable {kind} path: "
                + "; ".join(str(exc) for exc in materialize_errors)
            )
        except Exception as exc:
            if _is_space_quota_error(exc):
                # A quota failure at any stage must reach the caller so it can
                # restart the pipeline with the next configured HF credential.
                raise HFSpaceQuotaError(
                    f"Hugging Face {stage} Space {space_id} has insufficient ZeroGPU quota: "
                    f"{_safe_space_error(exc, token)}"
                ) from exc
            if attempt >= 2 or not _transient_space_error(exc):
                raise HFPipelineError(
                    f"Hugging Face {stage} Space {space_id} failed: {_safe_space_error(exc, token)}"
                ) from exc
            delay = (2, 5)[attempt]
            log.warning("HF %s Space %s transient error on attempt %d/3; retrying in %ds: %s",
                        stage, space_id, attempt + 1, delay, _safe_space_error(exc, token))
            time.sleep(delay)
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()


def run_space_pipeline(video_path: Path, face_path: Path, *,
                       outfit_space_id: str, motion_space_id: str, face_space_id: str,
                       token: str = "", local_cpu_fallback: Callable[[Path, Path], Path],
                       output_validator: Callable[[Path], Path] | None = None,
                       client_factory: Callable[..., Any] | None = None,
                       file_handler: Callable[[str], Any] | None = None,
                       output_dir: Path | None = None,
                       skip_heavy_stages: bool = False) -> tuple[Path, bool]:
    """Run outfit -> full-body motion -> face lock; fail closed if motion fails.

    Returns (final video path, local fallback used). A failed motion stage never
    returns the source clip, because that would preserve the source creator's body.
    """
    output_dir = output_dir or video_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    prompts = OUTFIT_PROMPTS
    import random
    outfit_prompt = random.choice(prompts)
    outfit_path = face_path
    if skip_heavy_stages:
        # The free runner's ZeroGPU allowance cannot reliably cover the default
        # outfit + full-body motion reservations. Apply face replacement directly
        # to the source and retain the mandatory local quality-gated fallback.
        log.info("Skipping outfit and motion Spaces in quota-safe automatic mode; using face replacement only.")
        motion_path = video_path
    elif outfit_space_id:
        try:
            outfit_path = _run_space(
                outfit_space_id, "outfit", image_path=face_path, video_path=None,
                output_dir=output_dir, token=token, positive_prompt=outfit_prompt,
                motion_prompt="", client_factory=client_factory, file_handler=file_handler,
            )
        except Exception as exc:
            if isinstance(exc, HFSpaceQuotaError):
                raise
            log.warning("HF outfit stage unavailable; using the base identity image: %s", exc)
            outfit_path = face_path
    else:
        log.warning("HF outfit Space ID is unset; using the base identity image.")

    positive_motion = "Full-body photorealistic adult woman matching the reference character identity, wearing a fresh stylish outfit in a new clean background. Replace the driving performer's clothing, body appearance, and background; preserve the reference character identity."
    pose_prompt = "Recreate the driving video's dance poses, body motion, timing, and framing smoothly for the reference character."
    if skip_heavy_stages:
        motion_path = video_path
    elif not motion_space_id:
        raise HFPipelineError("HF motion Space ID is required; refusing to publish the source creator's body/background.")
    if not skip_heavy_stages:
        motion_spaces = list(dict.fromkeys(
            space_id.strip() for space_id in re.split(r"[\r\n,]+", motion_space_id or "")
            if space_id.strip()
        ))
        if not motion_spaces:
            raise HFPipelineError("HF motion Space ID is required; refusing to publish the source creator's body/background.")
        motion_path = None
        motion_failures: list[str] = []
        for index, candidate_space in enumerate(motion_spaces, start=1):
            try:
                motion_path = _run_space(
                    candidate_space, "motion", image_path=outfit_path, video_path=video_path,
                    output_dir=output_dir, token=token, positive_prompt=positive_motion,
                    motion_prompt=pose_prompt, client_factory=client_factory, file_handler=file_handler,
                )
                log.info("HF motion transfer succeeded using Space %s (%d/%d).",
                         candidate_space, index, len(motion_spaces))
                break
            except HFSpaceQuotaError:
                # Quota is charged to the identity token, not the Space; rotate tokens
                # in main.py rather than repeating this list with the same credential.
                raise
            except Exception as exc:
                message = _safe_space_error(exc, token)
                motion_failures.append(f"{candidate_space}: {message}")
                if index < len(motion_spaces):
                    log.warning("HF motion Space %s failed; trying fallback %s/%s: %s",
                                candidate_space, index + 1, len(motion_spaces), message)
        if motion_path is None:
            summary = " | ".join(motion_failures)
            raise HFPipelineError(
                "All configured full-body motion Spaces failed; refusing to publish any unswapped/source-body video. "
                + summary
            )

    if face_space_id:
        try:
            face_path_out = _run_space(
                face_space_id, "face", image_path=face_path, video_path=motion_path,
                output_dir=output_dir, token=token, positive_prompt="", motion_prompt="",
                client_factory=client_factory, file_handler=file_handler,
            )
            if output_validator is not None:
                face_path_out = output_validator(face_path_out)
            return face_path_out, False
        except Exception as exc:
            if isinstance(exc, HFSpaceQuotaError) and not skip_heavy_stages:
                raise
            log.warning("HF face-lock stage failed in %s; falling back to local CPU InsightFace: %s",
                        face_space_id, exc)
    else:
        log.warning("HF face Space ID is unset; falling back to local CPU InsightFace.")
    try:
        fallback_path = local_cpu_fallback(motion_path, face_path)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}".strip()[:500]
        raise HFPipelineError(
            f"HF face stage and local CPU face-swap fallback both failed: {reason}"
        ) from exc
    fallback_path = Path(fallback_path)
    if not fallback_path.is_file() or fallback_path.stat().st_size == 0:
        raise HFPipelineError("Local CPU face-swap fallback returned no output video.")
    return fallback_path, True


def copy_final_video(source_path: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source_path.resolve() != destination.resolve():
        shutil.copy2(source_path, destination)
    return destination


def _has_audio(path: Path) -> bool:
    import subprocess
    import imageio_ffmpeg
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(path)],
                            capture_output=True, text=True, timeout=60)
    return "Audio:" in (result.stderr or "")


def _duration(path: Path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise HFPipelineError("Could not decode a generated video output.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or frames <= 0:
            raise HFPipelineError("Generated video has no measurable duration.")
        return frames / fps
    finally:
        cap.release()


def mux_original_audio(video_path: Path, source_path: Path, *, output_dir: Path) -> Path:
    """Mux the source Reel's audio and reject shortened/empty generated videos."""
    import subprocess
    import imageio_ffmpeg
    output_dir.mkdir(parents=True, exist_ok=True)
    source_duration = _duration(source_path)
    output_duration = _duration(video_path)
    if abs(output_duration - source_duration) > max(0.5, source_duration * 0.02):
        raise HFPipelineError(
            f"Generated video duration ({output_duration:.2f}s) does not preserve the source Reel ({source_duration:.2f}s)."
        )
    source_has_audio = _has_audio(source_path)
    destination = output_dir / "face-locked-with-original-audio.mp4"
    destination.unlink(missing_ok=True)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
               "-i", str(video_path), "-i", str(source_path), "-map", "0:v:0", "-map", "1:a:0?",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-t", f"{source_duration:.6f}",
               "-movflags", "+faststart", str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    if result.returncode or not destination.is_file() or not destination.stat().st_size:
        destination.unlink(missing_ok=True)
        raise HFPipelineError("Could not mux the original Reel audio onto the generated video.")
    if source_has_audio and not _has_audio(destination):
        destination.unlink(missing_ok=True)
        raise HFPipelineError("The source Reel audio track was not preserved.")
    return destination
