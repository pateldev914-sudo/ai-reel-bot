import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import hf_pipeline


def file_input(component, label):
    return {"label": label, "component": component, "parameter_has_default": False,
            "parameter_default": None, "example_input": {"path": "sample"}}


def text_input(label, default=""):
    return {"label": label, "component": "Textbox", "parameter_has_default": True,
            "parameter_default": default, "example_input": "Hello!!"}


OUTFIT_API = {"named_endpoints": {"/generated-latest": {"parameters": [
    text_input("Prompt"), file_input("Image", "ID Image"),
    {"label": "Seed", "component": "Textbox", "parameter_has_default": True,
     "parameter_default": -1},
], "returns": [{"label": "Generated portrait", "component": "Image"}]}}, "unnamed_endpoints": {}}
MOTION_API = {"named_endpoints": {"/transfer-motion-v2": {"parameters": [
    file_input("Image", "Reference Character Image"),
    file_input("Video", "Driving Motion Video"),
    text_input("Identity & Background Positive Prompt"),
    text_input("Motion/Pose Prompt"), text_input("Negative Prompt"),
    {"label": "Resolution", "component": "Radio", "parameter_has_default": True,
     "parameter_default": "360p", "example_input": "480p"},
], "returns": [{"label": "Generated Motion", "component": "Video"}]}}, "unnamed_endpoints": {}}
WAN_MOTION_API = {"named_endpoints": {"/run": {"parameters": [
    file_input("Video", "Reference video") | {"parameter_name": "driving"},
    {"label": "Characters", "parameter_name": "references", "component": "Gallery",
     "parameter_has_default": True, "parameter_default": [],
     "example_input": [{"image": {"path": "sample.png", "meta": {"_type": "gradio.FileData"}}}]},
    {"label": "Describe your new scene", "parameter_name": "prompt", "component": "Textbox",
     "parameter_has_default": False, "parameter_default": None, "example_input": "Hello!!"},
    {"label": "⚙ Quality", "parameter_name": "quality", "component": "Dropdown",
     "parameter_has_default": True, "parameter_default": "720p",
     "type": {"enum": ["480p", "720p", "1080p"]}, "example_input": "480p"},
], "returns": [{"label": "value_18", "component": "Video"},
               {"label": "status", "component": "Textbox"}]}}, "unnamed_endpoints": {}}
CESIMBINGOL_MOTION_API = {"named_endpoints": {"/character_animate": {"parameters": [
    file_input("Video", "Driving Video (motion source)") | {"parameter_name": "reference_video"},
    file_input("Image", "Character Image") | {"parameter_name": "character_image"},
    text_input("Prompt") | {"parameter_name": "prompt"},
    {"label": "Inference Steps", "parameter_name": "steps", "component": "Slider",
     "parameter_has_default": True, "parameter_default": 20, "example_input": 20},
    {"label": "Height", "parameter_name": "height", "component": "Slider",
     "parameter_has_default": True, "parameter_default": 640, "example_input": 640},
    {"label": "Width", "parameter_name": "width", "component": "Slider",
     "parameter_has_default": True, "parameter_default": 448, "example_input": 448},
], "returns": [{"label": "Generated Animation", "component": "Video"}]}}, "unnamed_endpoints": {}}
UBANDANT_MOTION_API = {"named_endpoints": {"/process_video": {"parameters": [
    file_input("Image", "1. Reference Character Image") | {"parameter_name": "image"},
    file_input("Video", "2. Driving Motion Video") | {"parameter_name": "video"},
    text_input("Identity & Background (Positive Prompt)") | {"parameter_name": "pos_prompt_val"},
    text_input("Motion/Pose (Pose Prompt)") | {"parameter_name": "pose_prompt_val"},
    text_input("Negative Prompt") | {"parameter_name": "neg_prompt_val"},
    {"label": "Processing Resolution", "parameter_name": "res_choice", "component": "Radio",
     "parameter_has_default": True, "parameter_default": "480p", "example_input": "480p"},
], "returns": [{"label": "Generated Motion", "component": "Video"}]}}, "unnamed_endpoints": {}}
FACE_API = {"named_endpoints": {"/replace-person": {"parameters": [
    file_input("Image", "Source Face Photo"),
    file_input("Video", "Upload Video File"),
    {"label": "Trim seconds (0 means full video)", "component": "Slider",
     "parameter_has_default": True, "parameter_default": 10, "example_input": 0},
], "returns": [{"label": "Output Video", "component": "Video"},
               {"label": "Status", "component": "Textbox"}]}}, "unnamed_endpoints": {}}


class FakeClient:
    def __init__(self, api, output, calls, fail=False):
        self.api, self.output, self.calls, self.fail = api, output, calls, fail

    def view_api(self, **kwargs):
        return self.api

    def predict(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.fail:
            raise RuntimeError("quota or Space error")
        return self.output


class HFStageTests(unittest.TestCase):
    def test_quota_safe_mode_skips_outfit_and_motion_and_face_replaces_source(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, _outfit, _motion, face = self._make_files(temp)
            calls = []

            def factory(space_id, **_kwargs):
                calls.append(space_id)
                return FakeClient(FACE_API, (str(face), "done"), [])

            final, fallback = hf_pipeline.run_space_pipeline(
                source, identity, outfit_space_id="heavy-outfit", motion_space_id="heavy-motion",
                face_space_id="face-only", local_cpu_fallback=lambda *_: self.fail("unexpected CPU fallback"),
                client_factory=factory, file_handler=lambda path: path, output_dir=Path(temp),
                skip_heavy_stages=True,
            )
            self.assertEqual(calls, ["face-only"])
            self.assertEqual(final, face)
            self.assertFalse(fallback)

    def test_quota_safe_mode_falls_back_to_local_cpu_when_face_space_has_quota_error(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, _outfit, _motion, face = self._make_files(temp)
            fallback_calls = []

            def factory(_space_id, **_kwargs):
                raise hf_pipeline.HFSpaceQuotaError("face quota exhausted")

            def local_fallback(video, _identity):
                fallback_calls.append(video)
                return face

            final, fallback = hf_pipeline.run_space_pipeline(
                source, identity, outfit_space_id="heavy-outfit", motion_space_id="heavy-motion",
                face_space_id="face-only", local_cpu_fallback=local_fallback,
                client_factory=factory, file_handler=lambda path: path, output_dir=Path(temp),
                skip_heavy_stages=True,
            )
            self.assertEqual(fallback_calls, [source])
            self.assertEqual(final, face)
            self.assertTrue(fallback)

    def test_quota_safe_mode_uses_local_worker_directly_when_face_space_unset(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, _outfit, _motion, face = self._make_files(temp)
            fallback_calls = []

            def local_fallback(video, image):
                fallback_calls.append((video, image))
                return face

            final, fallback = hf_pipeline.run_space_pipeline(
                source, identity, outfit_space_id="", motion_space_id="", face_space_id="",
                local_cpu_fallback=local_fallback,
                client_factory=lambda *_args, **_kwargs: self.fail("remote HF Space must not be used"),
                output_dir=Path(temp), skip_heavy_stages=True,
            )

            self.assertEqual(fallback_calls, [(source, identity)])
            self.assertEqual(final, face)
            self.assertTrue(fallback)

    def test_verified_defaults_stay_within_free_gpu_reservation_budget(self):
        self.assertEqual(hf_pipeline.DEFAULT_MOTION_SPACE_IDS, (
            "Cesimbingol54/wan-animate-demo",
            "UBandant/Wan_Animate_2_motion_transfer_V2V",
            "ez1232/motion-transfer",
        ))
        self.assertEqual(hf_pipeline.DEFAULT_MOTION_SPACE_ID, ",".join(hf_pipeline.DEFAULT_MOTION_SPACE_IDS))
        self.assertEqual(hf_pipeline.DEFAULT_STAGE_GPU_RESERVATION_SECONDS,
                         {"outfit": 60, "motion": 150, "face": 0})
        self.assertLessEqual(sum(hf_pipeline.DEFAULT_STAGE_GPU_RESERVATION_SECONDS.values()),
                             hf_pipeline.MAX_DEFAULT_GPU_RESERVATION_SECONDS)

    def test_verified_fallback_schemas_map_to_image_video_and_optional_inputs(self):
        image = {"path": "identity.png", "meta": {"_type": "gradio.FileData"}}
        video = {"path": "source.mp4", "meta": {"_type": "gradio.FileData"}}
        for schema_api, endpoint in ((CESIMBINGOL_MOTION_API, "/character_animate"),
                                     (UBANDANT_MOTION_API, "/process_video")):
            api_name, fn_index, schema = hf_pipeline._choose_endpoint(schema_api, "motion")
            self.assertEqual((api_name, fn_index), (endpoint, None))
            args = hf_pipeline._build_arguments(
                schema, "motion", image_file=image, video_file=video,
                positive_prompt="replace character", motion_prompt="follow source movement",
            )
            self.assertIs(args[0], video if schema["parameters"][0]["component"] == "Video" else image)
            self.assertIn(video, args)
            self.assertTrue(any(isinstance(value, str) and "follow source movement" in value for value in args))

    def test_motion_space_runtime_error_tries_ordered_fallback_without_source_video(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, _outfit, motion, _face = self._make_files(temp)
            calls = []

            def factory(space_id, **_kwargs):
                calls.append(space_id)
                if space_id == "broken-space":
                    raise RuntimeError("Space runtime failure")
                return FakeClient(MOTION_API, (str(motion),), [])

            final, used_fallback = hf_pipeline.run_space_pipeline(
                source, identity, outfit_space_id="", motion_space_id="broken-space,good-space",
                face_space_id="", local_cpu_fallback=lambda video, _image: video,
                client_factory=factory, file_handler=lambda path: path, output_dir=Path(temp),
            )
            self.assertEqual(calls, ["broken-space", "good-space"])
            self.assertEqual(final, motion)
            self.assertTrue(used_fallback)
            self.assertNotEqual(final, source)

    def test_wan_animate_schema_maps_gallery_prompt_and_low_quality(self):
        endpoint, fn_index, schema = hf_pipeline._choose_endpoint(WAN_MOTION_API, "motion")
        image = {"path": "identity.png", "meta": {"_type": "gradio.FileData"}}
        video = {"path": "source.mp4", "meta": {"_type": "gradio.FileData"}}
        args = hf_pipeline._build_arguments(
            schema, "motion", image_file=image, video_file=video,
            positive_prompt="new character and scene", motion_prompt="follow dance poses",
        )
        self.assertEqual((endpoint, fn_index), ("/run", None))
        self.assertEqual(args, [
            video,
            [{"image": image, "caption": None}],
            "new character and scene follow dance poses",
            "1080p",
        ])

    def _make_files(self, temp):
        base = Path(temp)
        source, identity = base / "source.mp4", base / "identity.png"
        outfit, motion, face = base / "outfit.png", base / "motion.mp4", base / "face.mp4"
        for path in (source, identity, outfit, motion, face):
            path.write_bytes(b"fixture")
        return source, identity, outfit, motion, face

    def test_discovers_endpoint_names_and_maps_inputs_by_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, outfit, motion, face = self._make_files(temp)
            calls = []
            apis = {"outfit": (OUTFIT_API, (str(outfit), "seed", [])),
                    "motion": (MOTION_API, (str(motion),)),
                    "face": (FACE_API, (str(face), "done"))}

            def factory(space_id, **_kwargs):
                stage = {"outfit-space": "outfit", "motion-space": "motion", "face-space": "face"}[space_id]
                api, output = apis[stage]
                client = FakeClient(api, output, calls)
                original_predict = client.predict

                def predict(*args, **kwargs):
                    result = original_predict(*args, **kwargs)
                    calls[-1] = (stage, calls[-1][0], calls[-1][1])
                    return result

                client.predict = predict
                return client

            final, fallback = hf_pipeline.run_space_pipeline(
                source, identity, outfit_space_id="outfit-space", motion_space_id="motion-space",
                face_space_id="face-space", local_cpu_fallback=lambda *_: self.fail("unexpected fallback"),
                client_factory=factory, file_handler=lambda path: path, output_dir=Path(temp),
            )
            self.assertEqual(final, face)
            self.assertFalse(fallback)
            self.assertEqual([call[0] for call in calls], ["outfit", "motion", "face"])
            self.assertEqual(calls[0][2], {"api_name": "/generated-latest"})
            self.assertEqual(calls[1][2], {"api_name": "/transfer-motion-v2"})
            self.assertEqual(calls[2][2], {"api_name": "/replace-person"})
            self.assertEqual(calls[2][1][2], 0)
            self.assertIn("adult Indian woman", calls[0][1][0])

    def test_default_gradio_client_uses_hf_token_keyword(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, _outfit, motion, _face = self._make_files(temp)
            client_args = []

            def client_factory(space_id, **kwargs):
                client_args.append((space_id, kwargs))
                return FakeClient(MOTION_API, str(motion), [])

            gradio_client = SimpleNamespace(
                Client=client_factory,
                handle_file=lambda path: path,
            )
            with patch.dict("sys.modules", {"gradio_client": gradio_client}):
                output = hf_pipeline._run_space(
                    "motion-space", "motion", image_path=identity, video_path=source,
                    output_dir=Path(temp), token="hf-test-token", positive_prompt="identity",
                    motion_prompt="pose",
                )
            self.assertEqual(output, motion)
            self.assertEqual(client_args, [
                ("motion-space", {"hf_token": "hf-test-token", "verbose": False}),
            ])

    def test_materializes_nested_gradio_file_data(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            motion = base / "motion.mp4"
            motion.write_bytes(b"fixture")
            nested = {
                "video": {
                    "path": str(motion),
                    "meta": {"_type": "gradio.FileData"},
                },
                "status": "done",
            }

            output = hf_pipeline._materialize_file(
                nested, "video", base, index=1,
            )
            self.assertEqual(output, motion)

    def test_status_text_is_not_treated_as_a_video_output(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(hf_pipeline.HFPipelineError, "no video path"):
                hf_pipeline._materialize_file(
                    {"status": "done", "video": None},
                    "video",
                    Path(temp),
                    index=1,
                )

    def test_tuple_output_falls_back_to_nested_video_when_status_output_is_first(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            motion = base / "motion.mp4"
            motion.write_bytes(b"fixture")
            calls = []

            class StatusThenVideoMotionClient(FakeClient):
                def predict(self, *args, **kwargs):
                    calls.append((args, kwargs))
                    return ("done", str(motion))

            output = hf_pipeline._run_space(
                "motion-space", "motion", image_path=base / "identity.png",
                video_path=base / "source.mp4", output_dir=base,
                token="", positive_prompt="identity", motion_prompt="pose",
                client_factory=lambda *_args, **_kwargs:
                    StatusThenVideoMotionClient(MOTION_API, None, []),
                file_handler=lambda path: path,
            )

            self.assertEqual(output, motion)

    def test_motion_traceback_is_exposed_instead_of_generic_no_video_path(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)

            class TracebackMotionClient(FakeClient):
                def predict(self, *args, **kwargs):
                    return (
                        None,
                        "```\nTraceback (most recent call last):\nRuntimeError: CUDA allocation failed\n```",
                    )

            with self.assertRaisesRegex(
                hf_pipeline.HFPipelineError,
                "runtime traceback.*CUDA allocation failed",
            ):
                hf_pipeline._run_space(
                    "motion-space", "motion", image_path=base / "identity.png",
                    video_path=base / "source.mp4", output_dir=base,
                    token="", positive_prompt="identity", motion_prompt="pose",
                    client_factory=lambda *_args, **_kwargs:
                        TracebackMotionClient(MOTION_API, None, []),
                    file_handler=lambda path: path,
                )

    def test_outfit_quota_propagates_for_token_failover(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, _outfit, motion, face = self._make_files(temp)
            stages = {"motion-space": (MOTION_API, (str(motion),)),
                      "face-space": (FACE_API, (str(face), "done"))}

            def factory(space_id, **_kwargs):
                if space_id == "outfit-space":
                    raise RuntimeError("ZeroGPU quota")
                api, output = stages[space_id]
                return FakeClient(api, output, [])

            with self.assertRaises(hf_pipeline.HFSpaceQuotaError):
                hf_pipeline.run_space_pipeline(
                    source, identity, outfit_space_id="outfit-space", motion_space_id="motion-space",
                    face_space_id="face-space", local_cpu_fallback=lambda *_: self.fail("unexpected fallback"),
                    client_factory=factory, file_handler=lambda path: path, output_dir=Path(temp),
                )

    def test_local_content_rejection_keeps_cause(self):
        import main
        with tempfile.TemporaryDirectory() as temp:
            source, identity, _outfit, _motion, _face = self._make_files(temp)
            def reject(*_):
                raise main.PipelineError(main.INSUFFICIENT_FACE_MESSAGE)
            with self.assertRaises(hf_pipeline.HFPipelineError) as caught:
                hf_pipeline.run_space_pipeline(
                    source, identity, outfit_space_id="", motion_space_id="", face_space_id="",
                    local_cpu_fallback=reject, output_dir=Path(temp), skip_heavy_stages=True,
                )
            self.assertIsInstance(caught.exception.__cause__, main.PipelineError)
            self.assertTrue(main._is_permanent_content_rejection(caught.exception.__cause__))

    def test_face_space_failure_uses_local_cpu_fallback_on_transferred_video(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, outfit, motion, face = self._make_files(temp)
            calls = []

            def factory(space_id, **_kwargs):
                if space_id == "outfit-space":
                    return FakeClient(OUTFIT_API, (str(outfit), "seed", []), calls)
                if space_id == "motion-space":
                    return FakeClient(MOTION_API, (str(motion),), calls)
                return FakeClient(FACE_API, (str(face), "failed"), calls, fail=True)

            fallback_args = []
            final, fallback = hf_pipeline.run_space_pipeline(
                source, identity, outfit_space_id="outfit-space", motion_space_id="motion-space",
                face_space_id="face-space",
                local_cpu_fallback=lambda video, image: fallback_args.append((video, image)) or face,
                client_factory=factory, file_handler=lambda path: path, output_dir=Path(temp),
            )
            self.assertEqual(final, face)
            self.assertTrue(fallback)
            self.assertEqual(fallback_args, [(motion, identity)])

    def test_motion_failure_fails_closed_without_local_source_body_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, outfit, _motion, _face = self._make_files(temp)

            def factory(space_id, **_kwargs):
                if space_id == "outfit-space":
                    return FakeClient(OUTFIT_API, (str(outfit), "seed", []), [])
                return FakeClient(MOTION_API, None, [], fail=True)

            with self.assertRaisesRegex(hf_pipeline.HFPipelineError, "refusing to publish"):
                hf_pipeline.run_space_pipeline(
                    source, identity, outfit_space_id="outfit-space", motion_space_id="motion-space",
                    face_space_id="face-space", local_cpu_fallback=lambda *_: self.fail("unsafe fallback"),
                    client_factory=factory, file_handler=lambda path: path, output_dir=Path(temp),
                )

    def test_motion_quota_error_is_classified_and_not_wrapped_as_transient(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, outfit, _motion, _face = self._make_files(temp)

            class QuotaLimitedMotionClient(FakeClient):
                def predict(self, *args, **kwargs):
                    raise RuntimeError(
                        "You have exceeded your free ZeroGPU quota (225s requested vs. 211s left)."
                    )

            def factory(space_id, **_kwargs):
                if space_id == "outfit-space":
                    return FakeClient(OUTFIT_API, (str(outfit), "seed", []), [])
                return QuotaLimitedMotionClient(MOTION_API, None, [])

            with self.assertRaises(hf_pipeline.HFSpaceQuotaError) as error:
                hf_pipeline.run_space_pipeline(
                    source, identity, outfit_space_id="outfit-space", motion_space_id="motion-space",
                    face_space_id="face-space", local_cpu_fallback=lambda *_: self.fail("unsafe fallback"),
                    client_factory=factory, file_handler=lambda path: path, output_dir=Path(temp),
                )
            self.assertIn("225s requested vs. 211s left", str(error.exception))

    def test_motion_no_output_retries_before_failing_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, outfit, motion, _face = self._make_files(temp)
            calls = []

            class EmptyThenReadyMotionClient(FakeClient):
                def predict(self, *args, **kwargs):
                    calls.append((args, kwargs))
                    if len(calls) < 3:
                        return {"status": "processing"}
                    return str(motion)

            def factory(space_id, **_kwargs):
                if space_id == "outfit-space":
                    return FakeClient(OUTFIT_API, (str(outfit), "seed", []), [])
                if space_id == "motion-space":
                    return EmptyThenReadyMotionClient(MOTION_API, None, [])
                return FakeClient(FACE_API, (str(_face), "done"), [])

            with patch("hf_pipeline.time.sleep") as sleep:
                final, fallback = hf_pipeline.run_space_pipeline(
                    source, identity, outfit_space_id="outfit-space",
                    motion_space_id="motion-space", face_space_id="face-space",
                    local_cpu_fallback=lambda *_: self.fail("unexpected fallback"),
                    client_factory=factory, file_handler=lambda path: path,
                    output_dir=Path(temp),
                )

            self.assertEqual(final, _face)
            self.assertFalse(fallback)
            self.assertEqual(len(calls), 3)
            self.assertEqual(sleep.call_count, 2)

    def test_motion_503_retries_with_stage_details_then_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            source, identity, outfit, _motion, _face = self._make_files(temp)
            calls = []

            class HTTP503(RuntimeError):
                response = SimpleNamespace(status_code=503)

            class FailingMotionClient(FakeClient):
                def predict(self, *args, **kwargs):
                    calls.append((args, kwargs))
                    raise HTTP503("503 Service Temporarily Unavailable")

            def factory(space_id, **_kwargs):
                if space_id == "outfit-space":
                    return FakeClient(OUTFIT_API, (str(outfit), "seed", []), [])
                return FailingMotionClient(MOTION_API, None, [])

            with patch("hf_pipeline.time.sleep") as sleep:
                with self.assertRaisesRegex(
                    hf_pipeline.HFPipelineError,
                    "motion-space.*Hugging Face motion Space motion-space failed: 503",
                ):
                    hf_pipeline.run_space_pipeline(
                        source, identity, outfit_space_id="outfit-space", motion_space_id="motion-space",
                        face_space_id="face-space", local_cpu_fallback=lambda *_: self.fail("unsafe fallback"),
                        client_factory=factory, file_handler=lambda path: path, output_dir=Path(temp),
                    )
            self.assertEqual(len(calls), 3)
            self.assertEqual(sleep.call_count, 2)

    def test_audio_mux_maps_original_audio_and_requires_full_duration(self):
        with tempfile.TemporaryDirectory() as temp:
            source, _identity, _outfit, motion, _face = self._make_files(temp)

            def fake_run(command, **_kwargs):
                Path(command[-1]).write_bytes(b"muxed")
                class Result:
                    returncode = 0
                    stderr = ""
                return Result()

            with (
                patch.object(hf_pipeline, "_duration", side_effect=[12.0, 12.0]),
                patch.object(hf_pipeline, "_has_audio", side_effect=[True, True]),
                patch("subprocess.run", side_effect=fake_run) as run,
                patch.dict("sys.modules", {"imageio_ffmpeg": SimpleNamespace(get_ffmpeg_exe=lambda: "ffmpeg")} ),
            ):
                output = hf_pipeline.mux_original_audio(motion, source, output_dir=Path(temp))
            self.assertTrue(output.is_file())
            command = run.call_args.args[0]
            self.assertIn("1:a:0?", command)
            self.assertIn("12.000000", command)


if __name__ == "__main__":
    unittest.main()
