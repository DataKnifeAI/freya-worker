"""Pipeline class from filename / sidecar / size — no torch."""

from __future__ import annotations

import unittest
from pathlib import Path

from arch import ANIMA_BASE_REPO, anima_modular_base, anima_single_file_kwargs, companion_or_raise, pipeline_kind


class PipelineKindTests(unittest.TestCase):
    def test_anima_checkpoint_is_not_sdxl_even_when_over_4gb(self) -> None:
        # CircleStone Anima is Cosmos + Qwen3 TE + Qwen VAE. The Civitai
        # transformer-only file is ~4.18GB, so a size>4GB XL heuristic
        # forces StableDiffusionXLPipeline.from_single_file and 500s
        # Failed to load CLIPTextModel.
        kind = pipeline_kind(
            "Anima.safetensors",
            "Anima",
            size=4_182_230_656,
        )
        self.assertEqual(kind, "anima")

    def test_illustrious_xl_stays_xl(self) -> None:
        self.assertEqual(
            pipeline_kind("Illustrious-XL-v0.1.safetensors", "Illustrious", size=6_938_040_760),
            "xl",
        )

    def test_animation_filename_is_not_anima(self) -> None:
        self.assertEqual(
            pipeline_kind("animation_xl.safetensors", None, size=5_000_000_001),
            "xl",
        )

    def test_sidecar_base_model_marks_numbered_file_anima(self) -> None:
        self.assertEqual(
            pipeline_kind("version_3499121.safetensors", "Anima", size=4_182_230_656),
            "anima",
        )

    def test_anima_file_uses_hf_base_for_te_vae(self) -> None:
        self.assertEqual(
            anima_modular_base("/models/checkpoints/Anima.safetensors", is_file=True, is_dir=False),
            ANIMA_BASE_REPO,
        )

    def test_anima_directory_uses_requested_path(self) -> None:
        self.assertEqual(
            anima_modular_base("/models/checkpoints/anima-diffusers", is_file=False, is_dir=True),
            "/models/checkpoints/anima-diffusers",
        )

    def test_anima_repo_id_uses_requested_id(self) -> None:
        self.assertEqual(
            anima_modular_base("example-org/anima-local", is_file=False, is_dir=False),
            "example-org/anima-local",
        )

    def test_safetensors_pin_meets_diffusers_040(self) -> None:
        pin = None
        for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
            if line.startswith("safetensors=="):
                pin = line.split("==", 1)[1].strip()
        self.assertIsNotNone(pin)
        parts = tuple(int(p) for p in pin.split("."))
        self.assertGreaterEqual(parts[:2], (0, 8), pin)

    def test_compel_pin_allows_transformers_5(self) -> None:
        pin = None
        for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
            if line.startswith("compel=="):
                pin = line.split("==", 1)[1].strip()
        self.assertIsNotNone(pin)
        parts = tuple(int(p) for p in pin.split("."))
        self.assertGreaterEqual(parts[:2], (2, 6), pin)

    def test_peft_pin_exports_disable_input_dtype_casting(self) -> None:
        pin = None
        for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
            if line.startswith("peft=="):
                pin = line.split("==", 1)[1].strip()
        self.assertIsNotNone(pin)
        parts = tuple(int(p) for p in pin.split("."))
        self.assertGreaterEqual(parts[:2], (0, 15), pin)
        # 0.16+ imports HybridCache from transformers; 5.1.0 does not export it.
        self.assertLess(parts[:2], (0, 16), pin)

    def test_opencv_headless_is_pinned_for_adetailer(self) -> None:
        pin = None
        for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
            if line.startswith("opencv-python-headless=="):
                pin = line.split("==", 1)[1].strip()
        self.assertIsNotNone(pin)

    def test_sdxl_prompt_encode_uses_split_compel(self) -> None:
        src = Path(__file__).with_name("server.py").read_text()
        self.assertNotIn("CompelForSDXL", src)
        self.assertNotIn("tokenizer=[pipe.tokenizer, pipe.tokenizer_2]", src)
        self.assertIn("_compel_embeddings_type(clip_skip, sdxl=True)", src)
        self.assertIn("tokenizer=pipe.tokenizer_2", src)
        self.assertIn("truncate_long_prompts=False", src)
        self.assertIn("def _pad_seq", src)

    def test_dockerfile_copies_engine_helper_modules(self) -> None:
        docker = Path(__file__).resolve().parents[3] / "Dockerfile"
        text = docker.read_text()
        self.assertIn("deploy/worker/engine/vae_path.py", text)
        self.assertIn("deploy/worker/engine/adetailer.py", text)

    def test_anima_swap_does_not_call_from_single_file_without_config(self) -> None:
        src = Path(__file__).with_name("server.py").read_text()
        self.assertIn("anima_single_file_kwargs", src)
        self.assertNotRegex(
            src,
            r"from_single_file\(\s*resolved,\s*torch_dtype=dtype\s*\)",
        )

    def test_anima_single_file_kwargs_use_hf_repo_id_string(self) -> None:
        kw = anima_single_file_kwargs(dtype="bf16", config=ANIMA_BASE_REPO)
        self.assertEqual(kw["config"], ANIMA_BASE_REPO)
        self.assertEqual(kw.get("subfolder"), "transformer")
        self.assertIsInstance(kw["config"], str)
        self.assertEqual(kw["torch_dtype"], "bf16")
        self.assertIs(kw.get("low_cpu_mem_usage"), False)

    def test_apply_loras_rejects_missing_peft_backend(self) -> None:
        src = Path(__file__).with_name("server.py").read_text()
        self.assertIn("cannot apply PEFT LoRAs", src)
        self.assertIn("PEFT backend is required", src)
        self.assertNotIn("peft in msg.lower()", src)

    def test_peft_inject_drops_state_dict_only_before_017(self) -> None:
        from arch import peft_inject_drops_state_dict

        self.assertTrue(peft_inject_drops_state_dict("0.15.2"))
        self.assertFalse(peft_inject_drops_state_dict("0.17.0"))
        self.assertFalse(peft_inject_drops_state_dict("0.17.1"))

    def test_wrap_peft_inject_drops_state_dict(self) -> None:
        from arch import wrap_peft_inject_adapter

        seen = {}

        def orig(config, model, adapter_name="default", low_cpu_mem_usage=False):
            seen["kwargs"] = {
                "config": config,
                "adapter_name": adapter_name,
                "low_cpu_mem_usage": low_cpu_mem_usage,
            }
            return model

        wrapped = wrap_peft_inject_adapter(orig)
        out = wrapped("cfg", "model", adapter_name="lora_0", state_dict={"a": 1}, low_cpu_mem_usage=True)
        self.assertEqual(out, "model")
        self.assertEqual(seen["kwargs"]["adapter_name"], "lora_0")
        self.assertTrue(seen["kwargs"]["low_cpu_mem_usage"])

    def test_enable_peft_backend_flips_imported_flags(self) -> None:
        from arch import enable_peft_backend

        class Flag:
            USE_PEFT_BACKEND = False

        m = Flag()
        prev = enable_peft_backend(m)
        self.assertTrue(m.USE_PEFT_BACKEND)
        from arch import restore_peft_backend

        restore_peft_backend(prev)
        self.assertFalse(m.USE_PEFT_BACKEND)

    def test_apply_loras_enables_peft_backend_before_load(self) -> None:
        src = Path(__file__).with_name("server.py").read_text()
        self.assertIn("enable_peft_backend", src)
        self.assertLess(src.find("enable_peft_backend"), src.find("load_lora_weights"))
        self.assertIn("inject_adapter_in_model = orig", src)
        self.assertIn("peft_inject_drops_state_dict", src)
        self.assertIn("restore_peft_backend", src)
        self.assertEqual(src.count("peft_flags = []"), 1)
        self.assertGreater(src.rfind("restore_peft_backend"), src.find("set_adapters"))
        self.assertLess(src.find("orig = _peft.inject_adapter_in_model"), src.find("for i, item in enumerate(lora_request)"))

    def test_config_for_single_file_uses_local_transformer_subdir(self) -> None:
        import tempfile
        from arch import config_for_single_file
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "example-diffusers"
            tx = root / "transformer"
            tx.mkdir(parents=True)
            (tx / "config.json").write_text("{}")
            self.assertEqual(
                config_for_single_file(str(root)),
                {"config": str(root), "subfolder": "transformer"},
            )

    def test_config_for_single_file_uses_root_when_no_subdir(self) -> None:
        import tempfile
        from arch import config_for_single_file
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "example-diffusers"
            root.mkdir()
            (root / "config.json").write_text("{}")
            self.assertEqual(config_for_single_file(str(root)), {"config": str(root)})

    def test_companion_sidecar_beats_family(self) -> None:
        import json, tempfile
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d) / "example-ckpt.safetensors"
            ckpt.write_bytes(b"x")
            Path(str(ckpt) + ".meta.json").write_text(
                json.dumps({"diffusersRepo": "example-org/example-diffusers"})
            )
            self.assertEqual(
                companion_or_raise(str(ckpt), is_file=True, is_dir=False, family="anima"),
                "example-org/example-diffusers",
            )

    def test_companion_sibling_dir(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d) / "example-ckpt.safetensors"
            ckpt.write_bytes(b"x")
            sib = Path(d) / "example-ckpt"
            sib.mkdir()
            (sib / "model_index.json").write_text("{}")
            self.assertEqual(
                companion_or_raise(str(ckpt), is_file=True, is_dir=False, family=None),
                str(sib),
            )

    def test_companion_unknown_family_suggests_sidecar(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d) / "example-ckpt.safetensors"
            ckpt.write_bytes(b"x")
            with self.assertRaises(ValueError) as ctx:
                companion_or_raise(str(ckpt), is_file=True, is_dir=False, family=None)
            msg = str(ctx.exception).lower()
            self.assertIn("diffusersrepo", msg)
            self.assertIn("meta.json", msg)

    def test_companion_anima_family_fallback(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d) / "example-ckpt.safetensors"
            ckpt.write_bytes(b"x")
            self.assertEqual(
                companion_or_raise(str(ckpt), is_file=True, is_dir=False, family="anima"),
                ANIMA_BASE_REPO,
            )

    def test_anima_single_file_kwargs_refuse_object_config(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            anima_single_file_kwargs(config={"_class_name": "CosmosTransformer3DModel"}, dtype="bf16")
        self.assertIn("repo", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
