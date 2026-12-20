"""Pipeline class from filename / sidecar / size — no torch."""

from __future__ import annotations

import unittest

from arch import pipeline_kind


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


if __name__ == "__main__":
    unittest.main()
