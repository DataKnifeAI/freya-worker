"""Resolve A1111 VAE names to models/vae files — no torch."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from vae_path import resolve_vae_file


class ResolveVaeFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        (self.root / "vae").mkdir()
        (self.root / "loras").mkdir()
        (self.root / "vae" / "example-sdxl.vae.safetensors").write_bytes(b"x")
        (self.root / "loras" / "example.safetensors").write_bytes(b"x")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_skips_automatic_and_none(self) -> None:
        for name in ("", None, "Automatic", "None", "Baked VAE", "bakedvae"):
            self.assertIsNone(resolve_vae_file(self.root, name))

    def test_matches_basename_in_vae_dir(self) -> None:
        got = resolve_vae_file(self.root, "example-sdxl.vae.safetensors")
        self.assertEqual(got, self.root / "vae" / "example-sdxl.vae.safetensors")

    def test_matches_relative_vae_path(self) -> None:
        got = resolve_vae_file(self.root, "vae/example-sdxl.vae.safetensors")
        self.assertEqual(got, self.root / "vae" / "example-sdxl.vae.safetensors")

    def test_rejects_missing_and_traversal(self) -> None:
        self.assertIsNone(resolve_vae_file(self.root, "missing.vae.safetensors"))
        self.assertIsNone(resolve_vae_file(self.root, "vae/../loras/example.safetensors"))


if __name__ == "__main__":
    unittest.main()
