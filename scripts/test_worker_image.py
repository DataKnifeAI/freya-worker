from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from worker_image import desired_from_cr, running_image, should_roll


class DesiredFromCrTests(unittest.TestCase):
    def test_uses_spec_image_repository_and_tag(self) -> None:
        obj = {
            "spec": {
                "image": {
                    "repository": "harbor.example.test/library/freya-diffusion-worker",
                    "tag": "v0.1.20",
                }
            }
        }
        self.assertEqual(
            desired_from_cr(obj),
            "harbor.example.test/library/freya-diffusion-worker:v0.1.20",
        )

    def test_missing_or_partial_image_does_not_invent_a_tag(self) -> None:
        self.assertIsNone(desired_from_cr({"spec": {}}))
        self.assertIsNone(desired_from_cr({}))
        self.assertIsNone(
            desired_from_cr({"spec": {"image": {"repository": "harbor.example.test/library/example"}}})
        )
        self.assertIsNone(desired_from_cr({"spec": {"image": {"tag": "v0.1.20"}}}))


class RunningImageTests(unittest.TestCase):
    def test_reads_config_image_from_inspect(self) -> None:
        inspect = [{"Config": {"Image": "harbor.example.test/library/example:v1"}}]
        self.assertEqual(running_image(inspect), "harbor.example.test/library/example:v1")

    def test_missing_container_is_none(self) -> None:
        self.assertIsNone(running_image([]))
        self.assertIsNone(running_image(None))


class SetupLocalWorkerTests(unittest.TestCase):
    def script(self) -> str:
        return Path(__file__).with_name("setup-local-worker.sh").read_text(encoding="utf-8")

    def test_runs_install_worker_updater_not_only_echo(self) -> None:
        executable = [
            line
            for line in self.script().splitlines()
            if "install-worker-updater.sh" in line and not line.lstrip().startswith("echo")
        ]
        self.assertTrue(
            executable,
            "setup-local-worker.sh should run install-worker-updater.sh (systemd route)",
        )
        self.assertTrue(any("--from-cr" in line for line in executable))
        self.assertTrue(any("--name" in line for line in executable))

    def test_offers_no_watch_to_skip_systemd_unit(self) -> None:
        self.assertIn("--no-watch", self.script())

    def test_gpu_retry_reuses_start_worker_and_removes_container(self) -> None:
        text = self.script()
        self.assertIn("start_worker()", text)
        self.assertGreaterEqual(text.count("start_worker"), 3)
        self.assertIn('docker rm -f "$NAME"', text)


class ShouldRollTests(unittest.TestCase):
    def test_rolls_when_tags_differ(self) -> None:
        self.assertTrue(
            should_roll(
                "harbor.example.test/library/example:v0.1.20",
                "harbor.example.test/library/example:v0.1.19",
            )
        )

    def test_skips_when_images_match(self) -> None:
        ref = "harbor.example.test/library/example:v0.1.19"
        self.assertFalse(should_roll(ref, ref))

    def test_rolls_when_container_missing(self) -> None:
        self.assertTrue(should_roll("harbor.example.test/library/example:v1", None))
        self.assertTrue(should_roll("harbor.example.test/library/example:v1", ""))

    def test_skips_when_desired_empty(self) -> None:
        self.assertFalse(should_roll("", "harbor.example.test/library/example:v1"))
        self.assertFalse(should_roll("  ", None))


if __name__ == "__main__":
    unittest.main()
