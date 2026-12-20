"""Desired vs running Freya GPU worker image (external host roll)."""

from __future__ import annotations

from typing import Any

DEFAULT_REPO = "harbor.dataknife.net/library/freya-diffusion-worker"
DEFAULT_TAG = "0.1.0"


def desired_from_cr(obj: dict[str, Any] | None, *, default_repo: str = DEFAULT_REPO, default_tag: str = DEFAULT_TAG) -> str:
    spec = (obj or {}).get("spec") or {}
    img = spec.get("image") or {}
    repo = (img.get("repository") or default_repo).strip()
    tag = (img.get("tag") or default_tag).strip()
    return f"{repo}:{tag}"


def running_image(inspect: Any) -> str | None:
    if not inspect:
        return None
    if isinstance(inspect, list):
        if not inspect:
            return None
        inspect = inspect[0]
    if not isinstance(inspect, dict):
        return None
    cfg = inspect.get("Config") or {}
    image = cfg.get("Image")
    if not image:
        return None
    text = str(image).strip()
    return text or None


def should_roll(desired: str, running: str | None) -> bool:
    want = (desired or "").strip()
    if not want:
        return False
    have = (running or "").strip()
    return want != have


def main(argv: list[str] | None = None) -> int:
    import json
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("usage: worker_image.py desired-from-cr | should-roll DESIRED [RUNNING]", file=sys.stderr)
        return 2
    cmd = args[0]
    if cmd == "desired-from-cr":
        print(desired_from_cr(json.load(sys.stdin)))
        return 0
    if cmd == "should-roll":
        desired = args[1] if len(args) > 1 else ""
        running = args[2] if len(args) > 2 else ""
        return 0 if should_roll(desired, running) else 1
    print(f"unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
