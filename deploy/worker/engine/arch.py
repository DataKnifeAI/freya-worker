"""Choose a Diffusers pipeline class without importing torch."""

from __future__ import annotations

import re

_XL_KEYS = (
    "xl",
    "sdxl",
    "pony",
    "illustrious",
    "noobai",
    "juggernaut",
    "realvis",
    "hassaku",
    "wai-",
)

_SD15_KEYS = ("sd 1.5", "sd1.5", "1.5", "dreamshaper_8", "dreamshaper_-_8")

_XL_SIZE = 4_000_000_000

# Word "anima", not "animation". CircleStone Anima is Cosmos + Qwen, not SDXL.
_ANIMA_RE = re.compile(r"(?<![a-z0-9])anima(?![a-z0-9])")

ANIMA_BASE_REPO = "circlestone-labs/Anima-Base-v1.0-Diffusers"


def anima_modular_base(resolved: str, is_file: bool, is_dir: bool = False) -> str:
    """HF TE/VAE companions for a transformer-only file; honor a local dir or repo id."""
    if is_file:
        return ANIMA_BASE_REPO
    if is_dir:
        return resolved
    return resolved or ANIMA_BASE_REPO


def anima_single_file_kwargs(*, config: object | None, dtype: object) -> dict:
    """Cosmos from_single_file without config infers SD1.5 and 500s missing config.json."""
    if config is None:
        raise ValueError(
            "Anima transformer swap needs the ModularPipeline transformer config; "
            "refusing SD1.5 inference"
        )
    return {"torch_dtype": dtype, "config": config}


def pipeline_kind(model: str, base_model: str | None = None, size: int | None = None) -> str:
    blob = f"{model} {base_model or ''}".lower()
    if _ANIMA_RE.search(blob):
        return "anima"
    looks_xl = any(k in blob for k in _XL_KEYS)
    looks_sd15 = (not looks_xl) and any(k in blob for k in _SD15_KEYS)
    use_xl = looks_xl or (size is not None and size > _XL_SIZE)
    if use_xl and not looks_sd15:
        return "xl"
    return "sd15"
