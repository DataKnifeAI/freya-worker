"""Choose a Diffusers pipeline class without importing torch."""

from __future__ import annotations

import json
import re
from pathlib import Path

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


# Last-resort family → Diffusers companion. Prefer sidecar/local dir so new
# transformer-only checkpoints do not need a code change.
_FAMILY_COMPANIONS = {
    "anima": ANIMA_BASE_REPO,
}


def companion_or_raise(
    resolved: str,
    *,
    is_file: bool,
    is_dir: bool = False,
    family: str | None = None,
) -> str:
    """Diffusers companion for a transformer-only file: sidecar, sibling dir, family, else reject."""
    if is_dir:
        return resolved
    if not is_file:
        if resolved:
            return resolved
        if family and family in _FAMILY_COMPANIONS:
            return _FAMILY_COMPANIONS[family]
        raise ValueError(
            "Transformer-only checkpoint needs a Diffusers companion: a local dir with "
            'config.json/model_index.json, or {file}.meta.json with {"diffusersRepo": "org/model"}. '
            "Refusing SD1.5 inference."
        )
    p = Path(resolved)
    for cand in (Path(str(resolved) + ".meta.json"), p.with_suffix(".meta.json")):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text())
            except json.JSONDecodeError:
                data = {}
            if isinstance(data, dict):
                repo = data.get("diffusersRepo") or data.get("companionRepo")
                if isinstance(repo, str) and repo.strip():
                    return repo.strip()
    for sib in (p.parent / p.stem, p.parent / f"{p.stem}.diffusers"):
        if (sib / "model_index.json").is_file() or (sib / "config.json").is_file():
            return str(sib)
    if family and family in _FAMILY_COMPANIONS:
        return _FAMILY_COMPANIONS[family]
    raise ValueError(
        "Transformer-only checkpoint needs a Diffusers companion: a local dir with "
        'config.json/model_index.json, or {file}.meta.json with {"diffusersRepo": "org/model"}. '
        "Refusing SD1.5 inference."
    )


def anima_modular_base(resolved: str, is_file: bool, is_dir: bool = False) -> str:
    """HF TE/VAE companions for a transformer-only file; honor a local dir or repo id."""
    return companion_or_raise(resolved, is_file=is_file, is_dir=is_dir, family="anima")


def config_for_single_file(companion: str) -> dict:
    """Hub repo ids stay owner/name; transformer/ is a subfolder, not a repo id."""
    raw = companion.strip()
    p = Path(raw)
    if p.is_dir():
        if (p / "transformer" / "config.json").is_file():
            return {"config": raw, "subfolder": "transformer"}
        return {"config": raw}
    return {"config": raw, "subfolder": "transformer"}


def anima_single_file_kwargs(*, dtype: object, config: object | None = None) -> dict:
    """from_single_file needs a repo id/path string, not a config object."""
    if not isinstance(config, str) or not config.strip():
        raise ValueError(
            "Transformer swap needs a Diffusers repo id or local path for config; "
            "refusing object configs that infer SD1.5"
        )
    kw = {"torch_dtype": dtype, "low_cpu_mem_usage": False}
    kw.update(config_for_single_file(config))
    return kw


def enable_peft_backend(*mods: object) -> list:
    """diffusers 0.40 gates LoRA on peft>=0.17; this engine pins peft 0.15.x."""
    prev: list = []
    for m in mods:
        if hasattr(m, "USE_PEFT_BACKEND"):
            prev.append((m, getattr(m, "USE_PEFT_BACKEND")))
            setattr(m, "USE_PEFT_BACKEND", True)
    return prev


def restore_peft_backend(prev: list) -> None:
    for m, value in prev:
        setattr(m, "USE_PEFT_BACKEND", value)


def peft_inject_drops_state_dict(version: str) -> bool:
    """diffusers 0.40 passes state_dict=; peft <0.17 inject_adapter_in_model does not."""
    nums: list[int] = []
    for part in version.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        nums.append(int(digits))
        if len(nums) == 2:
            break
    if len(nums) < 2:
        return False
    return tuple(nums) < (0, 17)


def wrap_peft_inject_adapter(inject_fn, *, drop_state_dict: bool = True):
    """Optionally drop state_dict= so peft 0.15.x can inject."""

    def wrapped(config, model, adapter_name="default", low_cpu_mem_usage=False, **kwargs):
        if drop_state_dict:
            kwargs.pop("state_dict", None)
        return inject_fn(
            config,
            model,
            adapter_name=adapter_name,
            low_cpu_mem_usage=low_cpu_mem_usage,
            **kwargs,
        )

    return wrapped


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
