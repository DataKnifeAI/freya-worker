#!/usr/bin/env python3
"""Freya local diffusion engine (Diffusers + CUDA).

Speaks a tiny HTTP API on FREYA_ENGINE_PORT (default 8092). freya-worker proxies
/v1/images/generations here. Loads checkpoints/LoRAs from FREYA_MODELS_DIR on
demand; unloads after each generate unless FREYA_ENGINE_KEEP_LOADED=1.
"""

from __future__ import annotations

import base64
import gc
import io
import logging
import os
import re
import secrets
import sys
import threading
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))
from arch import ANIMA_BASE_REPO, anima_modular_base, anima_single_file_kwargs, enable_peft_backend, peft_inject_drops_state_dict, pipeline_kind, restore_peft_backend, wrap_peft_inject_adapter
from vae_path import VAE_SKIP, resolve_vae_file
from adetailer import apply_adetailer, detect_faces, parse_adetailer

LOG = logging.getLogger("freya-engine")

MODELS_DIR = Path(os.environ.get("FREYA_MODELS_DIR", "/models")).resolve()
_A1111_INLINE_TAG = re.compile(r"<(?:lora|lyco):[^>]+>", re.IGNORECASE)
# Civitai / A1111 emphasis and attention weights — plain Diffusers ignores these.
_A1111_ATTENTION = re.compile(r"\([^)]*:\s*\d+(?:\.\d+)?\)|\([^):]+\)")
KEEP_LOADED = os.environ.get("FREYA_ENGINE_KEEP_LOADED", "0").strip() in (
    "1",
    "true",
    "yes",
)
DEFAULT_STEPS = int(os.environ.get("FREYA_ENGINE_STEPS", "20"))
DEFAULT_GUIDANCE = float(os.environ.get("FREYA_ENGINE_GUIDANCE", "7.0"))
HF_HOME = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")

app = FastAPI(title="freya-diffusers-engine", version="0.1.0")
_lock = threading.Lock()
_pipe: Any = None
_loaded_model: str | None = None
_loaded_loras: list[str] = []
_baked_vae: Any = None
_loaded_vae_key: str | None = None


class GenerateReq(BaseModel):
    prompt: str
    model: str | None = None
    negative_prompt: str | None = None
    size: str | None = None
    seed: int | None = None
    steps: int | None = None
    guidance_scale: float | None = None
    cfg: float | None = None
    sampler: str | None = None
    clip_skip: int | None = Field(default=None, alias="clipSkip")
    quantity: int | None = None
    n: int | None = None
    lora_request: list[dict[str, Any]] | None = Field(default=None)
    base_model: str | None = Field(default=None, alias="baseModel")
    frames: int | None = None
    format: str | None = None
    vae: str | None = None
    adetailer: dict[str, Any] | None = None

    model_config = {"populate_by_name": True}


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _dtype():
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def _parse_size(size: str | None) -> tuple[int, int]:
    if not size:
        return 1024, 1024
    s = size.lower().replace("*", "x")
    if "x" in s:
        a, b = s.split("x", 1)
        return max(64, int(a)), max(64, int(b))
    n = max(64, int(s))
    return n, n


def _anima_dtype():
    if torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
        return torch.bfloat16
    return _dtype()


def _freya_kind(pipe: Any) -> str:
    tagged = getattr(pipe, "_freya_kind", None)
    if tagged:
        return str(tagged)
    if _sdxl_pipeline(pipe):
        return "xl"
    return "sd15"


def _resolve_model_path(model: str) -> str:
    """Return HF id or absolute path under MODELS_DIR."""
    m = model.strip()
    if not m:
        raise HTTPException(status_code=400, detail="model is required")
    if m.endswith(".safetensors") or m.startswith("checkpoints/") or "/" in m and not m.startswith("http"):
        # Relative under models dir, or absolute path already in tree.
        p = Path(m)
        if not p.is_absolute():
            p = MODELS_DIR / m
        p = p.resolve()
        if not str(p).startswith(str(MODELS_DIR)):
            raise HTTPException(status_code=400, detail="model path escapes models dir")
        if not p.is_file() and not p.is_dir():
            raise HTTPException(status_code=404, detail=f"checkpoint not found: {m}")
        return str(p)
    # Hugging Face repo id (org/name)
    return m


def _resolve_lora_path(name: str) -> Path:
    """Accept lora id, filename, or loras/... path."""
    raw = name.strip()
    candidates: list[Path] = []
    if raw.startswith("loras/") or raw.endswith(".safetensors"):
        candidates.append(MODELS_DIR / raw if not Path(raw).is_absolute() else Path(raw))
    else:
        candidates.append(MODELS_DIR / "loras" / f"{raw}.safetensors")
        candidates.append(MODELS_DIR / "loras" / raw)
        if not raw.endswith(".safetensors"):
            candidates.append(MODELS_DIR / "loras" / f"{raw}.safetensors")
    for c in candidates:
        try:
            p = c.resolve()
        except OSError:
            continue
        if str(p).startswith(str(MODELS_DIR)) and p.is_file():
            return p
    raise HTTPException(status_code=404, detail=f"lora not found: {name}")


def _unload_locked() -> None:
    global _pipe, _loaded_model, _loaded_loras, _baked_vae, _loaded_vae_key
    if _pipe is not None:
        try:
            del _pipe
        except Exception:
            pass
    _pipe = None
    _loaded_model = None
    _loaded_loras = []
    _baked_vae = None
    _loaded_vae_key = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_anima(resolved: str, is_file: bool) -> Any:
    """Cosmos + Qwen3 TE + Qwen VAE. Never from_single_file as SDXL (CLIP 500)."""
    dtype = _anima_dtype()
    device = _device()
    try:
        from diffusers import CosmosTransformer3DModel, ModularPipeline
    except ImportError as e:
        raise HTTPException(
            status_code=500,
            detail=(
                "Anima is Cosmos+Qwen, not SDXL CLIP. This engine needs "
                f"diffusers>=0.40 (AnimaModularPipeline) and the Qwen3 0.6B text "
                f"encoder + Qwen-Image VAE from {ANIMA_BASE_REPO}. {e}"
            ),
        ) from e
    is_dir = os.path.isdir(resolved)
    base = anima_modular_base(resolved, is_file=is_file, is_dir=is_dir)
    LOG.info("loading anima modular pipeline base=%s resolved=%s", base, resolved)
    try:
        try:
            pipe = ModularPipeline.from_pretrained(base)
        except TypeError as e:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Anima ModularPipeline.from_pretrained signature mismatch; "
                    f"refusing trust_remote_code. {e}"
                ),
            ) from e
        try:
            pipe.load_components(dtype=dtype)
        except TypeError:
            pipe.load_components(torch_dtype=dtype)
        if is_file:
            try:
                transformer = CosmosTransformer3DModel.from_single_file(
                    resolved,
                    **anima_single_file_kwargs(dtype=dtype, config=base),
                )
                if hasattr(pipe, "update_components"):
                    pipe.update_components(transformer=transformer)
                else:
                    pipe.transformer = transformer
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Anima transformer swap failed for the local checkpoint; "
                        f"refusing to generate with base weights. {e}"
                    ),
                ) from e
        try:
            pipe = pipe.to(device)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Anima pipeline failed to move to {device}. {e}",
            ) from e
        pipe._freya_kind = "anima"
        return pipe
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=(
                "Anima is Cosmos+Qwen, not SDXL CLIP. Failed to load "
                f"{base} (Qwen3 0.6B text encoder + Qwen-Image VAE). {e}"
            ),
        ) from e


def _load_pipeline(model: str, base_model: str | None) -> Any:
    from diffusers import (
        StableDiffusionPipeline,
        StableDiffusionXLPipeline,
    )

    resolved = _resolve_model_path(model)
    dtype = _dtype()
    device = _device()
    is_file = os.path.isfile(resolved)
    size = Path(resolved).stat().st_size if is_file else None
    kind = pipeline_kind(model, base_model, size)
    LOG.info(
        "loading pipeline model=%s kind=%s resolved=%s device=%s",
        model,
        kind,
        resolved,
        device,
    )

    if kind == "anima":
        return _load_anima(resolved, is_file)

    common = {
        "torch_dtype": dtype,
        "safety_checker": None,
        "requires_safety_checker": False,
    }

    use_xl = kind == "xl"

    if is_file:
        if use_xl:
            pipe = StableDiffusionXLPipeline.from_single_file(resolved, **common)
        else:
            pipe = StableDiffusionPipeline.from_single_file(resolved, **common)
    else:
        if use_xl:
            pipe = StableDiffusionXLPipeline.from_pretrained(resolved, **common)
        else:
            pipe = StableDiffusionPipeline.from_pretrained(resolved, **common)

    pipe = pipe.to(device)
    pipe._freya_kind = kind
    if device == "cuda":
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
    return pipe


def _seed_generator(seed: int) -> torch.Generator:
    """Manual seed on CPU — matches Automatic1111 / webui reproducibility conventions."""
    gen = torch.Generator(device="cpu")
    return gen.manual_seed(int(seed) & 0xFFFFFFFF)


def _lora_cache_key(lora_request: list[dict[str, Any]] | None) -> list[str]:
    """Model + ordered adapter identity including scale (VRAM cache key)."""
    if not lora_request:
        return []
    keys: list[str] = []
    for item in lora_request:
        name = (
            item.get("lora_name")
            or item.get("loraName")
            or item.get("name")
            or item.get("path")
        )
        if not name:
            continue
        scale = float(
            item.get("lora_scale")
            or item.get("loraScale")
            or item.get("strength")
            or item.get("scale")
            or item.get("weight")
            or 1.0
        )
        keys.append(f"{name}@{scale:.4f}")
    return keys


def _apply_loras(pipe: Any, lora_request: list[dict[str, Any]] | None) -> list[str]:
    names: list[str] = []
    if not lora_request:
        return names
    try:
        pipe.unload_lora_weights()
    except Exception:
        pass
    adapters: list[str] = []
    weights: list[float] = []
    orig = None
    peft_flags = []
    try:
        if _freya_kind(pipe) != "anima":
            try:
                import peft as _peft
                import diffusers.loaders.lora_base as _lb
                import diffusers.loaders.peft as _lp
                import diffusers.utils as _du
                import diffusers.utils.constants as _dc

                peft_flags = enable_peft_backend(_dc, _du, _lb, _lp)
                orig = _peft.inject_adapter_in_model
                if peft_inject_drops_state_dict(getattr(_peft, "__version__", "")):
                    _peft.inject_adapter_in_model = wrap_peft_inject_adapter(orig)
            except Exception:
                pass
        for i, item in enumerate(lora_request):
            name = (
                item.get("lora_name")
                or item.get("loraName")
                or item.get("name")
                or item.get("path")
                or ""
            )
            if not name:
                continue
            path = _resolve_lora_path(str(name))
            scale = float(
                item.get("lora_scale")
                or item.get("loraScale")
                or item.get("strength")
                or item.get("scale")
                or item.get("weight")
                or 1.0
            )
            adapter = f"lora_{i}"
            LOG.info("load_lora %s -> %s scale=%s", name, path, scale)
            try:
                pipe.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name=adapter)
            except Exception as e:
                msg = str(e)
                if "PEFT backend is required" in msg:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "This checkpoint pipeline cannot apply PEFT LoRAs. "
                            "Generate without a LoRA, or switch to an SDXL base. "
                            f"{e}"
                        ),
                    ) from e
                raise
            adapters.append(adapter)
            weights.append(scale)
            names.append(path.stem)
        if adapters:
            # Scaled PEFT adapters only — never fuse into weights (cached pipelines would stack).
            pipe.set_adapters(adapters, adapter_weights=weights)
    finally:
        restore_peft_backend(peft_flags)
        if orig is not None:
            import peft as _peft

            _peft.inject_adapter_in_model = orig
    return names


def _ensure_pipe(
    model: str,
    base_model: str | None,
    lora_request: list[dict[str, Any]] | None,
) -> tuple[Any, list[str]]:
    global _pipe, _loaded_model, _loaded_loras
    want_loras = _lora_cache_key(lora_request)
    same = (
        _pipe is not None
        and _loaded_model == model
        and _loaded_loras == want_loras
    )
    if same:
        return _pipe, list(_loaded_loras)
    _unload_locked()
    pipe = _load_pipeline(model, base_model)
    applied = _apply_loras(pipe, lora_request)
    _pipe = pipe
    _loaded_model = model
    _loaded_loras = want_loras
    return pipe, applied


def _norm_sampler(name: str) -> str:
    s = " ".join(name.strip().lower().replace("_", " ").split())
    return s.replace("dpmpp", "dpm++")


def _resolve_sampler(name: str | None) -> tuple[str, str, str | None]:
    """Return (applied label, kind, note).

    kind is euler_a, euler, or dpm2m_karras. Exact for Euler a, Euler, and
    DPM++ 2M Karras. Other names use the closest of those and say so.
    """
    requested = (name or "").strip()
    key = _norm_sampler(requested)
    exact = {
        "euler a": "euler_a",
        "eulera": "euler_a",
        "euler ancestral": "euler_a",
        "euler ancestral discrete": "euler_a",
        "euler": "euler",
        "euler discrete": "euler",
        "dpm++ 2m karras": "dpm2m_karras",
        "dpm++2m karras": "dpm2m_karras",
    }
    kind = exact.get(key)
    matched = kind is not None
    if kind is None:
        if "euler" in key and ("ancestral" in key or key.endswith(" a")):
            kind = "euler_a"
        elif "euler" in key:
            kind = "euler"
        elif "dpm" in key or "karras" in key:
            kind = "dpm2m_karras"
        else:
            kind = "euler_a"
    applied = {
        "euler_a": "Euler a",
        "euler": "Euler",
        "dpm2m_karras": "DPM++ 2M Karras",
    }[kind]
    note = None
    if requested and not matched:
        sched = {
            "euler_a": "EulerAncestralDiscreteScheduler",
            "euler": "EulerDiscreteScheduler",
            "dpm2m_karras": "DPMSolverMultistepScheduler",
        }[kind]
        note = f"requested {requested}; applied {applied} ({sched})"
    return applied, kind, note



def _apply_vae(pipe: Any, vae_name: str | None) -> str | None:
    """Swap the pipeline VAE for this request; restore the baked VAE otherwise."""
    global _baked_vae, _loaded_vae_key
    if _baked_vae is None:
        _baked_vae = pipe.vae
    path = resolve_vae_file(MODELS_DIR, vae_name)
    if path is None:
        raw = str(vae_name or "").strip()
        if raw and raw.lower() not in VAE_SKIP:
            LOG.warning("vae not installed: %s", vae_name)
        if pipe.vae is not _baked_vae:
            pipe.vae = _baked_vae
        _loaded_vae_key = None
        return None
    key = str(path)
    rel = str(path.relative_to(MODELS_DIR)) if path.is_relative_to(MODELS_DIR) else path.name
    if _loaded_vae_key == key and pipe.vae is not _baked_vae:
        return rel
    from diffusers import AutoencoderKL

    baked = _baked_vae or pipe.vae
    dtype = getattr(baked, "dtype", None) or getattr(pipe, "dtype", None) or _dtype()
    try:
        vae = AutoencoderKL.from_single_file(str(path), torch_dtype=dtype)
        device = getattr(pipe, "device", _device())
        vae.to(device)
        vae.eval()
        pipe.vae = vae
        _loaded_vae_key = key
        return rel
    except Exception as e:
        LOG.warning("vae load failed for %s: %s", path, e)
        if pipe.vae is not _baked_vae:
            pipe.vae = _baked_vae
        _loaded_vae_key = None
        return None



def _adetailer_refine_crop(pipe: Any, prompt: str, negative: str | None, steps: int, guidance: float, seed: int, clip_skip: int | None):
    def refine(crop, params):
        strength = float(params.get("denoising") or 0.4)
        strength = max(0.05, min(strength, 0.9))
        try:
            from diffusers import AutoPipelineForImage2Image
            i2i = AutoPipelineForImage2Image.from_pipe(pipe)
        except Exception as e:
            LOG.warning("adetailer img2img unavailable: %s", e)
            return crop
        kwargs: dict[str, Any] = {
            "image": crop,
            "strength": strength,
            "num_inference_steps": max(4, min(int(steps), 40)),
            "guidance_scale": guidance,
            "generator": _seed_generator(seed),
        }
        kwargs.update(_generation_prompt_kwargs(pipe, prompt, negative, clip_skip))
        try:
            out = i2i(**kwargs)
            return _pipe_images(out)[0]
        except Exception as e:
            LOG.warning("adetailer refine failed: %s", e)
            return crop
    return refine


def _run_adetailer(pipe: Any, image: Any, req: GenerateReq, prompt: str, steps: int, guidance: float, seed: int, clip_skip: int | None) -> tuple[Any, int]:
    params = parse_adetailer(req.adetailer or {})
    if not params:
        return image, 0
    try:
        out, n = apply_adetailer(
            image,
            params,
            detect_faces,
            _adetailer_refine_crop(pipe, prompt, req.negative_prompt, steps, guidance, seed, clip_skip),
        )
        if n:
            LOG.info("adetailer refined %s face(s) model=%s denoise=%s", n, params.get("model"), params.get("denoising"))
        else:
            LOG.info("adetailer found no faces model=%s", params.get("model"))
        return out, n
    except Exception as e:
        LOG.warning("adetailer skipped: %s", e)
        return image, 0

def _apply_scheduler(pipe: Any, sampler: str | None) -> tuple[str | None, str | None, str | None]:
    """Set a Diffusers scheduler. On failure, keep the pipeline default and record it."""
    if _freya_kind(pipe) == "anima":
        if sampler and str(sampler).strip():
            return None, None, "anima uses FlowMatch; sampler ignored"
        return None, None, None
    if not sampler or not str(sampler).strip():
        return None, None, None
    applied, kind, note = _resolve_sampler(sampler)
    try:
        from diffusers import (
            DPMSolverMultistepScheduler,
            EulerAncestralDiscreteScheduler,
            EulerDiscreteScheduler,
        )

        config = dict(pipe.scheduler.config)
        if kind == "euler_a":
            config["timestep_spacing"] = "leading"
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(config)
            sched = "EulerAncestralDiscreteScheduler"
        elif kind == "euler":
            pipe.scheduler = EulerDiscreteScheduler.from_config(config)
            sched = "EulerDiscreteScheduler"
        else:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                config,
                algorithm_type="dpmsolver++",
                use_karras_sigmas=True,
                solver_order=2,
            )
            sched = "DPMSolverMultistepScheduler"
        return applied, sched, note
    except Exception as e:
        LOG.warning("scheduler map failed for %s: %s", sampler, e)
        fallback = f"requested {sampler}; scheduler unchanged ({e})"
        return str(sampler).strip(), None, note or fallback


def _random_seed() -> int:
    return secrets.randbelow(2_147_483_646) or 1


def _strip_a1111_resource_tags(prompt: str) -> str:
    return _A1111_INLINE_TAG.sub("", prompt).rstrip()


def _sdxl_pipeline(pipe: Any) -> bool:
    return pipe.__class__.__name__ == "StableDiffusionXLPipeline"


def _needs_a1111_prompt_parse(prompt: str, negative: str | None) -> bool:
    blob = f"{prompt}\n{negative or ''}"
    return bool(_A1111_ATTENTION.search(blob))


def _compel_embeddings_type(clip_skip: int | None, sdxl: bool):
    from compel import ReturnedEmbeddingsType

    skip = max(1, int(clip_skip) if clip_skip is not None else 1)
    if skip > 1:
        if sdxl:
            return ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED
        return ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NORMALIZED
    return ReturnedEmbeddingsType.LAST_HIDDEN_STATES_NORMALIZED



def _import_compel_for_sdxl():
    try:
        from compel import CompelForSDXL
        return CompelForSDXL
    except ImportError:
        from compel.convenience_wrappers import CompelForSDXL
        return CompelForSDXL


def _encode_sdxl_prompts(pipe: Any, prompt: str, negative: str | None, clip_skip: int | None, device: Any) -> dict[str, Any]:
    """CLIP-L/G encode. clip_skip>1 uses penultimate (A1111 skip 2)."""
    skip = max(1, int(clip_skip) if clip_skip is not None else 2)
    if skip > 1:
        CompelForSDXL = _import_compel_for_sdxl()
        wrapper = CompelForSDXL(pipe, device=str(device) if device is not None else None)
        cond = wrapper(prompt, negative_prompt=negative or "")
        return {
            "prompt_embeds": cond.embeds,
            "pooled_prompt_embeds": cond.pooled_embeds,
            "negative_prompt_embeds": cond.negative_embeds,
            "negative_pooled_prompt_embeds": cond.negative_pooled_embeds,
        }
    from compel import Compel, ReturnedEmbeddingsType

    last = ReturnedEmbeddingsType.LAST_HIDDEN_STATES_NORMALIZED
    c1 = Compel(
        tokenizer=pipe.tokenizer,
        text_encoder=pipe.text_encoder,
        returned_embeddings_type=last,
        truncate_long_prompts=False,
        device=device,
    )
    c2 = Compel(
        tokenizer=pipe.tokenizer_2,
        text_encoder=pipe.text_encoder_2,
        returned_embeddings_type=last,
        requires_pooled=True,
        truncate_long_prompts=False,
        device=device,
    )
    neg = negative or ""
    left = c1([prompt, neg])
    right, pooled = c2([prompt, neg])
    if left.shape[1] != right.shape[1]:
        n = max(left.shape[1], right.shape[1])
        if left.shape[1] < n:
            pad, _ = c2([""])
            left = torch.cat([left, pad.repeat(left.shape[0], (n - left.shape[1]) // pad.shape[1], 1)], dim=1)
        if right.shape[1] < n:
            pad = c1([""])
            right = torch.cat([right, pad.repeat(right.shape[0], (n - right.shape[1]) // pad.shape[1], 1)], dim=1)
    embeds = torch.cat([left, right], dim=-1)
    return {
        "prompt_embeds": embeds[0:1],
        "pooled_prompt_embeds": pooled[0:1],
        "negative_prompt_embeds": embeds[1:2],
        "negative_pooled_prompt_embeds": pooled[1:2],
    }


def _encode_a1111_prompts(
    pipe: Any, prompt: str, negative: str | None, clip_skip: int | None
) -> dict[str, Any]:
    """Encode with Compel so (word) and (word:1.2) match A1111-style conditioning."""
    from compel import Compel

    device = getattr(pipe, "device", _device())
    if _sdxl_pipeline(pipe):
        return _encode_sdxl_prompts(pipe, prompt, negative, clip_skip, device)
    compel = Compel(
        tokenizer=pipe.tokenizer,
        text_encoder=pipe.text_encoder,
        returned_embeddings_type=_compel_embeddings_type(clip_skip, sdxl=False),
        truncate_long_prompts=False,
        device=device,
    )
    out: dict[str, Any] = {"prompt_embeds": compel(prompt)}
    if negative:
        out["negative_prompt_embeds"] = compel(negative)
    return out


def _prompt_token_diag(pipe: Any, prompt: str, negative: str | None) -> dict[str, Any]:
    """Rough token counts for SDXL dual encoders (SDXL reports the longer path)."""
    out: dict[str, Any] = {"promptChars": len(prompt), "negativeChars": len(negative or "")}
    if _freya_kind(pipe) == "anima":
        return out
    try:
        if _sdxl_pipeline(pipe):
            t1 = pipe.tokenizer(prompt, truncation=False, return_tensors="pt")
            t2 = pipe.tokenizer_2(prompt, truncation=False, return_tensors="pt")
            n1 = int(t1["input_ids"].shape[-1])
            n2 = int(t2["input_ids"].shape[-1])
            out["promptTokens"] = max(n1, n2)
            out["promptTokensClipL"] = n1
            out["promptTokensClipG"] = n2
            if negative:
                u1 = pipe.tokenizer(negative, truncation=False, return_tensors="pt")
                u2 = pipe.tokenizer_2(negative, truncation=False, return_tensors="pt")
                out["negativeTokens"] = max(int(u1["input_ids"].shape[-1]), int(u2["input_ids"].shape[-1]))
            # Compel path uses both encoders; flag when either encoder context is long.
            out["promptMayTruncate"] = n1 > 77 or n2 > 77
        else:
            t = pipe.tokenizer(prompt, truncation=False, return_tensors="pt")
            n = int(t["input_ids"].shape[-1])
            out["promptTokens"] = n
            out["promptMayTruncate"] = n > 77
            if negative:
                u = pipe.tokenizer(negative, truncation=False, return_tensors="pt")
                out["negativeTokens"] = int(u["input_ids"].shape[-1])
    except Exception as e:
        out["promptTokenError"] = str(e)
    return out


def _generation_prompt_kwargs(
    pipe: Any, prompt: str, negative: str | None, clip_skip: int | None
) -> dict[str, Any]:
    if _freya_kind(pipe) == "anima":
        kwargs: dict[str, Any] = {"prompt": prompt}
        if negative:
            kwargs["negative_prompt"] = negative
        return kwargs
    skip = int(clip_skip) if clip_skip is not None else 1
    use_compel = _sdxl_pipeline(pipe) or _needs_a1111_prompt_parse(prompt, negative) or skip > 1
    if use_compel:
        try:
            return _encode_a1111_prompts(pipe, prompt, negative, clip_skip)
        except Exception as e:
            LOG.warning("compel encode failed (%s); using raw prompt strings", e)
    kwargs: dict[str, Any] = {"prompt": prompt}
    if negative:
        kwargs["negative_prompt"] = negative
    return kwargs


def _call_pipe(pipe: Any, kwargs: dict[str, Any], clip_skip: int | None) -> tuple[Any, bool]:
    """Pass clip_skip when the pipeline accepts it. Never fail the generate over it."""
    if kwargs.get("prompt_embeds") is not None:
        skip = int(clip_skip) if clip_skip is not None else 0
        return pipe(**kwargs), skip > 1
    skip = int(clip_skip) if clip_skip is not None else 0
    if skip <= 1 or _freya_kind(pipe) == "anima":
        return pipe(**kwargs), False
    trial = dict(kwargs)
    trial["clip_skip"] = skip
    try:
        out = pipe(**trial)
        return out, True
    except TypeError as e:
        LOG.warning("clip_skip unsupported, stored only: %s", e)
    except Exception as e:
        msg = str(e).lower()
        if "clip_skip" in msg or "unexpected keyword" in msg:
            LOG.warning("clip_skip rejected, stored only: %s", e)
        else:
            raise
    return pipe(**kwargs), False


def _pipe_images(out: Any) -> list:
    images = getattr(out, "images", None)
    if images:
        return list(images)
    if isinstance(out, dict) and out.get("images"):
        return list(out["images"])
    raise HTTPException(
        status_code=500,
        detail=f"pipeline returned no images: {type(out)}",
    )


def _guidance(req: GenerateReq) -> float:
    if req.guidance_scale is not None:
        return float(req.guidance_scale)
    if req.cfg is not None:
        return float(req.cfg)
    return DEFAULT_GUIDANCE


@app.get("/health")
def health() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    vram = None
    if cuda:
        try:
            free, total = torch.cuda.mem_get_info()
            vram = {
                "usedMiB": int((total - free) / (1024 * 1024)),
                "totalMiB": int(total / (1024 * 1024)),
            }
        except Exception:
            vram = None
    return {
        "ok": True,
        "engine": "diffusers",
        "cuda": cuda,
        "device": _device(),
        "loadedInVram": _pipe is not None,
        "model": _loaded_model,
        "loras": list(_loaded_loras),
        "keepLoaded": KEEP_LOADED,
        "modelsDir": str(MODELS_DIR),
        "vram": vram,
    }


@app.post("/v1/unload")
def unload() -> dict[str, Any]:
    with _lock:
        _unload_locked()
    return {"ok": True, "loadedInVram": False}


@app.post("/v1/generate_gif")
def generate_gif(req: GenerateReq) -> JSONResponse:
    """Multi-frame SDXL animation → GIF (local motion path for gif modality)."""
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt is required")
    model = (req.model or "").strip()
    if not model:
        raise HTTPException(status_code=400, detail="model is required")
    frames = max(2, min(int(req.frames or 6), 12))
    width, height = _parse_size(req.size or "768x768")
    # Keep GIF frames modest for VRAM/time.
    width = min(width, 768)
    height = min(height, 768)
    steps = min(req.steps or 15, 20)
    guidance = _guidance(req)
    base_seed = int(req.seed if req.seed is not None else _random_seed()) & 0xFFFFFFFF
    device = _device()
    clip_skip = req.clip_skip

    with _lock:
        try:
            pipe, lora_names = _ensure_pipe(model, req.base_model, req.lora_request)
            vae_applied = _apply_vae(pipe, req.vae)
            applied, scheduler, sampler_note = _apply_scheduler(pipe, req.sampler)
            images = []
            clip_applied = False
            for i in range(frames):
                gen = _seed_generator((base_seed + i * 17) & 0xFFFFFFFF)
                kwargs: dict[str, Any] = {
                    "num_inference_steps": steps,
                    "guidance_scale": guidance,
                    "width": width,
                    "height": height,
                    "generator": gen,
                }
                kwargs.update(
                    _generation_prompt_kwargs(pipe, req.prompt, req.negative_prompt, clip_skip)
                )
                out, used_clip = _call_pipe(pipe, kwargs, clip_skip)
                clip_applied = clip_applied or used_clip
                images.append(_pipe_images(out)[0])
            buf = io.BytesIO()
            images[0].save(
                buf,
                format="GIF",
                save_all=True,
                append_images=images[1:],
                duration=120,
                loop=0,
            )
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            if not KEEP_LOADED:
                _unload_locked()
            return JSONResponse(
                {
                    "data": [{"b64_json": b64, "seed": base_seed}],
                    "model": model,
                    "loras": lora_names,
                    "engine": "diffusers",
                    "format": "gif",
                    "frames": frames,
                    "stub": False,
                    "mime": "image/gif",
                    "seed": base_seed,
                    "steps": steps,
                    "guidance_scale": guidance,
                    "cfg": guidance,
                    "sampler": req.sampler or applied,
                    "scheduler": scheduler,
                    "samplerNote": sampler_note,
                    "clipSkip": clip_skip,
                    "vae": vae_applied,
                    "adetailerApplied": 0,
                    "clipSkipApplied": clip_applied,
                    "quantity": 1,
                    "width": width,
                    "height": height,
                }
            )
        except HTTPException:
            raise
        except Exception as e:
            LOG.exception("gif generate failed")
            _unload_locked()
            raise HTTPException(status_code=500, detail=f"gif generate failed: {e}") from e


@app.post("/v1/generate")
def generate(req: GenerateReq) -> JSONResponse:
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt is required")
    model = (req.model or "").strip()
    if not model:
        raise HTTPException(status_code=400, detail="model is required")

    prompt = req.prompt.strip()
    if req.lora_request:
        cleaned = _strip_a1111_resource_tags(prompt)
        if cleaned != prompt:
            LOG.info(
                "stripped inline lora tags from prompt (%d -> %d chars)",
                len(prompt),
                len(cleaned),
            )
            prompt = cleaned

    width, height = _parse_size(req.size)
    steps = max(1, min(int(req.steps or DEFAULT_STEPS), 80))
    guidance = _guidance(req)
    quantity = max(1, min(int(req.quantity or req.n or 1), 4))
    base_seed = int(req.seed if req.seed is not None else _random_seed()) & 0xFFFFFFFF
    device = _device()
    clip_skip = req.clip_skip

    with _lock:
        try:
            pipe, lora_names = _ensure_pipe(model, req.base_model, req.lora_request)
            vae_applied = _apply_vae(pipe, req.vae)
            applied, scheduler, sampler_note = _apply_scheduler(pipe, req.sampler)
            data = []
            clip_applied = False
            ad_n = 0
            for i in range(quantity):
                seed_i = (base_seed + i) & 0xFFFFFFFF
                generator = _seed_generator(seed_i)
                kwargs: dict[str, Any] = {
                    "num_inference_steps": steps,
                    "guidance_scale": guidance,
                    "width": width,
                    "height": height,
                    "generator": generator,
                }
                kwargs.update(
                    _generation_prompt_kwargs(pipe, prompt, req.negative_prompt, clip_skip)
                )
                LOG.info(
                    "generate model=%s size=%sx%s steps=%s guidance=%s sampler=%s clip_skip=%s seed=%s i=%s loras=%s",
                    model,
                    width,
                    height,
                    steps,
                    guidance,
                    applied or req.sampler,
                    clip_skip,
                    seed_i,
                    i,
                    lora_names,
                )
                out, used_clip = _call_pipe(pipe, kwargs, clip_skip)
                clip_applied = clip_applied or used_clip
                image = _pipe_images(out)[0]
                image, ad_n = _run_adetailer(
                    pipe, image, req, prompt, steps, guidance, seed_i, clip_skip
                )
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                data.append({"b64_json": b64, "seed": seed_i})
            prompt_diag = _prompt_token_diag(pipe, prompt, req.negative_prompt)
            if not KEEP_LOADED:
                _unload_locked()
            return JSONResponse(
                {
                    "data": data,
                    "model": model,
                    "loras": lora_names,
                    "engine": "diffusers",
                    "stub": False,
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "guidance_scale": guidance,
                    "cfg": guidance,
                    "sampler": req.sampler or applied,
                    "scheduler": scheduler,
                    "samplerNote": sampler_note,
                    "clipSkip": clip_skip,
                    "clipSkipApplied": clip_applied,
                    "vae": vae_applied,
                    "seed": base_seed,
                    "quantity": quantity,
                    "negative_prompt": req.negative_prompt,
                    "workerPrompt": prompt if prompt != req.prompt.strip() else None,
                    "promptEncoding": (
                        "anima"
                        if _freya_kind(pipe) == "anima"
                        else ("compel-sdxl" if _sdxl_pipeline(pipe) else "compel-sd15")
                    ),
                    **prompt_diag,
                }
            )
        except HTTPException:
            raise
        except Exception as e:
            LOG.exception("generate failed")
            _unload_locked()
            raise HTTPException(status_code=500, detail=f"generate failed: {e}") from e


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("FREYA_ENGINE_LOG", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    host = os.environ.get("FREYA_ENGINE_HOST", "127.0.0.1")
    port = int(os.environ.get("FREYA_ENGINE_PORT", "8092"))
    LOG.info(
        "freya diffusers engine listening on %s:%s models=%s cuda=%s keep_loaded=%s",
        host,
        port,
        MODELS_DIR,
        torch.cuda.is_available(),
        KEEP_LOADED,
    )
    if torch.cuda.is_available():
        LOG.info("GPU: %s", torch.cuda.get_device_name(0))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
