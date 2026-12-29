"""Map A1111 VAE names onto files under models/vae."""

from __future__ import annotations

from pathlib import Path

VAE_SKIP = {"", "automatic", "none", "baked vae", "bakedvae"}


def resolve_vae_file(models_dir: Path, name: str | None) -> Path | None:
    raw = str(name or "").strip()
    if not raw or raw.lower() in VAE_SKIP:
        return None
    root = Path(models_dir).resolve()
    vae_dir = (root / "vae").resolve()
    candidate = Path(raw)
    if candidate.is_absolute():
        path = candidate.resolve()
    else:
        rel = raw.replace("\\", "/").lstrip("/")
        if rel.lower().startswith("vae/"):
            path = (root / rel).resolve()
        else:
            path = (vae_dir / Path(rel).name).resolve()
    try:
        path.relative_to(vae_dir)
    except ValueError:
        return None
    if path.is_file():
        return path
    return None
