"""Loading the model's matrices (docs/PROTOCOL.md §1 — the objects).

Two ways to get the weights, both giving the same arrays:

1. transformers + torch (the normal path now that they are dependencies);
2. an HTTP range request against the safetensors file on Hugging Face, which
   downloads only the two matrices we need (about 157 MB instead of 548 MB).
   This is the no-torch fallback.

The three arrays are cached in ``data/cache/`` so that every later step is offline.

The dictionary is ``wte`` (``model.transformer.wte.weight``), never ``hidden_states[0]``
of a forward pass — that one already contains the positional vector (docs/PROTOCOL.md §1).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MODEL_ID = "openai-community/gpt2"
ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
_SAFETENSORS_URL = f"https://huggingface.co/{MODEL_ID}/resolve/main/model.safetensors"
_VOCAB_URL = f"https://huggingface.co/{MODEL_ID}/resolve/main/vocab.json"

_CACHE_FILES = {"wte": "wte.npy", "wpe": "wpe.npy", "vocab": "vocab.json"}


def torch_available() -> bool:
    """True when transformers and torch import; decides which loading path is used."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _cache_paths(cache_dir: Path) -> dict[str, Path]:
    return {k: cache_dir / v for k, v in _CACHE_FILES.items()}


def _load_cached(cache_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]] | None:
    paths = _cache_paths(cache_dir)
    if not all(p.exists() for p in paths.values()):
        return None
    wte = np.load(paths["wte"])
    wpe = np.load(paths["wpe"])
    with open(paths["vocab"], encoding="utf-8") as f:
        vocab = json.load(f)
    return wte, wpe, vocab


def _save_cache(cache_dir: Path, wte: np.ndarray, wpe: np.ndarray, vocab: dict[str, int]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = _cache_paths(cache_dir)
    np.save(paths["wte"], np.ascontiguousarray(wte, dtype=np.float32))
    np.save(paths["wpe"], np.ascontiguousarray(wpe, dtype=np.float32))
    with open(paths["vocab"], "w", encoding="utf-8") as f:
        json.dump(vocab, f)


def _load_via_transformers() -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained(MODEL_ID)
    tok = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    wte = model.transformer.wte.weight.detach().cpu().numpy()
    wpe = model.transformer.wpe.weight.detach().cpu().numpy()
    return wte, wpe, tok.get_vocab()


def _range_get(url: str, start: int, end: int) -> bytes:
    import requests

    r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=600)
    r.raise_for_status()
    return r.content


def _load_via_range_request() -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Read only ``wte.weight`` and ``wpe.weight`` out of the safetensors file (no torch needed)."""
    import requests

    vocab = requests.get(_VOCAB_URL, timeout=120).json()
    header_len = struct.unpack("<Q", _range_get(_SAFETENSORS_URL, 0, 7))[0]
    header = json.loads(_range_get(_SAFETENSORS_URL, 8, 8 + header_len - 1))
    data_start = 8 + header_len
    arrays = {}
    for key, name in (("wte", "wte.weight"), ("wpe", "wpe.weight")):
        info = header[name]
        s, e = info["data_offsets"]
        raw = _range_get(_SAFETENSORS_URL, data_start + s, data_start + e - 1)
        arrays[key] = np.frombuffer(raw, dtype=np.float32).reshape(info["shape"]).copy()
    return arrays["wte"], arrays["wpe"], vocab


def load_wte_wpe_vocab(
    cache_dir: Path | None = None, prefer: str = "auto"
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return ``(wte, wpe, vocab)``: wte is 50257×768, wpe is 1024×768, both float32.

    ``prefer`` is ``"auto"`` (transformers if importable, else range request), ``"transformers"`` or ``"range"``.
    The result is cached in ``data/cache/``; a cached copy is used whatever ``prefer`` says.
    """
    cache_dir = CACHE_DIR if cache_dir is None else Path(cache_dir)
    cached = _load_cached(cache_dir)
    if cached is not None:
        return cached
    use_torch = torch_available() if prefer == "auto" else prefer == "transformers"
    wte, wpe, vocab = _load_via_transformers() if use_torch else _load_via_range_request()
    _save_cache(cache_dir, wte, wpe, vocab)
    return _load_cached(cache_dir)  # type: ignore[return-value]


def pick_device() -> str:
    """MPS on the Mac when available, else CPU (docs/PROTOCOL.md §9: float32, eval mode)."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model_and_tokenizer(device: str | None = None):
    """GPT-2-small in eval mode (float32) on ``device`` plus its fast tokenizer.

    Needs torch + transformers; the hidden-state capture (docs/PROTOCOL.md §6) is the only consumer.
    """
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    device = pick_device() if device is None else device
    model = GPT2LMHeadModel.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.eval()
    model.to(device)
    tok = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    return model, tok
