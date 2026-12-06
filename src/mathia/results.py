"""Result files: JSON schema v1 with provenance; flat loading (docs/PROTOCOL.md §9, §8).

Every result JSON records what produced it (git commit, date, library versions), the source, form,
band, template, layer(s), range, m, d, centring stats, trials, seed and the smoke flag. Smoke runs
carry ``"smoke": true`` and a ``_smoke`` file suffix and never enter tables or figures.
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = 1
ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "experiments" / "results"

REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "fits": (
        "schema",
        "kind",
        "source",
        "form",
        "band",
        "template",
        "layer",
        "layers",
        "model_id",
        "range",
        "m",
        "d",
        "centring",
        "trials",
        "seed",
        "smoke",
        "provenance",
        "models",
    ),
    "inventory": ("schema", "kind", "model_id", "smoke", "provenance", "inventory"),
    "cosine": (
        "schema",
        "kind",
        "source",
        "form",
        "band",
        "model_id",
        "range",
        "m",
        "d",
        "centring",
        "smoke",
        "provenance",
        "gaps",
        "mean_cos",
        "counts",
    ),
    "validation": (
        "schema",
        "kind",
        "source",
        "form",
        "band",
        "template",
        "layer",
        "layers",
        "model_id",
        "range",
        "m",
        "d",
        "centring",
        "trials",
        "seed",
        "smoke",
        "provenance",
        "models",
        "validation",
    ),
}
FLAT_COLUMNS = [
    "file",
    "source",
    "form",
    "band",
    "template",
    "layer",
    "model",
    "k",
    "m",
    "ve",
    "ve_std",
    "null_mean",
    "null_sd",
    "null_p95",
    "null_p99",
    "analytic_null",
    "above_chance",
    "note",
    "trials",
    "seed",
    "smoke",
]


def _version(name: str) -> str:
    try:
        module = __import__(name)
    except ImportError:
        return "not installed"
    return str(getattr(module, "__version__", "unknown"))


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def provenance() -> dict:
    return {
        "git_commit": git_commit(),
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": _version("numpy"),
        "torch": _version("torch"),
        "transformers": _version("transformers"),
    }


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def result_path(name: str, smoke: bool = False, results_dir: Path | None = None) -> Path:
    """``experiments/results/<name>.json`` or ``<name>_smoke.json``."""
    d = RESULTS_DIR if results_dir is None else Path(results_dir)
    return d / (f"{name}_smoke.json" if smoke else f"{name}.json")


def write_result(path: str | Path, payload: dict) -> Path:
    """Validate the required keys for ``payload["kind"]`` and write pretty, sorted JSON."""
    kind = payload.get("kind", "fits")
    if kind not in REQUIRED_KEYS:
        raise ValueError(f"unknown result kind {kind!r}")
    missing = [k for k in REQUIRED_KEYS[kind] if k not in payload]
    if missing:
        raise ValueError(f"result payload is missing keys: {missing}")
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    return path


def load_result(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def base_payload(
    *,
    kind: str,
    source: str,
    form: str | None,
    band: str | None,
    template: str | None,
    layer: int | None,
    layers: list[int] | None,
    model_id: str,
    rng: tuple[int, int] | list[int],
    m: int,
    d: int,
    centring: dict | None,
    trials: int,
    seed: int,
    smoke: bool,
) -> dict:
    """The shared header of every fits/validation result."""
    return {
        "schema": SCHEMA,
        "kind": kind,
        "source": source,
        "form": form,
        "band": band,
        "template": template,
        "layer": layer,
        "layers": layers,
        "model_id": model_id,
        "range": list(rng),
        "m": m,
        "d": d,
        "centring": centring,
        "trials": trials,
        "seed": seed,
        "smoke": smoke,
        "provenance": provenance(),
    }


def _rows_from_models(header: dict, layer, models: dict, file: str) -> list[dict]:
    rows = []
    for name, stats in models.items():
        rows.append(
            {
                "file": file,
                "source": header.get("source"),
                "form": header.get("form"),
                "band": header.get("band"),
                "template": header.get("template"),
                "layer": layer,
                "model": name,
                "k": stats.get("k"),
                "m": stats.get("m", header.get("m")),
                "ve": stats.get("ve"),
                "ve_std": stats.get("ve_std"),
                "null_mean": stats.get("null_mean"),
                "null_sd": stats.get("null_sd"),
                "null_p95": stats.get("null_p95"),
                "null_p99": stats.get("null_p99"),
                "analytic_null": stats.get("analytic_null"),
                "above_chance": stats.get("above_chance"),
                "note": stats.get("note", ""),
                "trials": header.get("trials"),
                "seed": header.get("seed"),
                "smoke": bool(header.get("smoke", False)) or file.endswith("_smoke.json"),
            }
        )
    return rows


def load_results(results_dir: str | Path | None = None, include_smoke: bool = False) -> pd.DataFrame:
    """One row per (file, layer, model) across every fits/validation JSON in the directory (docs/PROTOCOL.md §8)."""
    d = RESULTS_DIR if results_dir is None else Path(results_dir)
    rows: list[dict] = []
    for path in sorted(d.glob("*.json")):
        payload = load_result(path)
        if payload.get("kind", "fits") not in ("fits", "validation"):
            continue
        smoke = bool(payload.get("smoke", False)) or path.name.endswith("_smoke.json")
        if smoke and not include_smoke:
            continue
        if payload.get("layers"):
            for layer_key, block in payload["layer_results"].items():
                rows.extend(_rows_from_models(payload, int(layer_key), block["models"], path.name))
        else:
            rows.extend(_rows_from_models(payload, payload.get("layer"), payload["models"], path.name))
    df = pd.DataFrame(rows, columns=FLAT_COLUMNS)
    return df
