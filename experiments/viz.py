"""Figures 1–9 and the headline figures from result and fitted files (docs/PROTOCOL.md §7): python -m experiments.viz [--only fig3]

The headline figures (``main_*``) redraw a part of Figs. 3, 4, 6, 7 and 8: three
rules, the space form, template A, layers 0 to 11 (``mathia.headline``). The number line and the wheel use
the ranges of the scores (10–99, and all the numbers); their data for 10–99 come from
``experiments/fit_drawings.py``. They print no score: the scores are in the tables.

Every figure regenerates from ``experiments/results/*.json`` and ``data/fitted/*.npz``; Fig. 2 alone reads the
cached ``wte`` through ``mathia.weights`` and the same centring code. PNG at 200 dpi plus PDF, readable at 14 cm.
Smoke result files are never read. The palette lives here once (PALETTE), one fixed colour per model.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from mathia.features import MODEL_ORDER, PERIODS  # noqa: E402
from mathia.headline import (  # noqa: E402
    MAIN_BANDS,
    MAIN_DRAWING_BAND,
    MAIN_FORM,
    MAIN_LABELS,
    MAIN_LAYERS,
    MAIN_MODELS,
    MAIN_TEMPLATE,
    MAIN_THEORY_EXAMPLE,
    MAIN_WHEEL_LAYERS,
)
from mathia.results import RESULTS_DIR, load_result, load_results  # noqa: E402
from mathia.sweep import TEMPLATES  # noqa: E402
from mathia.weights import ROOT  # noqa: E402

FITTED_DIR = ROOT / "data" / "fitted"
FIGURES_DIR = ROOT / "outputs" / "figures"

# Okabe–Ito, colour-blind safe; one fixed colour per model in every figure (docs/PROTOCOL.md §7).
PALETTE: dict[str, str] = {
    "linear": "#0072B2",
    "log": "#56B4E9",
    "digits": "#7F7F7F",
    "period_2": "#E69F00",
    "period_5": "#D55E00",
    "period_10": "#009E73",
    "period_100": "#CC79A7",
    "helix_linear": "#000000",
    "helix_log": "#000000",
}
LINESTYLE: dict[str, str] = {name: "-" for name in MODEL_ORDER}
LINESTYLE["helix_log"] = "--"
LABELS: dict[str, str] = {
    "linear": "linear",
    "log": "log",
    "digits": "digits (control)",
    "period_2": "period 2",
    "period_5": "period 5",
    "period_10": "period 10",
    "period_100": "period 100",
    "helix_linear": "helix-linear",
    "helix_log": "helix-log",
}
NULL_GREY = "#BBBBBB"
DPI = 200
WIDTH = 14 / 2.54  # 14 cm in inches; figures are drawn at 1× or 1.6× this and downscaled in print

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
    }
)


def save(fig, name: str, out_dir: Path, dpi: int = DPI) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def _npz(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _wheel_colours(residue: np.ndarray, T: int):
    if T <= 10:
        return plt.get_cmap("tab10")(residue % 10), None
    return residue, "viridis"


def _draw_wheel(ax, W: np.ndarray, n: np.ndarray, T: int, spokes: bool = True, size: float = 9):
    residue = (n.astype(int) % T).astype(int)
    colours, cmap = _wheel_colours(residue, T)
    ax.scatter(W[:, 0], W[:, 1], c=colours, cmap=cmap, s=size, linewidths=0)
    if spokes and T <= 10:
        for r in range(T):
            pts = W[residue == r]
            if len(pts):
                c = pts.mean(axis=0)
                ax.plot([0, c[0]], [0, c[1]], color=plt.get_cmap("tab10")(r % 10), lw=0.8, alpha=0.8)
                ax.annotate(
                    str(r),
                    c * 1.12,
                    ha="center",
                    va="center",
                    fontsize=6,
                    color=plt.get_cmap("tab10")(r % 10),
                )
    ax.axhline(0, color="#DDDDDD", lw=0.5, zorder=0)
    ax.axvline(0, color="#DDDDDD", lw=0.5, zorder=0)
    lim = 1.3 * float(np.percentile(np.abs(W), 98))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)


# --- Fig. 1 --------------------------------------------------------------------------------------


def fig1_wpe_validation(results_dir: Path, fitted_dir: Path, out_dir: Path):
    path = results_dir / "wpe.json"
    q = _npz(fitted_dir / "wpe_Tstar.npz")
    if not path.exists() or q is None:
        return None
    v = load_result(path)["validation"]
    T, ve = np.array(v["scan"]["T"]), np.array(v["scan"]["ve"])
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH * 1.6, WIDTH * 0.55),
        gridspec_kw={"width_ratios": [1.3, 1, 1]},
        constrained_layout=True,
    )
    ax = axes[0]
    ax.plot(T, 100 * ve, color=PALETTE["helix_linear"], lw=1.2)
    ax.axhline(
        100 * v["ve_pca3"],
        color=PALETTE["digits"],
        ls="--",
        lw=1,
        label=f"PCA-3 ceiling ({100 * v['ve_pca3']:.0f} %)",
    )
    ax.axhline(100 * v["null_star"]["null_p99"], color=NULL_GREY, lw=1, label="null p99 (k = 3)")
    ax.axvline(v["T_star"], color=PALETTE["period_10"], lw=0.8, ls=":")
    ax.plot(
        [v["T_star"]],
        [100 * v["ve_star"]],
        "o",
        color=PALETTE["period_10"],
        ms=4,
        label=f"T* = {v['T_star']:.0f}, VE = {100 * v['ve_star']:.0f} %",
    )
    ax.set_xscale("log")
    ax.set_xlabel("period T (positions per turn)")
    ax.set_ylabel("variance explained (%)")
    ax.set_title("(a) VE of {n, cos, sin} against the period T")
    ax.legend(loc="upper left", frameon=False)
    ax = axes[1]
    W, n = q["wheel"], q["n"]
    sc = ax.scatter(W[:, 0], W[:, 1], c=n, cmap="viridis", s=4, linewidths=0)
    ax.set_aspect("equal")
    ax.set_title("(b) the ring: the fitted plane at T*")
    ax.set_xlabel("plane axis 1")
    ax.set_ylabel("plane axis 2")
    ax = axes[2]
    ax.scatter(n, q["axis"], c=n, cmap="viridis", s=4, linewidths=0)
    ax.set_title("(c) the axis: projection on the n direction")
    ax.set_xlabel("position n")
    ax.set_ylabel("projection")
    fig.colorbar(sc, ax=axes[1:], shrink=0.8, pad=0.02, label="position")
    return save(fig, "fig1_wpe_validation", out_dir)


# --- Fig. 2 --------------------------------------------------------------------------------------


def fig2_dims_peek(results_dir: Path, fitted_dir: Path, out_dir: Path):
    from mathia.features import log as log_feature
    from mathia.features import trig
    from mathia.fit import per_coordinate_r2
    from mathia.inventory import clean_range
    from mathia.vectors import centre, rows_for_numbers
    from mathia.weights import CACHE_DIR, load_wte_wpe_vocab

    if not (CACHE_DIR / "wte.npy").exists():
        return None
    wte, _, vocab = load_wte_wpe_vocab()
    lo, hi = clean_range(vocab, "bare")
    n = np.arange(lo, hi + 1)
    Yc, _ = centre(rows_for_numbers(wte, vocab, n, "bare"))
    r2_log = per_coordinate_r2(log_feature(n), Yc)
    r2_t10 = per_coordinate_r2(trig(n, 10), Yc)
    picks = [(int(i), "log", r2_log[i]) for i in np.argsort(-r2_log)[:2]] + [
        (int(i), "period 10", r2_t10[i]) for i in np.argsort(-r2_t10)[:2]
    ]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH * 1.2, WIDTH * 0.8))
    for ax, (d, kind, score) in zip(axes.ravel(), picks, strict=True):
        colour = PALETTE["log"] if kind == "log" else PALETTE["period_10"]
        ax.plot(n, Yc[:, d], lw=0.6, color=colour, alpha=0.8)
        ax.scatter(n, Yc[:, d], s=3, color=colour, linewidths=0)
        ax.axhline(0, color="#CCCCCC", lw=0.5)
        ax.axvline(100, color="#CCCCCC", lw=0.5, ls=":")
        ax.set_title(f"coordinate {d}: most {kind}-shaped (R² = {score:.2f})")
        ax.set_xlabel("n")
        ax.set_ylabel("value (centred)")
        if kind == "period 10":
            ax.set_xlim(0, 60)
    fig.suptitle(f"wte, bare form, n = {lo}..{hi}: one coordinate at a time, no fitting", fontsize=9)
    fig.tight_layout()
    return save(fig, "fig2_dims_peek", out_dir)


# --- Fig. 3 --------------------------------------------------------------------------------------


def fig3_numberline(results_dir: Path, fitted_dir: Path, out_dir: Path):
    panels = [(b, _npz(fitted_dir / f"wte_bare_{b}.npz")) for b in ("band0-99", "full")]
    panels = [(b, q) for b, q in panels if q is not None]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH * 0.8 * len(panels), WIDTH * 0.55), squeeze=False)
    for ax, (_band, q) in zip(axes[0], panels, strict=True):
        n = q["n"]
        ax.scatter(n, q["proj_linear"], s=6, color=PALETTE["linear"], linewidths=0, alpha=0.8)
        ax.plot(
            n,
            q["fit_linear"],
            color=PALETTE["linear"],
            lw=1.2,
            label=f"linear direction, VE = {100 * float(q['ve_linear']):.1f} %",
        )
        ax.scatter(n, q["proj_log"], s=6, color=PALETTE["log"], linewidths=0, alpha=0.8, marker="s")
        ax.plot(
            n,
            q["fit_log"],
            color=PALETTE["log"],
            lw=1.2,
            label=f"log direction, VE = {100 * float(q['ve_log']):.1f} %",
        )
        lo, hi = int(n.min()), int(n.max())
        ax.set_title(f"wte bare, n = {lo}..{hi}")
        ax.set_xlabel("n")
        ax.set_ylabel("projection on the fitted direction")
        ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return save(fig, "fig3_numberline", out_dir)


# --- Fig. 4 --------------------------------------------------------------------------------------


def fig4_lastdigit_wheel(results_dir: Path, fitted_dir: Path, out_dir: Path):
    q = _npz(fitted_dir / "wte_bare_band0-99.npz")
    if q is None:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, WIDTH))
    for ax, T in zip(axes.ravel(), PERIODS, strict=True):
        _draw_wheel(ax, q[f"wheel_{T}"], q["n"], T)
        ax.set_title(f"T = {T}: VE = {100 * float(q[f've_period_{T}']):.1f} %, colour = n mod {T}")
    fig.suptitle("wte bare, n = 0..99, projected on the fitted plane of each circle", fontsize=9)
    fig.tight_layout()
    return save(fig, "fig4_lastdigit_wheel", out_dir)


# --- Fig. 5 --------------------------------------------------------------------------------------


def fig5_ve_by_model(results_dir: Path, fitted_dir: Path, out_dir: Path):
    df = load_results(results_dir)
    wte = df[df["source"] == "wte"]
    if wte.empty:
        return None
    forms = [f for f in ("bare", "space") if not wte[wte["form"] == f].empty]
    fig, axes = plt.subplots(
        1, len(forms), figsize=(WIDTH * 0.85 * len(forms), WIDTH * 0.55), squeeze=False, sharey=True
    )
    band_order = ["full", "band10-99", "band100-hi"]
    hatches = {"full": "", "band10-99": "//", "band100-hi": ".."}
    for ax, form in zip(axes[0], forms, strict=True):
        sub = wte[wte["form"] == form]
        bands = [b for b in band_order if b in set(sub["band"])]
        width = 0.8 / len(bands)
        for j, band in enumerate(bands):
            for i, model in enumerate(MODEL_ORDER):
                row = sub[(sub["band"] == band) & (sub["model"] == model)]
                x = i + (j - (len(bands) - 1) / 2) * width
                if row.empty:
                    continue
                r = row.iloc[0]
                ax.bar(
                    x,
                    100 * r["ve"],
                    width=width * 0.95,
                    color=PALETTE[model],
                    hatch=hatches[band],
                    edgecolor="white",
                    linewidth=0.3,
                )
                ax.plot(
                    [x - width * 0.45, x + width * 0.45], [100 * r["null_p99"]] * 2, color="#333333", lw=1
                )
                if r["note"]:
                    ax.annotate("†", (x, 100 * r["ve"]), ha="center", va="bottom", fontsize=7)
        m_by_band = {b: int(sub[sub["band"] == b]["m"].iloc[0]) for b in bands}
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([LABELS[m] for m in MODEL_ORDER], rotation=35, ha="right")
        ax.set_title(f"wte, {form} form")
        ax.set_ylabel("variance explained (%)")
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor="#888888", hatch=hatches[b], edgecolor="white")
            for b in bands
        ]
        labels = [f"{b} (m = {m_by_band[b]})" for b in bands]
        handles.append(Line2D([0], [0], color="#333333", lw=1))
        labels.append("null p99")
        ax.legend(handles, labels, frameon=False, loc="upper left")
    fig.tight_layout()
    return save(fig, "fig5_ve_by_model", out_dir)


# --- Fig. 6 --------------------------------------------------------------------------------------


def fig6_cosine_by_gap(results_dir: Path, fitted_dir: Path, out_dir: Path):
    curves = {}
    for form in ("bare", "space"):
        p = results_dir / f"cosine_gap_wte_{form}.json"
        if p.exists():
            curves[form] = load_result(p)
    if "bare" not in curves:
        return None
    fig, ax = plt.subplots(figsize=(WIDTH * 1.2, WIDTH * 0.5))
    for form, style in (
        ("space", {"color": "#9ECAE1", "lw": 1, "alpha": 0.9}),
        ("bare", {"color": PALETTE["linear"], "lw": 1.4}),
    ):
        if form not in curves:
            continue
        c = curves[form]
        g = np.array(c["gaps"])
        y = np.array([np.nan if v is None else v for v in c["mean_cos"]])
        ax.plot(g, y, label=f"{form} form (n = {c['range'][0]}..{c['range'][1]})", **style)
    gmax = int(max(np.max(c["gaps"]) for c in curves.values()))
    for k in range(10, gmax + 1, 10):
        ax.axvline(k, color="#EEEEEE", lw=0.6, zorder=0)
    ax.set_xticks(range(0, gmax + 1, 10))
    ax.set_xlabel("gap g")
    ax.set_ylabel("mean cosine between n and n + g")
    ax.set_title("cosine similarity by gap on the centred wte rows (no fitting)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return save(fig, "fig6_cosine_by_gap", out_dir)


# --- Fig. 7 --------------------------------------------------------------------------------------


def fig7_structure_vs_depth(results_dir: Path, fitted_dir: Path, out_dir: Path):
    df = load_results(results_dir)
    hid = df[df["source"] == "hidden"]
    if hid.empty:
        return None
    bands = [b for b in ("full", "band10-99") if b in set(hid["band"])]
    fig, axes = plt.subplots(
        1, len(bands), figsize=(WIDTH * 0.9 * len(bands), WIDTH * 0.6), squeeze=False, sharey=True
    )
    for ax, band in zip(axes[0], bands, strict=True):
        sub = hid[hid["band"] == band]
        layers = sorted(sub["layer"].dropna().astype(int).unique())
        p99 = sub.groupby("layer")["null_p99"].max().reindex(layers).values
        ax.fill_between(
            layers, 0, 100 * p99, color=NULL_GREY, alpha=0.5, lw=0, label="null p99 (largest model)"
        )
        for template in ("A", "B"):
            t = sub[sub["template"] == template]
            if t.empty:
                continue
            for model in MODEL_ORDER:
                r = t[t["model"] == model].sort_values("layer")
                if r.empty:
                    continue
                ax.plot(
                    r["layer"],
                    100 * r["ve"],
                    color=PALETTE[model],
                    ls=LINESTYLE[model],
                    lw=(1.6 if model.startswith("helix") else 1.1) * (1 if template == "A" else 0.7),
                    marker="o" if template == "A" else "s",
                    ms=2.5,
                    alpha=1 if template == "A" else 0.45,
                )
        m = int(sub["m"].iloc[0])
        ax.set_title(f"{band} (m = {m})")
        ax.set_xlabel("layer ℓ")
        ax.set_xticks(layers)
        ax.set_ylabel("variance explained (%)")
    handles = [
        Line2D([0], [0], color=PALETTE[m], ls=LINESTYLE[m], lw=1.6 if m.startswith("helix") else 1.1)
        for m in MODEL_ORDER
    ]
    labels = [LABELS[m] for m in MODEL_ORDER]
    handles += [
        Line2D([0], [0], color="#555555", marker="o", ms=3, lw=1),
        Line2D([0], [0], color="#555555", marker="s", ms=3, lw=0.7, alpha=0.45),
        plt.Rectangle((0, 0), 1, 1, color=NULL_GREY, alpha=0.5),
    ]
    labels += [
        'template A "The number n" (round, full colour)',
        'template B "x = n" (square, faint)',
        "null p99",
    ]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)
    fig.tight_layout()
    return save(fig, "fig7_structure_vs_depth", out_dir)


# --- Fig. 8 --------------------------------------------------------------------------------------


def fig8_wheel_by_layer(results_dir: Path, fitted_dir: Path, out_dir: Path):
    q = _npz(fitted_dir / "sweep_A_band0-99.npz")
    if q is None:
        return None
    layers = [0, 2, 4, 6, 8, 10, 12]
    fig, axes = plt.subplots(1, len(layers), figsize=(WIDTH * 1.6, WIDTH * 0.32))
    for ax, layer in zip(axes, layers, strict=True):
        _draw_wheel(ax, q[f"wheel_10_L{layer}"], q["n"], 10, spokes=True, size=6)
        ax.set_title(f"layer {layer}\nVE = {100 * float(q[f've_period_10_L{layer}']):.0f} %", fontsize=8)
    fig.suptitle(
        'template A "The number n", n = 0..99: the T = 10 wheel by layer (colour = last digit)', fontsize=9
    )
    fig.tight_layout()
    return save(fig, "fig8_wheel_by_layer", out_dir)


# --- Fig. 9 (optional) ---------------------------------------------------------------------------


def fig9_helix3d(results_dir: Path, fitted_dir: Path, out_dir: Path):
    q = _npz(fitted_dir / "wte_bare_band0-99.npz")
    if q is None:
        return None
    fig = plt.figure(figsize=(WIDTH * 0.9, WIDTH * 0.8))
    ax = fig.add_subplot(111, projection="3d")
    n, W, p = q["n"], q["wheel_10"], q["proj_linear"]
    ax.plot(p, W[:, 0], W[:, 1], color="#CCCCCC", lw=0.6)
    ax.scatter(p, W[:, 0], W[:, 1], c=(n.astype(int) % 10), cmap="tab10", s=10)
    ax.set_xlabel("magnitude axis (linear direction)")
    ax.set_ylabel("period-10 plane, axis 1")
    ax.set_zlabel("period-10 plane, axis 2")
    ax.set_title("visualisation: wte bare, n = 0..99 — magnitude axis × period-10 plane", fontsize=8)
    return save(fig, "fig9_helix3d", out_dir)


# --- the headline figures ------------------------------------------------------------------------
# Three rules, the space form, template A, layers 0 to 11. The number line and the wheel are drawn on
# the ranges of the scores (10-99, and all the numbers), from the files that experiments/fit_drawings.py
# writes after checking that they are the fits of the tables. No score is printed on these figures:
# the scores are in the tables.

MAIN_MARKERS = {"linear": "o", "log": "s", "period_10": "^"}
FORM_LABELS = {"bare": 'bare form "42"', "space": 'space form " 42"'}


def main_numberline(results_dir: Path, fitted_dir: Path, out_dir: Path):
    panels = [_npz(fitted_dir / f"wte_{MAIN_FORM}_{b}.npz") for b in (MAIN_DRAWING_BAND, "full")]
    if any(q is None for q in panels):
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH * 0.8 * len(panels), WIDTH * 0.55), squeeze=False)
    for ax, q in zip(axes[0], panels, strict=True):
        n = q["n"]
        for model, marker in (("linear", "o"), ("log", "s")):
            ax.scatter(
                n, q[f"proj_{model}"], s=6, color=PALETTE[model], linewidths=0, alpha=0.8, marker=marker
            )
            ax.plot(n, q[f"fit_{model}"], color=PALETTE[model], lw=1.2, label=f"{LABELS[model]} rule")
        ax.set_title(f"n = {int(n.min())} to {int(n.max())}")
        ax.set_xlabel("n")
        ax.set_ylabel("position along the fitted direction")
        ax.legend(frameon=False, loc="lower right")
    fig.suptitle(f"the dictionary, {FORM_LABELS[MAIN_FORM]}: one dot per number", fontsize=9)
    fig.tight_layout()
    return save(fig, "main_numberline", out_dir)


def main_wheel10(results_dir: Path, fitted_dir: Path, out_dir: Path):
    """The last-digit wheel at layer 0 (the dictionary) and at layer 11, drawn with the same scale.

    Each wheel is divided by the typical length of a centred vector at its layer (``scale_L``), and the
    two panels share their axes. So the size of a wheel can be compared from one panel to the other:
    it is the size of the circle next to the size of everything else at that layer.
    """
    q = _npz(fitted_dir / f"sweep_{MAIN_TEMPLATE}_{MAIN_DRAWING_BAND}.npz")
    if q is None:
        return None
    n = q["n"]
    wheels = [q[f"wheel_10_L{layer}"] / float(q[f"scale_L{layer}"]) for layer in MAIN_WHEEL_LAYERS]
    lim = 1.08 * max(float(np.abs(W).max()) for W in wheels)  # no dot is cut off
    fig, axes = plt.subplots(1, len(wheels), figsize=(WIDTH * 1.2, WIDTH * 0.66), squeeze=False)
    for ax, W, layer in zip(axes[0], wheels, MAIN_WHEEL_LAYERS, strict=True):
        _draw_wheel(ax, W, n, 10, spokes=True, size=10)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title("layer 0 (the dictionary)" if layer == 0 else f"layer {layer}", fontsize=8)
    fig.suptitle(
        f"plane of the period-10 circle, n = {int(n.min())} to {int(n.max())}; colour and label = last digit\n"
        "same scale in both panels: 1 is the typical length of a vector at that layer",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, "main_wheel10", out_dir)


def main_cosine_by_gap(results_dir: Path, fitted_dir: Path, out_dir: Path):
    p = results_dir / f"cosine_gap_wte_{MAIN_FORM}.json"
    if not p.exists():
        return None
    c = load_result(p)
    g = np.array(c["gaps"])
    y = np.array([np.nan if v is None else v for v in c["mean_cos"]])
    fig, ax = plt.subplots(figsize=(WIDTH * 1.2, WIDTH * 0.5))
    for k in range(10, int(g.max()) + 1, 10):
        ax.axvline(k, color="#E6E6E6", lw=0.6, zorder=0)
    ax.plot(g, y, color="#333333", lw=1.3, marker="o", ms=2)
    ax.set_xticks(range(0, int(g.max()) + 1, 10))
    ax.set_xlabel("gap g")
    ax.set_ylabel("mean cosine between n and n + g")
    ax.set_title(
        f"the dictionary, {FORM_LABELS[MAIN_FORM]}, n = {c['range'][0]} to {c['range'][1]}: "
        "similarity by gap (no fitting)"
    )
    fig.tight_layout()
    return save(fig, "main_cosine_by_gap", out_dir)


def main_layers(results_dir: Path, fitted_dir: Path, out_dir: Path):
    df = load_results(results_dir)
    hid = df[
        (df["source"] == "hidden")
        & (df["template"] == MAIN_TEMPLATE)
        & df["model"].isin(MAIN_MODELS)
        & df["layer"].isin(list(MAIN_LAYERS))
    ]
    bands = [b for b in MAIN_BANDS if b in set(hid["band"])]
    if not bands:
        return None
    fig, axes = plt.subplots(
        1, len(bands), figsize=(WIDTH * 0.9 * len(bands), WIDTH * 0.6), squeeze=False, sharey=True
    )
    for ax, band in zip(axes[0], bands, strict=True):
        sub = hid[hid["band"] == band]
        layers = sorted(sub["layer"].dropna().astype(int).unique())
        bar = sub.groupby("layer")["null_p99"].max().reindex(layers).values
        ax.fill_between(layers, 0, 100 * bar, color=NULL_GREY, alpha=0.5, lw=0)
        for model in MAIN_MODELS:
            r = sub[sub["model"] == model].sort_values("layer")
            ax.plot(
                r["layer"], 100 * r["ve"], color=PALETTE[model], lw=1.3, marker=MAIN_MARKERS[model], ms=3.5
            )
        lo, hi = load_result(results_dir / sub["file"].iloc[0])["range"]
        ax.set_title(f"n = {lo} to {hi} (m = {int(sub['m'].iloc[0])})")
        ax.set_xlabel("layer")
        ax.set_xticks(layers)
        ax.set_ylim(0, 105 * float(hid["ve"].max()))
        ax.grid(axis="y", color="#EEEEEE", lw=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("variance explained (%)")
    handles = [
        Line2D([0], [0], color=PALETTE[m], lw=1.3, marker=MAIN_MARKERS[m], ms=3.5) for m in MAIN_MODELS
    ]
    labels = [MAIN_LABELS[m] for m in MAIN_MODELS]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=NULL_GREY, alpha=0.5))
    labels.append("luck bar (the highest of the three rules)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False)
    fig.suptitle(
        f'the sentence "{TEMPLATES[MAIN_TEMPLATE].format(n="n")}": the line and the circle, layer by layer',
        fontsize=9,
    )
    fig.tight_layout()
    return save(fig, "main_layers", out_dir)


def main_theory_circle(results_dir: Path, fitted_dir: Path, out_dir: Path):
    """The whole numbers on a circle of period T, and a + b as a rotation (the theory; no data is read).

    The example is ``MAIN_THEORY_EXAMPLE``: made-up numbers, not a result. The
    colours are those of the last-digit wheel, so the drawing of the theory and the measured wheel can be
    compared at a glance.
    """
    T, a, b = (MAIN_THEORY_EXAMPLE[key] for key in ("T", "a", "b"))
    step = 2 * np.pi / T
    start, end = a % T, (a + b) % T
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, WIDTH * 0.62))
    turn = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(turn), np.sin(turn), color=NULL_GREY, lw=1, zorder=1)
    for d in range(T):
        x, y = float(np.cos(step * d)), float(np.sin(step * d))
        marked = d in (start, end)
        ax.plot([0, x], [0, y], color=cmap(d % 10), lw=1.5 if marked else 0.6, alpha=1 if marked else 0.45)
        ax.scatter([x], [y], s=34 if marked else 14, color=[cmap(d % 10)], zorder=3)
        ax.annotate(
            str(d),
            (1.15 * x, 1.15 * y),
            ha="center",
            va="center",
            fontsize=10 if marked else 8,
            fontweight="bold" if marked else "normal",
            color=cmap(d % 10),
        )
    # the rotation by b steps: an arc from the angle of a to the angle of a + b, with an arrow at its end
    arc = np.linspace(step * a, step * (a + b), 200)
    radius = 0.52
    ax.plot(radius * np.cos(arc), radius * np.sin(arc), color="#333333", lw=1.2, zorder=2)
    ax.annotate(
        "",
        xy=(radius * np.cos(arc[-1]), radius * np.sin(arc[-1])),
        xytext=(radius * np.cos(arc[-8]), radius * np.sin(arc[-8])),
        arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 1.2},
        zorder=2,
    )
    middle = step * (a + b / 2)
    ax.annotate(
        f"+ {b}",
        (0.36 * np.cos(middle), 0.36 * np.sin(middle)),
        ha="center",
        va="center",
        fontsize=7,
        color="#333333",
    )
    # one step
    one = np.linspace(0, step, 40)
    ax.plot(0.86 * np.cos(one), 0.86 * np.sin(one), color="#777777", lw=0.9)
    ax.annotate(
        f"{360 / T:g}°",
        (0.72 * np.cos(step / 2), 0.72 * np.sin(step / 2)),
        ha="center",
        va="center",
        fontsize=7,
        color="#555555",
    )
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"a circle of period {T}: {a} + {b} lands on {end}", fontsize=8)
    fig.tight_layout()
    return save(fig, "main_theory_circle", out_dir)


FIGURES = {
    "fig1": fig1_wpe_validation,
    "fig2": fig2_dims_peek,
    "fig3": fig3_numberline,
    "fig4": fig4_lastdigit_wheel,
    "fig5": fig5_ve_by_model,
    "fig6": fig6_cosine_by_gap,
    "fig7": fig7_structure_vs_depth,
    "fig8": fig8_wheel_by_layer,
    "fig9": fig9_helix3d,
    "main_numberline": main_numberline,
    "main_wheel10": main_wheel10,
    "main_cosine_by_gap": main_cosine_by_gap,
    "main_layers": main_layers,
    "main_theory_circle": main_theory_circle,
}


def build(
    only: list[str] | None = None,
    results_dir: Path | None = None,
    fitted_dir: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, list[Path] | None]:
    results_dir = RESULTS_DIR if results_dir is None else Path(results_dir)
    fitted_dir = FITTED_DIR if fitted_dir is None else Path(fitted_dir)
    out_dir = FIGURES_DIR if out_dir is None else Path(out_dir)
    written: dict[str, list[Path] | None] = {}
    for key, fn in FIGURES.items():
        if only and key not in only:
            continue
        written[key] = fn(results_dir, fitted_dir, out_dir)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", default=None, help="e.g. --only fig3 fig4")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--fitted-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    for key, paths in build(a.only, a.results_dir, a.fitted_dir, a.out_dir).items():
        print(f"{key}: " + (", ".join(str(p) for p in paths) if paths else "skipped (inputs missing)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
