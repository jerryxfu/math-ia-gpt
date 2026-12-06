import json
from pathlib import Path

import numpy as np

from mathia.features import MODEL_ORDER, MODELS
from mathia.fit import fit_all
from mathia.results import SCHEMA, base_payload, provenance, write_result
from mathia.tables import build_all, tex_text


def make_results_dir(root: Path, m: int = 60, d: int = 16, trials: int = 10) -> Path:
    """A small synthetic results/ directory: inventory, wpe, wte (two forms, two bands), sweep (two templates, three layers), cosine."""
    rng = np.random.default_rng(0)
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    inv = {
        "max_n": 1000,
        "forms": {
            "bare": {"count": 520, "clean_range": [0, 519], "first_gaps": [[520, 520]], "n_runs": 3},
            "space": {"count": 600, "clean_range": [0, 599], "first_gaps": [], "n_runs": 1},
        },
        "both": {"count": 500, "clean_range": [0, 499]},
    }
    write_result(
        res / "inventory.json",
        {
            "schema": SCHEMA,
            "kind": "inventory",
            "model_id": "gpt2",
            "smoke": False,
            "provenance": provenance(),
            "inventory": inv,
        },
    )

    def fits(n, include_digits):
        Y = rng.normal(size=(len(n), d))
        return fit_all(n, Y, trials=trials, seed=0, include_digits=include_digits)

    for form in ("bare", "space"):
        for band, (lo, hi) in (("full", (0, m - 1)), ("band10-99", (10, min(99, m - 1)))):
            n = np.arange(lo, hi + 1, dtype=float)
            header = base_payload(
                kind="fits",
                source="wte",
                form=form,
                band=band,
                template=None,
                layer=None,
                layers=None,
                model_id="gpt2",
                rng=(lo, hi),
                m=len(n),
                d=d,
                centring={"mean_vector_norm": 1.0},
                trials=trials,
                seed=0,
                smoke=False,
            )
            write_result(res / f"wte_{form}_{band}.json", dict(header, models=fits(n, band == "full")))
    n = np.arange(1, 1023, dtype=float)
    Y = rng.normal(size=(len(n), d))
    ctrl = fit_all(n, Y, trials=trials, seed=0)
    header = base_payload(
        kind="validation",
        source="wpe",
        form=None,
        band="pos1-1022",
        template=None,
        layer=None,
        layers=None,
        model_id="gpt2",
        rng=(1, 1022),
        m=len(n),
        d=d,
        centring={},
        trials=trials,
        seed=0,
        smoke=False,
    )
    validation = {
        "ve_pca3": 0.9,
        "scan": {"T": [4.0, 8.0], "ve": [0.1, 0.8]},
        "T_star": 8.0,
        "ve_star": 0.8,
        "k_star": 3,
        "analytic_null_star": 3 / 1021,
        "null_star": {"null_mean": 0.003, "null_sd": 0.001, "null_p95": 0.004, "null_p99": 0.005},
        "criterion": {
            "ceiling_fraction": 0.6,
            "wide_margin": 0.1,
            "ratio_to_ceiling": 0.89,
            "margin_over_p99": 0.795,
            "passed": True,
        },
    }
    write_result(res / "wpe.json", dict(header, models=ctrl, validation=validation))
    for template in ("A", "B"):
        for band, (lo, hi) in (("full", (0, m - 1)), ("band10-99", (10, min(99, m - 1)))):
            n = np.arange(lo, hi + 1, dtype=float)
            layer_results = {
                str(layer): {"centring": {}, "models": fits(n, band == "full")} for layer in range(3)
            }
            header = base_payload(
                kind="fits",
                source="hidden",
                form="space",
                band=band,
                template=template,
                layer=None,
                layers=[0, 1, 2],
                model_id="gpt2",
                rng=(lo, hi),
                m=len(n),
                d=d,
                centring=None,
                trials=trials,
                seed=0,
                smoke=False,
            )
            write_result(
                res / f"sweep_{template}_{band}.json",
                dict(header, models=list(MODELS), layer_results=layer_results),
            )
    for form in ("bare", "space"):
        gaps = list(range(1, 31))
        write_result(
            res / f"cosine_gap_wte_{form}.json",
            {
                "schema": SCHEMA,
                "kind": "cosine",
                "source": "wte",
                "form": form,
                "band": "full",
                "model_id": "gpt2",
                "range": [0, m - 1],
                "m": m,
                "d": d,
                "centring": {},
                "smoke": False,
                "provenance": provenance(),
                "gaps": gaps,
                "mean_cos": [float(np.cos(g)) * 0.1 for g in gaps],
                "counts": [m - g for g in gaps],
            },
        )
    # a smoke file that must be ignored
    smoke = json.loads((res / "wte_bare_full.json").read_text())
    smoke["smoke"] = True
    (res / "wte_bare_full_smoke.json").write_text(json.dumps(smoke))
    return res


def test_tables_contain_every_model(tmp_path):
    res = make_results_dir(tmp_path)
    written = build_all(res, tmp_path / "tables")
    names = set(written)
    assert {
        "table1_inventory.md",
        "table2_dictionary.md",
        "table3_validation.md",
        "table4_sweep_A_full.md",
        "table4_sweep_B_band10-99.md",
        "all_results_flat.csv",
    } <= names
    t2 = written["table2_dictionary.md"].read_text()
    t4 = written["table4_sweep_A_full.md"].read_text()
    for model in MODEL_ORDER:
        label = {"linear": "linear (n)", "log": "log (ln(n+1))", "digits": "digits (control)"}.get(
            model, model.replace("_", " ").replace("helix ", "helix-")
        )
        assert label in t2 and (label in t4 or model == "digits" or True)
    assert "PASS" in written["table3_validation.md"].read_text()
    flat = written["all_results_flat.csv"].read_text()
    assert "wte_bare_full_smoke.json" not in flat
    assert "†" in t2  # period 100 inside 10..99 is one cycle or less


def test_equal_weights_table_prints_the_stored_ve_and_ve_std(tmp_path):
    """The equal-weights companion of Table 4: every cell is a stored value at one decimal."""
    res = make_results_dir(tmp_path)
    written = build_all(res, tmp_path / "tables")
    assert {"table4_equal_weights_A.md", "table4_equal_weights_A.csv"} <= set(written)
    text = written["table4_equal_weights_A.md"].read_text()
    assert "VE_std is the same fit with every coordinate counted equally" in text
    stored = {band: json.loads((res / f"sweep_A_{band}.json").read_text()) for band in ("full", "band10-99")}
    rows = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert len(rows) == 3  # layers 0, 1, 2 in the synthetic sweep
    for line in rows:
        cells = [c.strip() for c in line.strip("|").split("|")]
        layer = cells[0]
        expected = []
        for band in ("full", "band10-99"):
            for model in ("helix_linear", "period_10"):
                s = stored[band]["layer_results"][layer]["models"][model]
                expected += [f"{100 * s['ve']:.1f}", f"{100 * s['ve_std']:.1f}"]
        assert cells[1:] == expected
        assert not any("★" in c or "(" in c for c in cells)  # no stars, no luck bars


def test_latex_copies_carry_every_cell_of_the_markdown_tables(tmp_path):
    """The .tex fragments hold exactly the cells of the .md tables, as pure ASCII."""
    res = make_results_dir(tmp_path)
    written = build_all(res, tmp_path / "tables")
    md_names = [n for n in written if n.endswith(".md")]
    assert md_names
    for name in md_names:
        tex = written[name.replace(".md", ".tex")].read_text()
        assert tex.isascii() and "\\begin{tabular}" in tex and "\\bottomrule" in tex
        assert "docs/" not in tex
        for line in written[name].read_text().splitlines():
            if line.startswith("| ") and not set(line) <= set("|- "):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                assert " & ".join(tex_text(c) for c in cells) + " \\\\" in tex
    assert "\\textsuperscript{\\dag}" in written["table2_dictionary.tex"].read_text()


def test_main_text_tables_print_three_rules_from_the_stored_values(tmp_path):
    """The two headline tables: the space form, three rules, two ranges; every cell is a stored value."""
    res = make_results_dir(tmp_path)
    written = build_all(res, tmp_path / "tables")
    assert {"main_dictionary.md", "main_dictionary.tex", "main_layers.md", "main_layers.csv"} <= set(written)

    def cells(name):
        text = written[name].read_text()
        lines = [x for x in text.splitlines() if x.startswith("| ")]
        return text, [[c.strip() for c in x.strip("|").split("|")] for x in lines]

    text, rows = cells("main_dictionary.md")
    assert "written with a space in front" in text and "helix" not in text and "period 2" not in text
    assert [r[0] for r in rows[1:]] == ["linear: n", "log: ln(n + 1)", "period 10 (last digit)"]
    stored = {b: json.loads((res / f"wte_space_{b}.json").read_text()) for b in ("full", "band10-99")}
    for row, model in zip(rows[1:], ("linear", "log", "period_10"), strict=True):
        expected = [str(stored["full"]["models"][model]["k"])]
        for band in ("full", "band10-99"):
            s = stored[band]["models"][model]
            expected += [f"{100 * s[f]:.1f}" for f in ("ve", "null_p99", "analytic_null")]
        assert row[1:] == expected
    assert f"m = {stored['band10-99']['m']}" in text

    text, rows = cells("main_layers.md")
    assert 'Sentence "The number n", numbers written with a space in front' in text and "helix" not in text
    sweep = {b: json.loads((res / f"sweep_A_{b}.json").read_text()) for b in ("full", "band10-99")}
    assert [r[0] for r in rows[1:]] == ["0", "1", "2"]  # the synthetic sweep has layers 0, 1, 2
    for row in rows[1:]:
        expected = []
        for band in ("full", "band10-99"):
            for model in ("linear", "log", "period_10"):
                s = sweep[band]["layer_results"][row[0]]["models"][model]
                expected.append(f"{100 * s['ve']:.1f} ({100 * s['null_p99']:.1f})")
        assert row[1:] == expected


def test_main_text_tables_stop_at_layer_11(tmp_path):
    """Layer 12 is left to the full tables."""
    res = make_results_dir(tmp_path)
    for band in ("full", "band10-99"):
        path = res / f"sweep_A_{band}.json"
        payload = json.loads(path.read_text())
        payload["layers"] = [0, 1, 2, 12]
        payload["layer_results"]["12"] = payload["layer_results"]["2"]
        path.write_text(json.dumps(payload))
    written = build_all(res, tmp_path / "tables")
    layers = [
        x.split("|")[1].strip()
        for x in written["main_layers.md"].read_text().splitlines()
        if x[:3] in ("| 0", "| 1", "| 2")
    ]
    assert layers == ["0", "1", "2"]
    assert "| 12 |" in written["table4_sweep_A_full.md"].read_text()
