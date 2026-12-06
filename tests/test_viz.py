import numpy as np
from experiments.viz import build

from tests.test_tables import make_results_dir


def test_figures_are_written(tmp_path, monkeypatch):
    res = make_results_dir(tmp_path)
    fitted = tmp_path / "fitted"
    fitted.mkdir()
    rng = np.random.default_rng(0)
    n = np.arange(100, dtype=float)
    q = {
        "n": n,
        "proj_linear": n + rng.normal(size=100),
        "fit_linear": n,
        "proj_log": np.log(n + 1),
        "fit_log": np.log(n + 1),
        "ve_linear": np.asarray(0.5),
        "ve_log": np.asarray(0.4),
    }
    for T in (2, 5, 10, 100):
        q[f"wheel_{T}"] = rng.normal(size=(100, 2))
        q[f"ve_period_{T}"] = np.asarray(0.1)
    np.savez(fitted / "wte_bare_band0-99.npz", **q)
    np.savez(fitted / "wte_bare_full.npz", **q)
    np.savez(fitted / "wte_space_band10-99.npz", **q)
    np.savez(fitted / "wte_space_full.npz", **q)
    sweep = {"n": n}
    for layer in range(13):
        sweep[f"wheel_10_L{layer}"] = rng.normal(size=(100, 2))
        sweep[f"ve_period_10_L{layer}"] = np.asarray(0.2)
    np.savez(fitted / "sweep_A_band0-99.npz", **sweep)
    for layer in range(12):
        sweep[f"scale_L{layer}"] = np.asarray(2.0 + layer)
    np.savez(fitted / "sweep_A_band10-99.npz", **sweep)
    pos = np.arange(1, 1023, dtype=float)
    np.savez(
        fitted / "wpe_Tstar.npz",
        n=pos,
        T_star=np.asarray(8.0),
        wheel=rng.normal(size=(1022, 2)),
        axis=pos,
        plane=np.zeros((2, 4)),
        direction=np.zeros(4),
    )

    import experiments.viz as viz

    monkeypatch.setattr(viz, "DPI", 30)
    out = build(
        only=[
            "fig1",
            "fig3",
            "fig4",
            "fig5",
            "fig6",
            "fig7",
            "fig8",
            "fig9",
            "main_numberline",
            "main_wheel10",
            "main_cosine_by_gap",
            "main_layers",
            "main_theory_circle",
        ],
        results_dir=res,
        fitted_dir=fitted,
        out_dir=tmp_path / "figs",
    )
    assert len(out) == 13
    for key, paths in out.items():
        assert paths, key
        assert all(p.exists() and p.stat().st_size > 0 for p in paths), key


def test_main_text_figures_follow_the_main_text_choices():
    """The headline figures show the three rules, in the space form, at layers 0 to 11."""
    from mathia import headline

    assert headline.MAIN_MODELS == ("linear", "log", "period_10")
    assert headline.MAIN_FORM == "space" and headline.MAIN_TEMPLATE == "A"
    assert list(headline.MAIN_LAYERS) == list(range(12))
    assert headline.MAIN_BANDS == ("full", "band10-99")
    assert headline.MAIN_DRAWING_BAND == "band10-99" and headline.MAIN_WHEEL_LAYERS == (0, 11)


def test_the_theory_figure_needs_no_data_and_draws_the_example(tmp_path):
    """main_theory_circle reads no file: it draws 7 + 5 on a circle of period 10."""
    from mathia import headline

    assert headline.MAIN_THEORY_EXAMPLE == {"T": 10, "a": 7, "b": 5}
    out = build(
        only=["main_theory_circle"], results_dir=tmp_path, fitted_dir=tmp_path, out_dir=tmp_path / "figs"
    )
    assert all(p.exists() and p.stat().st_size > 0 for p in out["main_theory_circle"])


def test_main_text_drawings_are_skipped_without_their_10_99_files(tmp_path):
    """The number line and the wheel need the files of experiments/fit_drawings.py; they never fall back to 0–99."""
    fitted = tmp_path / "fitted"
    fitted.mkdir()
    q = {"n": np.arange(100, dtype=float)}
    np.savez(fitted / "wte_space_band0-99.npz", **q)
    np.savez(fitted / "wte_space_full.npz", **q)
    np.savez(fitted / "sweep_A_band0-99.npz", **q)
    out = build(
        only=["main_numberline", "main_wheel10"],
        results_dir=tmp_path,
        fitted_dir=fitted,
        out_dir=tmp_path / "figs",
    )
    assert out == {"main_numberline": None, "main_wheel10": None}
