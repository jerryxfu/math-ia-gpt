import pytest

from mathia.results import SCHEMA, base_payload, load_result, load_results, result_path, write_result


def _models():
    stats = {
        "k": 2,
        "m": 100,
        "ve": 0.5,
        "ve_std": 0.4,
        "null_mean": 0.02,
        "null_sd": 0.005,
        "null_p95": 0.03,
        "null_p99": 0.035,
        "analytic_null": 0.0202,
        "above_chance": True,
        "note": "",
    }
    return {"linear": dict(stats, k=1), "period_10": stats}


def test_round_trip_and_flatten(tmp_path):
    header = base_payload(
        kind="fits",
        source="wte",
        form="bare",
        band="full",
        template=None,
        layer=None,
        layers=None,
        model_id="gpt2",
        rng=(0, 99),
        m=100,
        d=768,
        centring={"mean_vector_norm": 1.0},
        trials=200,
        seed=0,
        smoke=False,
    )
    payload = dict(header, models=_models())
    path = write_result(result_path("wte_bare_full", results_dir=tmp_path), payload)
    back = load_result(path)
    assert back["schema"] == SCHEMA and back["models"]["period_10"]["ve"] == 0.5
    assert back["provenance"]["numpy"]

    sweep = dict(
        base_payload(
            kind="fits",
            source="hidden",
            form="space",
            band="full",
            template="A",
            layer=None,
            layers=[0, 1],
            model_id="gpt2",
            rng=(0, 99),
            m=100,
            d=768,
            centring=None,
            trials=200,
            seed=0,
            smoke=False,
        ),
        models=list(_models()),
        layer_results={
            "0": {"centring": {}, "models": _models()},
            "1": {"centring": {}, "models": _models()},
        },
    )
    write_result(result_path("sweep_A_full", results_dir=tmp_path), sweep)
    smoke = dict(payload, smoke=True)
    write_result(result_path("wte_bare_full", smoke=True, results_dir=tmp_path), smoke)

    df = load_results(tmp_path)
    assert len(df) == 2 + 4
    assert set(df["layer"].dropna().astype(int)) == {0, 1}
    assert not df["smoke"].any()
    assert len(load_results(tmp_path, include_smoke=True)) == 8


def test_missing_key_raises(tmp_path):
    with pytest.raises(ValueError):
        write_result(tmp_path / "x.json", {"schema": SCHEMA, "kind": "fits", "source": "wte"})
    with pytest.raises(ValueError):
        write_result(tmp_path / "x.json", {"kind": "nope"})
