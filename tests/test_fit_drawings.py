"""experiments/fit_drawings.py: the drawing data of the headline figures on 10–99, on synthetic vectors."""

import numpy as np
import pytest
from experiments.fit_drawings import dictionary_arrays, largest_gap_to_results, layer_arrays, typical_length

from mathia.features import trig
from mathia.fit import variance_explained
from tests.conftest import make_planted


def test_typical_length_is_the_root_mean_square_length():
    Y = np.array([[3.0, 4.0], [0.0, 0.0], [6.0, 8.0], [0.0, 0.0]])  # lengths 5, 0, 10, 0
    assert typical_length(Y) == pytest.approx(np.sqrt((25 + 0 + 100 + 0) / 4))


def test_layer_arrays_hold_the_wheel_the_scale_and_the_scores_of_each_layer():
    n, Y, _ = make_planted(m=90, d=40, share=0.6)
    H = np.stack([Y, 3.0 * Y + 1.0])  # a second "layer": the same vectors, three times longer and shifted
    arrays = layer_arrays(n, H, layers=(0, 1))
    Yc = Y - Y.mean(axis=0)
    assert float(arrays["scale_L0"]) == pytest.approx(typical_length(Yc))
    assert float(arrays["scale_L1"]) == pytest.approx(3 * typical_length(Yc))  # centring removes the shift
    for layer in (0, 1):
        assert float(arrays[f"ve_period_10_L{layer}"]) == pytest.approx(variance_explained(trig(n, 10), Yc))
        wheel = arrays[f"wheel_10_L{layer}"] / float(arrays[f"scale_L{layer}"])
        in_plane = (wheel**2).sum() / len(n)  # the share of the total variance that lies in the plane
        assert float(arrays[f"ve_period_10_L{layer}"]) <= in_plane + 1e-12 <= 1 + 1e-12
    # once divided by its scale, the wheel of the longer layer is the wheel of the shorter one
    assert np.allclose(
        arrays["wheel_10_L0"] / float(arrays["scale_L0"]), arrays["wheel_10_L1"] / float(arrays["scale_L1"])
    )


def test_the_gap_to_the_result_files_is_zero_for_the_same_fit_and_not_for_another():
    n, Y, _ = make_planted(m=90, d=40, share=0.6)
    dictionary = dictionary_arrays(n, Y)
    layers = layer_arrays(n, np.stack([Y, 2.0 * Y]), layers=(0, 1))
    models = ("linear", "log", "period_10")
    stored_dictionary = {"models": {m: {"ve": float(dictionary[f"ve_{m}"])} for m in models}}
    stored_layers = {
        "layer_results": {
            str(layer): {"models": {m: {"ve": float(layers[f"ve_{m}_L{layer}"])} for m in models}}
            for layer in (0, 1)
        }
    }
    assert largest_gap_to_results(dictionary, layers, stored_dictionary, stored_layers) == 0
    stored_layers["layer_results"]["1"]["models"]["period_10"]["ve"] += 0.01
    assert largest_gap_to_results(dictionary, layers, stored_dictionary, stored_layers) == pytest.approx(0.01)
