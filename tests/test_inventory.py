import numpy as np

from mathia.inventory import clean_range, contiguous_runs, inventory_report, single_token_numbers, token_ids


def test_counts_and_runs(toy_vocab):
    bare = single_token_numbers(toy_vocab, max_n=129, form="bare")
    space = single_token_numbers(toy_vocab, max_n=129, form="space")
    both = single_token_numbers(toy_vocab, max_n=129, form="both")
    assert len(bare) == len(space) == len(both) == 129
    assert 118 not in bare
    assert contiguous_runs(bare) == [(0, 117), (119, 129)]
    assert contiguous_runs([0, 1, 2, 5, 6]) == [(0, 2), (5, 6)]


def test_clean_range(toy_vocab):
    assert clean_range(toy_vocab, "bare", max_n=129) == (0, 117)
    assert clean_range(toy_vocab, "space", max_n=129) == (0, 117)


def test_token_ids_order(toy_vocab):
    ids = token_ids(toy_vocab, [3, 1, 2], "space")
    assert ids.tolist() == [toy_vocab["Ġ3"], toy_vocab["Ġ1"], toy_vocab["Ġ2"]]
    assert ids.dtype == np.int64


def test_inventory_report(toy_vocab):
    rep = inventory_report(toy_vocab, max_n=129)
    assert rep["forms"]["bare"]["clean_range"] == [0, 117]
    assert rep["forms"]["bare"]["first_gaps"] == [[118, 118]]
    assert rep["both"]["clean_range"] == [0, 117]
