"""The headline subset: what the ``main_*`` tables and figures show.

This is a choice of presentation. It changes nothing about what was fitted: every rule, range, form and
template fixed in advance (docs/PROTOCOL.md) is still in the full tables (Tables 1–4) and in Figs. 1–9.
The headline tables and figures read the same result files and print a part of them.

- three rules: linear, log and the last-digit circle (period 10);
- one way of writing a number: the space form " 42", the one the layers start from, so that layer 0 and
  the dictionary carry the same scores;
- two ranges: all the numbers of that form, and 10-99;
- one template sentence, A, at layers 0 to 11;
- the drawings (the number line, the wheel) use the ranges of the scores: 10-99, and all the numbers.
  The wheel is drawn at two layers, 0 (which is the dictionary) and 11, with the same scale.
"""

from __future__ import annotations

MAIN_FORM = "space"
MAIN_MODELS = ("linear", "log", "period_10")
MAIN_BANDS = ("full", "band10-99")
MAIN_TEMPLATE = "A"
MAIN_LAYERS = range(0, 12)  # layer 12 has the final LayerNorm applied; it stays in the full tables
MAIN_DRAWING_BAND = "band10-99"  # the range of the scores, so a drawing shows the fit of the tables
MAIN_WHEEL_LAYERS = (
    0,
    11,
)  # layer 0 is the dictionary; layer 11 is the last layer before the final LayerNorm
MAIN_LABELS = {"linear": "linear: n", "log": "log: ln(n + 1)", "period_10": "period 10 (last digit)"}
# A worked example of addition as rotation: a + b on a circle of period T. Made-up numbers, not a result.
# The figure main_theory_circle draws it.
MAIN_THEORY_EXAMPLE = {"T": 10, "a": 7, "b": 5}
