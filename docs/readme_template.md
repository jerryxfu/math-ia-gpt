# Lines and circles inside GPT-2: how a language model stores numbers

Mathematics project (2026). GPT-2 stores every token, including every number, as a vector of 768 values.
Do those vectors arrange the numbers along a **line** (their size) and on a **circle** (their last digit)?
How strong is each, and **where** are they: already in the token dictionary, or built by the 12 layers
while the model reads a number?

This repository holds the whole measurement: the protocol fixed before the run, the Python code that
extracts the vectors and fits the rules, the result files, the tables and the figures. Nothing is trained;
everything runs on a laptop CPU in minutes.

![The last-digit wheel in the dictionary (layer 0) and at layer 11](outputs/figures/main_wheel10.png)

## In brief

|                      |                                                                                                                                                                                                                                                                                                                                                                                                                         |
|----------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Question**         | How does GPT-2 represent numbers: along a line, on circles of fixed period, or both? Is the structure stored in the dictionary `wte`, or built by the layers?                                                                                                                                                                                                                                                           |
| **What is measured** | The vectors of the integers 0–{{inv/space/hi}} (every number GPT-2 stores as one token when written `" 42"`), in the dictionary and at each of the 13 hidden states                                                                                                                                                                                                                                                     |
| **Score**            | Variance explained (VE) by a rule of n fitted by least squares, against a luck bar: the 99th percentile of the same fit on shuffled labels                                                                                                                                                                                                                                                                              |
| **Prediction**       | A line (n or ln(n + 1)) and circles of period 2, 5, 10 and 100, the helix that larger models use to add (Kantamneni & Tegmark 2025)                                                                                                                                                                                                                                                                                     |
| **Result**           | Both are there and above luck. In the dictionary the line explains {{dict/full/linear/ve}} % of the variance (luck bar {{dict/full/linear/p99}} %), the last-digit circle {{dict/full/period_10/ve}} % (luck bar {{dict/full/period_10/p99}} %). The layers strengthen both: at layer 11 the line reaches {{layer/full/linear/L11}} % and the circle {{layer/full/period_10/L11}} % (× {{layer/full/period_10/growth}}) |

**Why circles?** Put the number n on a circle of period T, at the angle $2\pi n/T$, that is at the complex
number $z_n = e^{2\pi i n/T}$. Then $z_a \cdot z_b = e^{2\pi i (a+b)/T} = z_{a+b}$: adding b is a rotation by
the angle $2\pi b/T$, and the circle of period 10 does the carry-free arithmetic of the last digit by itself.
Kantamneni & Tegmark (2025) showed that models of 6 to 8 billion parameters store numbers on such a helix and
use it to add. This project asks whether the smallest GPT-2 (124 million parameters) already has it, and where.

![7 + 5 on a circle of period 10: a rotation](outputs/figures/main_theory_circle.png)

## The model and the measurement

- **Model**: GPT-2-small (`openai-community/gpt2`), 12 layers, vectors of 768 values. The weights are
  downloaded once from Hugging Face; nothing is trained.
- **Numbers**: only integers that GPT-2 stores as a single token, from 0 up to the first gap. Written with a
  space in front (`" 42"`, the form a number takes in a sentence) that is 0–{{inv/space/hi}} ({{inv/space/m}} numbers); written bare (`"42"`) it is
  0–{{inv/bare/hi}}. The range 10–99 is also fitted
  alone: every number there has two digits, so what survives is about size, not about length.
- **Where**: the dictionary `wte` (one row per token, before the model reads anything), and the hidden state
  at the number's position in the sentences `"The number n"` and `"x = n"`, at every layer.
- **Fit**: centre the vectors, then fit each of the 768 coordinates by least squares on a rule of n: a line (n), a compressed line (ln(n + 1)),
  circles $\cos(2\pi n/T)$, $\sin(2\pi n/T)$ with T = 2, 5, 10, 100,
  and the helix that combines them. The periods come from base-10 notation and were fixed before the run.
- **Score**: VE = 1 − (sum of squared residuals) / (total sum of squares), over all 768 coordinates. **Luck**: shuffle the labels n, refit, 200 times; a rule
  counts only if it beats the 99th percentile.

## Results

The line and the circle in the dictionary (space form; every value is a percentage):

{{table/main_dictionary}}

The luck average is k/(m − 1), with k the number of columns of the rule and m the number of numbers.
{{headline/sentence}}

![The numbers on the fitted line](outputs/figures/main_numberline.png)

- **The line is the strongest structure.** It explains {{dict/full/linear/ve}} % on 0–{{inv/space/hi}} and
  {{dict/10-99/linear/ve}} % on 10–99, against luck bars of {{dict/full/linear/p99}} % and
  {{dict/10-99/linear/p99}} %.
- **Straight or logarithmic: the data cannot tell.** The log rule scores {{dict/full/log/ve}} % and
  {{dict/10-99/log/ve}} %. On 10–99, n and ln(n + 1) have a correlation of r = {{calc/r_n_logn/10-99}}:
  two rules that are almost the same function cannot be separated by their fit.
- **The last-digit circle is weak but real.** {{dict/full/period_10/ve}} % on 0–{{inv/space/hi}} (luck bar
  {{dict/full/period_10/p99}} %), {{dict/10-99/period_10/ve}} % on 10–99 (luck bar {{dict/10-99/period_10/p99}} %).
  The wheel at the top of this page shows it: in the plane of the fitted circle, the numbers group by their
  last digit, and the ten groups follow each other in order around the centre.
- **Where: stored in the dictionary, strengthened by the layers.** Layer 0 is the dictionary (the position
  vector is the same for every number, and centring removes it), so both structures exist before the model
  reads anything. From layer 0 to layer 11 the line goes from {{layer/full/linear/L0}} % to
  {{layer/full/linear/L11}} % and the circle from {{layer/full/period_10/L0}} % to
  {{layer/full/period_10/L11}} % (× {{layer/full/period_10/growth}}); on 10–99 the circle goes from
  {{layer/10-99/period_10/L0}} % to {{layer/10-99/period_10/L11}} %.

![The line and the circle, layer by layer](outputs/figures/main_layers.png)

**Checks**

- **The method finds a known answer.** GPT-2's position vectors `wpe` are known to form a helix (Yedidia 2023).
  A line plus one circle explains {{wpe/vestar}} % of their variance (best period {{wpe/Tstar}} positions),
  against a ceiling of {{wpe/vepca3}} % for any three columns: {{wpe/verdict}} (criterion fixed in advance:
  at least 60 % of the ceiling, and far above luck). The periods 2, 5, 10 and 100, which are about base-10
  numbers and not about positions, stay below their luck bars there, as they should.
- **Layer 0 equals the dictionary** after centring: the largest difference over all numbers and coordinates
  is {{check/layer0}}.
- **Luck behaves as predicted.** On average, a shuffle explains exactly k/(m − 1); the measured shuffle means
  are within {{check/null_gap}} percentage points of it in every fit, and `tests/test_null.py` proves the
  identity over all 8! orderings of a small example.

**Limits**

- A fit shows that the vectors *contain* a line and a circle, not that the model *uses* them. In larger
  models, use was shown by intervention (Kantamneni & Tegmark 2025); nothing here intervenes.
- The circle is a few percent of the variance. It is above luck everywhere, but most of what makes the
  numbers different is described by none of these rules.
- One model (GPT-2-small), and only the numbers that are a single token. Layer 12 is left out of the headline
  because the final LayerNorm is applied there; it is in the full tables.

The full tables (every rule fixed in advance, both forms, both sentences, all 13 states) are in
[`outputs/tables/`](outputs/tables/).

## Reproduce

Python 3.12 and [uv](https://docs.astral.sh/uv/). Torch comes from the CPU index (MPS works on Apple silicon);
no GPU is needed.

```bash
uv sync --group dev
uv run pytest -q                 # offline tests on synthetic data (a planted helix, pure noise, a toy vocabulary)
uv run pytest -q -m model        # the tests that need the real GPT-2 weights
```

The result files of the full run are committed in `experiments/results/`, so the tables and this README can be
rebuilt without touching the model:

```bash
make tables                      # → outputs/tables/
make readme                      # → README.md, every number read from the result files
make figures                     # → outputs/figures/ (figures whose cached inputs in data/ are missing are skipped)
```

The whole chain, from the weights to the figures (it downloads GPT-2 once into `data/cache/`):

```bash
make smoke                       # quick run: 20 shuffles, outputs flagged and kept out of the tables
make baseline                    # the full run: inventory → wpe → wte → cosine → capture → sweep → drawings → tables → figures → readme
```

## Layout

```text
math-ia-gpt/
├── README.md            generated from docs/readme_template.md by experiments/readme.py
├── docs/                the protocol, and the template of this README
├── src/mathia/          the library: weights, inventory, vectors, features (the rules), fit (least squares,
│                        VE, shuffle null, amplitude and phase), sweep, cosine, validation, results, tables
├── experiments/         one script per step; results/ holds the result files (JSON with provenance)
├── tests/               pytest; `model`-marked tests need the real weights
├── outputs/             generated tables (.md, .csv, .tex) and figures (.png, .pdf)
└── data/                git-ignored caches (weights, hidden states, fitted planes), regenerable
```

## Documentation

| Document                                           | Content                                                                                       |
|----------------------------------------------------|-----------------------------------------------------------------------------------------------|
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md)             | The protocol fixed before the run: the objects, the rules, the fit, the luck test, the checks |
| [`outputs/tables/`](outputs/tables/)               | Tables 1–4 (inventory, dictionary, validation, layers) and the two headline tables            |
| [`outputs/figures/`](outputs/figures/)             | Figures 1–9 and the headline figures (`main_*`)                                               |
| [`src/mathia/headline.py`](src/mathia/headline.py) | Which part of the results the headline tables and figures show                                |

## Credits

- Part of the code and of the protocol was written with the help of an AI assistant (Claude, Anthropic).
- GPT-2 weights: OpenAI, via `openai-community/gpt2` on Hugging Face.

## References

- Kantamneni, S. & Tegmark, M. (2025). "Language Models Use Trigonometry to Do Addition." arXiv:2502.00873.
- Yedidia, A. (2023). "GPT-2's positional embedding matrix is a helix." LessWrong.
- Press, O. & Wolf, L. (2017). "Using the Output Embedding to Improve Language Models." EACL 2017.
- Mu, J. & Viswanath, P. (2018). "All-but-the-Top." ICLR 2018.
- Timkey, W. & van Schijndel, M. (2021). "All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality." EMNLP 2021,
  arXiv:2109.04404.

---

<details>
<summary>Résumé en français</summary>

Projet de mathématiques sur la façon dont GPT-2 range les nombres. Chaque nombre est un vecteur de 768
valeurs; on cherche si ces vecteurs placent les nombres sur une droite (leur taille) et sur un cercle (leur
dernier chiffre), avec quelle force, et où : dans le dictionnaire `wte` ou dans les 12 couches. Chaque règle
est ajustée par moindres carrés sur les nombres 0–{{inv/space/hi}} (écrits `" 42"`) et notée par la variance
expliquée, comparée à une barre de chance obtenue en mélangeant les étiquettes 200 fois. Dans le
dictionnaire, la droite explique {{dict/full/linear/ve}} % de la variance (barre {{dict/full/linear/p99}} %) et
le cercle du dernier chiffre {{dict/full/period_10/ve}} % (barre {{dict/full/period_10/p99}} %) : faible, mais
au-dessus de la chance. Droite et logarithme ne se distinguent pas (r = {{calc/r_n_logn/10-99}} entre n et
ln(n + 1) sur 10–99). Les deux structures sont déjà dans le dictionnaire, et les couches les renforcent : à la
couche 11, la droite atteint {{layer/full/linear/L11}} % et le cercle {{layer/full/period_10/L11}} % (× {{layer/full/period_10/growth}}). La méthode est d'abord
validée sur l'hélice connue des vecteurs de
position (`wpe`) : {{wpe/vestar}} % sur un plafond de {{wpe/vepca3}} %. Le dépôt contient le protocole, le code
Python, les fichiers de résultats, les tableaux et les figures.

</details>
