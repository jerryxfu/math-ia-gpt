# Protocol: what is measured, how, and what counts

This protocol was fixed before the run. Every script in `experiments/` implements one numbered item below, and every table and figure in `outputs/` is specified
here. The code refers to it by section (for example `docs/PROTOCOL.md §3.3`).

Each step is stated as mathematics first and as code second: the work is the regressions and the geometry; extracting vectors from the model is plumbing.

---

## 1. Objects

- **The model.** GPT-2-small, Hugging Face id `openai-community/gpt2`: vocabulary V = 50 257 tokens, width d = 768, L = 12 layers, context 1024.
- **The dictionary** `wte` ∈ ℝ^(50257×768): one row per token. Row t is "what the model knows about token t before reading anything". Weight tying: the same
  matrix is used at the output, so every next-token probability is a dot product against these rows (Press & Wolf 2017).
- **The positional matrix** `wpe` ∈ ℝ^(1024×768): one row per position; encodes word order, not quantity.
- **Hidden states.** For an input of tokens, layer ℓ ∈ {0, …, 12} produces one vector per position. `hidden_states[0]` = `wte[token]` + `wpe[position]`;
  `hidden_states[12]` has the final LayerNorm applied (Hugging Face convention). We read the vector at the number's position only. **The dictionary is always
  `wte`, never `hidden_states[0]`**, which already contains the positional vector.
- **A "source"** is one matrix of vectors indexed by n: S1 `wte` bare form, S2 `wte` space form, S3 `wpe` (indexed by position), S4 hidden states per layer and
  template. All analysis code takes a source (Y ∈ ℝ^(m×d), labels n ∈ ℝ^m) and nothing else.

## 2. Step 0 — Inventory (design constraint)

Which integers are a single token? For each n ∈ {0, …, 1000} check whether the string `"n"` (bare) and `"Ġn"` = `" n"` (space form, the one that appears
mid-sentence) is a key of `vocab.json`. Report, per form: the count, the longest contiguous run starting at 0 (the **clean range** [0, hi]), and the first gaps
after it. Also the numbers that are single tokens in **both** forms.

**Decision rule.** All dictionary fits use the clean range of the form under study. Bands (§3.8) are cut inside it. A study over a set with holes is hard to
defend, so the clean range is a design constraint.

Output: `experiments/results/inventory.json`; Table 1.

## 3. The mathematics of one fit (used identically for every source)

Let Y ∈ ℝ^(m×d) be the m vectors of a source, one row per number n_i. Let ȳ be the mean row.

**3.1 Centring.** Y_c = Y − 1·ȳᵀ. Language-model vectors share a large common component (Mu & Viswanath 2018) that would inflate every fit. Report ‖ȳ‖ and the
mean row norm so the size of that common component is a number.

**3.2 Feature sets (the models).** For a feature set X ∈ ℝ^(m×k) (k columns, functions of n only), fit each coordinate j of Y_c by least squares with an
intercept:

y_j ≈ X β_j + c_j, minimising Σ_i (y_ij − (Xβ_j)_i − c_j)².

This is the ordinary k-unknown regression, done 768 times; the matrix form β = (XᵀX)⁻¹XᵀY is compact notation for those 768 small linear systems.

The pre-registered feature sets:

| name           | columns (functions of n)                | k                                                 | role                                                   |
|----------------|-----------------------------------------|---------------------------------------------------|--------------------------------------------------------|
| `linear`       | n                                       | 1                                                 | straight number line                                   |
| `log`          | ln(n + 1)                               | 1                                                 | compressed number line (n starts at 0, hence +1)       |
| `digits`       | indicator columns for 1-, 2-, 3-digit n | 2 (three indicators that add up to the intercept) | **control**: a staircase, not a shape anyone predicted |
| `period_2`     | cos(2πn/2), sin(2πn/2)                  | 1 (two columns; sin(πn) = 0)                      | parity circle                                          |
| `period_5`     | cos(2πn/5), sin(2πn/5)                  | 2                                                 | "ends in 0 or 5" circle                                |
| `period_10`    | cos(2πn/10), sin(2πn/10)                | 2                                                 | last-digit circle                                      |
| `period_100`   | cos(2πn/100), sin(2πn/100)              | 2                                                 | second-to-last-digit circle                            |
| `helix_linear` | n + all four circles                    | 8 (nine columns, rank 8)                          | the helix basis of Kantamneni & Tegmark                |
| `helix_log`    | ln(n + 1) + all four circles            | 8 (nine columns, rank 8)                          | a variant: does a compressed axis fit better?          |

Nothing else enters the tables. The periods {2, 5, 10, 100} come from base-10 notation and were fixed before looking at the data. A period scan over all T is
run only in the `wpe` validation (§4), where the period is not a claim about numbers.

k is the number of linearly independent columns: k = rank([X, 1]) − 1. Because sin(πn) = 0 for every integer n, `period_2` has k = 1 and the two helices have
k = 8, not 9. The null (§3.6) uses the same columns, so verdicts are unaffected; the analytic anchor (§3.7) uses the rank.

**3.3 Variance explained (the referee).** With residual matrix E = Y_c − Xβ − 1cᵀ,

VE = 1 − Σ_ij E_ij² / Σ_ij (Y_c)_ij².

One number per model per source; scale-free, so it can be compared across bands, forms and layers. VE is the variance-weighted average of the 768 per-coordinate
R² values. *Robustness variant (stored, not headline):* VE_std, the same after dividing each coordinate by its standard deviation, so that a few high-variance
coordinates (GPT-2 has some; Timkey & van Schijndel 2021) cannot dominate. If VE and VE_std disagree about a verdict, say so.

**3.4 Amplitude and phase (the circle's plane).** For a period model, coordinate j gets a pair (a_j, b_j). The identity a cos x + b sin x = A cos(x − φ) with
A = √(a² + b²), φ = atan2(b, a) turns the pair into an amplitude (how much coordinate j takes part in the circle) and a phase. The two coefficient vectors a =
(a_j), b = (b_j) ∈ ℝ^768 span the **plane of the circle**; orthonormalise them (Gram–Schmidt) to get the basis used for the wheel figure. The amplitude letter
is A, not R, to avoid the collision with R².

**3.5 The magnitude direction.** The `linear` fit's coefficient vector β_lin ∈ ℝ^768, normalised, is the direction along which the vectors move as n grows; the
projection p_i = (Y_c)_i · β̂_lin is each number's position on the fitted number line (the number-line figure). The `log` fit gives the same construction with
ln(n + 1).

**3.6 The shuffle null (what luck produces).** Permute the labels n (equivalently the rows of X), refit, record VE; repeat 200 times with a fixed seed. Store
the null's mean, standard deviation, 95th and 99th percentiles. **Criterion (pre-registered): a model is "above chance" iff VE > null p99.** The null has
exactly the number of free parameters of the model, so it answers "how much would k arbitrary features explain by luck on these m points?".

**3.7 Analytic anchor.** The expected VE of a k-feature regression with intercept on m points, under the shuffle null, is k/(m − 1). Store
`analytic_null = k/(m − 1)` beside each null mean and check that they agree.

For the shuffle null this expectation is **exact**, for any data: averaged over all m! orderings of the labels, the fitted share of variance is k/(m − 1).
`tests/test_null.py` checks it over all 8! orderings of a small set. (For pure Gaussian noise each coordinate's R² is a Beta(k/2, (m − k − 1)/2) variable with
the same mean.) The 768 coordinates do not average independently: the null's spread is set by the effective number of directions the data spread over (the
participation ratio of the eigenvalues), which is why the null widens at deeper layers.

**3.8 Bands.** A "band" is a sub-range of n on which the whole model set is refit after re-centring. Pre-registered bands: `full` = the clean range;
`band10-99`; `band100-hi` if the clean range reaches at least 199 (≥ 100 numbers). Inside a band the digit count is constant, so whatever survives there is
about magnitude, not about token length. The `digits` model is fitted only on `full` (it is constant inside a band).

## 4. Step 1 — Validation on `wpe` (a known answer)

Purpose: prove the pipeline recovers documented structure before it is pointed at the numbers. Yedidia (2023): for GPT-2-small, the top-3 PCA subspace
explains ≈ 90 % of `wpe`'s variance and the positions trace a helix in it; positions 0 and 1023 are outliers.

Protocol (labels n = position, rows 1..1022 after excluding the two outliers, centred):

1. **Ceiling.** VE of the best rank-3 linear description: VE_PCA3 = (λ₁ + λ₂ + λ₃)/Σλ from the eigenvalues of the covariance. Target ≈ 0.90. PCA is used here
   only as the ceiling — the best any 3-column feature set could do.
2. **Period scan (validation only, not a claim about numbers).** For T on a log-spaced grid from 4 to 2048 (≈ 60 values), fit `helix_1(T)` = {n, cos(2πn/T), sin
   (2πn/T)} (k = 3) and record VE(T). Report T* = argmax and VE(T*). Store the whole curve.
3. **Pass criterion (pre-registered).** VE(T*) ≥ 0.6 · VE_PCA3 and VE(T*) > null p99 by a wide margin (for m = 1022, k = 3 the analytic null is 0.3 %). Under
   this criterion the regression helix recovers most of what the unconstrained 3-D subspace can, which is what "the method finds the known helix" means in
   numbers. If the criterion fails, the pipeline is not trusted on numbers until the reason is found.
4. Also fit the number model set (§3.2) on `wpe` as a **negative control**: the periods {2, 5, 10, 100} are claims about base-10 text, not about positions; they
   should not stand out here.

Output: `experiments/results/wpe.json` (models + scan curve); Table 3; Fig. 1.

## 5. Step 2 — The dictionary (`wte`)

For form ∈ {bare, space} and band ∈ {full, band10-99, band100-hi}: take the rows of `wte` for the numbers of the band, centre, fit the model set, run the null.
Store one result file per (form, band). Additionally, for the wheel and number-line figures, store the fitted quantities of §3.4–3.5 for the 100 numbers 0–99
(the range Kantamneni & Tegmark used) in `data/fitted/`.

**Cosine similarity by gap (a fit-free look).** For gap g = 1..max(50, hi/5): c(g) = mean over valid i of cos(y_i, y_{i+g}) on the centred rows. Store the curve
and the count per gap. Spikes at multiples of 10 (and 5, 2, 100) are the signature of the circles without any regression; an intuitive companion to the VE
table, not a replacement for it.

Output: `experiments/results/wte_{form}_{band}.json`, `experiments/results/cosine_gap_wte_{form}.json`; Table 2; Figs. 2–6.

## 6. Step 3 — The layer sweep (hidden states)

**Templates.** A = `"The number {n}"`, B = `"x = {n}"`, with `{n}` in space form. Tokenisation must give the number token at **index 2** in both templates for
every n of the clean (space-form) range and a constant sequence length; the capture code asserts both and refuses to run otherwise. GPT-2 is causal: the hidden
state at the number's position depends only on the prefix and the number, so no suffix is needed and none is used. Both templates share the prefix length, hence
the same positional vector `wpe[2]`, so any difference between A and B is context, not position.

**Capture.** One forward pass per number (batched), `output_hidden_states=True`, take the vector at index 2 at each of the 13 states (layers 0–12). Save H ∈ ℝ^
(13×m×768) as float32 to `data/hidden/{template}_space.npz` (a few MB; git-ignored, regenerable in seconds).

**Fits.** For each layer ℓ: Y = H[ℓ], centre across n, fit the model set, run the null — exactly §3, nothing layer-specific. Bands as in §3.8 (full and
band10-99). Compare layers only through VE (each layer has its own scale; LayerNorm lives inside the blocks).

**Reading the curves.** Layer 0 = `wte` + a constant → identical to the dictionary result after centring (a built-in check: the layer-0 row of Table 4 must
match Table 2's space-form row; the code asserts it within 1e-6). Rising curves mean the layers build the structure; flat curves mean it is stored in the
dictionary; a peak in the middle means it is assembled and then repurposed.

Output: `experiments/results/sweep_{template}_{band}.json` (layers nested); Table 4; Figs. 7–8.

## 7. Figures

All generated by `experiments/viz.py` from result and fitted files, into `outputs/figures/`; PNG 200 dpi + PDF; one fixed palette in `viz.py`.

| id     | file                      | content                                                                                                                                                                                                                                   | source files                        |
|--------|---------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------|
| Fig. 1 | `fig1_wpe_validation`     | left: VE(T) of the period scan with T* marked and VE_PCA3 as a dashed ceiling; right: positions 1..1022 projected on the fitted plane at T*, coloured by position (the ring), plus the linear projection (the axis) — together, the helix | `wpe.json`, `data/fitted/wpe_*.npz` |
| Fig. 2 | `fig2_dims_peek`          | 2×2: the two most log-shaped and the two most period-10-shaped coordinates of `wte` bare 0..hi plotted against n (the "just look at it" figure; the cliff at 100 is visible)                                                              | `data/cache/wte.npy`                |
| Fig. 3 | `fig3_numberline`         | projection of `wte` bare 0..99 (and full range in a second panel) on the fitted magnitude direction vs n, with the linear and log fits overlaid and their VE in the legend                                                                | `data/fitted/wte_bare_*.npz`        |
| Fig. 4 | `fig4_lastdigit_wheel`    | 2×2 small multiples: `wte` bare 0..99 projected on the fitted plane of T = 2, 5, 10, 100, coloured by n mod T; ten spokes at T = 10 if the circle is real                                                                                 | `data/fitted/wte_bare_band0-99.npz` |
| Fig. 5 | `fig5_ve_by_model`        | grouped bars: VE per model, one group per band (full, 10–99, 100–hi) for `wte` bare; null p99 drawn as a marker on each bar; space form as a second panel                                                                                 | `wte_*.json`                        |
| Fig. 6 | `fig6_cosine_by_gap`      | c(g) vs g for `wte` bare (space form as a faint second line), multiples of 10 ticked                                                                                                                                                      | `cosine_gap_*.json`                 |
| Fig. 7 | `fig7_structure_vs_depth` | VE vs layer 0–12, one line per model (fixed colours), template A solid, B dashed, null p99 band shaded, band10-99 in a second panel                                                                                                       | `sweep_*.json`                      |
| Fig. 8 | `fig8_wheel_by_layer`     | the T = 10 wheel at layers 0, 2, 4, 6, 8, 10, 12 for template A (watching the wheel form)                                                                                                                                                 | `data/fitted/sweep_A_*.npz`         |
| Fig. 9 | `fig9_helix3d`            | 3-D render: magnitude axis × period-10 plane for `wte` bare 0..99, labelled "visualisation"                                                                                                                                               | `data/fitted/`                      |

**Headline figures** (`main_*`). They redraw a part of Figs. 3, 4, 6, 7 and 8 with the subset named in `src/mathia/headline.py`: three rules (linear, log,
period 10), the space form, template A, layers 0 to 11. `main_numberline`, `main_wheel10` (layer 0 and layer 11, same scale), `main_cosine_by_gap`,
`main_layers`; plus `main_theory_circle`, which reads no data and draws a + b on a circle of period 10 as a rotation. The drawing data on 10–99 come from
`experiments/fit_drawings.py`, which checks them against the stored scores before writing.

Palette (Okabe–Ito, colour-blind safe, one fixed colour per model in every figure): linear `#0072B2`, log `#56B4E9`, digits `#7F7F7F`, period 2 `#E69F00`,
period 5 `#D55E00`, period 10 `#009E73`, period 100 `#CC79A7`, helix-linear black solid, helix-log black dashed. Wheel colours: `tab10` by residue class. Null:
grey band.

## 8. Tables

All generated by `experiments/results_to_tables.py` into `outputs/tables/`, each as `.md`, `.csv` and a LaTeX booktabs fragment `.tex`.

- **Table 1 — inventory.** Per form: single-token count in 0..1000, clean range, first gaps; the "both forms" range.
- **Table 2 — dictionary.** Rows = models; columns = (form, band); cell = VE % with null p99 in parentheses, ★ when above chance, † when T ≥ band length (one
  cycle or less — interpret with care).
- **Table 3 — validation.** VE_PCA3, T*, VE(T*), null p99, pass/fail; plus the negative-control rows.
- **Table 4 — sweep.** Rows = layers 0–12; columns = models; one table per template and band; plus the equal-weights companion (VE and VE_std by layer).
- **Headline tables.** `main_dictionary` and `main_layers`: the subset of `src/mathia/headline.py`, each score beside its luck bar (the null p99) and luck's
  average k/(m − 1).
- `all_results_flat.csv` with every (source, form, band, template, layer, model, k, ve, ve_std, null_mean, null_sd, null_p95, null_p99, analytic_null,
  above_chance).

## 9. Provenance and hygiene

- Every result JSON records: schema version, source/form/band/template/layer, model id, range, m, d, centring stats, trials, seed, smoke flag, git commit, date,
  library versions.
- Smoke runs (`--smoke`: 20 null trials) are flagged `"smoke": true` and never enter tables or figures.
- Determinism: fixed seed for the null; the model runs in eval mode on CPU or MPS with float32; captures are regenerable.
- No number is typed by hand anywhere downstream: every table and figure is generated from the result files.
