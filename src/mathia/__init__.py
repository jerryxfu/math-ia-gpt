"""mathia — how GPT-2 represents numbers: a line, circles of fixed period, and where they live.

Map of the package (the mathematics of each step is in docs/PROTOCOL.md):

    weights     wte / wpe / vocab loading (transformers, or an HTTP range request without torch); model + tokenizer
    inventory   which integers are single tokens; contiguous runs; the clean range           (§2)
    vectors     rows for numbers; centring with its stats; bands                              (§3.1, §3.8)
    features    the pre-registered feature sets; PERIODS; effective k = rank                 (§3.2)
    fit         least squares, variance explained, shuffle null, k/(m-1) anchor,
                amplitude/phase, circle planes, magnitude direction                         (§3.3-3.7)
    sweep       templates, tokenisation assertions, hidden-state capture                     (§6)
    cosine      cosine similarity by gap                                                      (§5)
    validation  wpe: PCA ceiling, period scan, pass criterion                                (§4)
    results     result JSON schema v1 with provenance; flat loading                          (§9)
    tables      the tables, from the result files                                             (§8)
    headline    the subset shown by the headline tables and figures (main_*)
"""

__version__ = "0.1.0"
