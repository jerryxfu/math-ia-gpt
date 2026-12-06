"""Step 3 — templates, tokenisation assertions, hidden-state capture (docs/PROTOCOL.md §6).

Two fixed prefixes with the number at the same token index. GPT-2 is causal, so the state at the
number's position depends only on the prefix and the number; no suffix is used. Both templates
share the prefix length, hence the same positional vector, so any difference between A and B is
context, not position.

``hidden_states[0]`` = wte[token] + wpe[position] (never used as the dictionary, docs/PROTOCOL.md §1);
``hidden_states[12]`` has the final LayerNorm applied (Hugging Face convention).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mathia.inventory import token_string

TEMPLATES: dict[str, str] = {"A": "The number {n}", "B": "x = {n}"}
NUMBER_INDEX = 2
N_STATES = 13  # layers 0..12


def render(template: str, n: int) -> str:
    return template.format(n=int(n))


def check_tokenisation(tok, template: str, numbers) -> int:
    """Assert every rendered prompt has one length and the space-form number token at NUMBER_INDEX.

    ``tok`` needs ``encode(text) -> list[int]`` and ``get_vocab() -> dict``. Returns the common
    sequence length. Raises ``ValueError`` naming the first offending number; never drops numbers.
    """
    vocab = tok.get_vocab()
    length: int | None = None
    for n in numbers:
        ids = list(tok.encode(render(template, n)))
        if length is None:
            length = len(ids)
        if len(ids) != length:
            raise ValueError(
                f"template {template!r}: n={n} tokenises to {len(ids)} tokens, expected {length} "
                f"(the number must be one token and the prefix length constant)"
            )
        expected = vocab.get(token_string(int(n), "space"))
        if expected is None or len(ids) <= NUMBER_INDEX or ids[NUMBER_INDEX] != expected:
            raise ValueError(
                f"template {template!r}: n={n} — token at index {NUMBER_INDEX} is {ids[NUMBER_INDEX] if len(ids) > NUMBER_INDEX else None}, "
                f"expected the space-form token {expected} (ids={ids})"
            )
    if length is None:
        raise ValueError("no numbers given")
    return length


def capture(model, tok, template: str, numbers, batch_size: int = 64) -> np.ndarray:
    """H[ℓ, i, :] = hidden state at NUMBER_INDEX after layer ℓ for number i (13×m×768, float32)."""
    import torch

    numbers = [int(n) for n in numbers]
    check_tokenisation(tok, template, numbers)
    device = next(model.parameters()).device
    out = np.empty((N_STATES, len(numbers), model.config.n_embd), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(numbers), batch_size):
            chunk = numbers[start : start + batch_size]
            ids = torch.tensor(
                [tok.encode(render(template, n)) for n in chunk], dtype=torch.long, device=device
            )
            result = model(input_ids=ids, output_hidden_states=True)
            states = result.hidden_states
            assert len(states) == N_STATES, f"expected {N_STATES} hidden states, got {len(states)}"
            for layer, h in enumerate(states):
                out[layer, start : start + len(chunk)] = h[:, NUMBER_INDEX, :].float().cpu().numpy()
    return out


def save_capture(path: str | Path, H: np.ndarray, numbers, template: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, H=H.astype(np.float32), numbers=np.asarray(numbers, dtype=np.int64), template=np.array(template)
    )
    return path


def load_capture(path: str | Path) -> tuple[np.ndarray, np.ndarray, str]:
    with np.load(path) as z:
        return z["H"], z["numbers"], str(z["template"])


def layer0_matches_dictionary(H0: np.ndarray, rows_space: np.ndarray, tol: float = 1e-6) -> float:
    """The built-in check of docs/PROTOCOL.md §6: layer 0 centred equals the space-form dictionary rows centred.

    Returns the maximum absolute difference; raises ``AssertionError`` when it exceeds ``tol``.
    """
    a = np.asarray(H0, dtype=np.float64)
    b = np.asarray(rows_space, dtype=np.float64)
    diff = float(np.abs((a - a.mean(0)) - (b - b.mean(0))).max())
    if diff > tol:
        raise AssertionError(
            f"layer-0 state differs from the centred dictionary rows: max |diff| = {diff:.3e} > {tol}"
        )
    return diff
