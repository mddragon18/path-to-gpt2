# path-to-gpt2

Building a language model from scratch, one step at a time — starting with Karpathy's
**makemore** and working up toward a GPT-2-style transformer.

Current stage: **bigram character-level language model** (makemore, part 1).

## What's in here

- `makemore.ipynb` — the main notebook. Character-level bigram model on baby names:
  1. **Count-based bigram** — a 27x27 count table over the character alphabet,
     normalized into a probability table, used to sample name-like strings.
  2. **Evaluation** — log-likelihood of the data under the bigram model as the
     statistical measure of how well it predicts the next character.
  3. **Neural net bigram** — one-hot encode the previous character, dot it with a
     learned weight matrix `W` (27x27), exponentiate and normalize to get
     probabilities, train with cross-entropy loss. First with manual gradient
     descent, then with autograd (`loss.backward()`) over 1000 iterations.
- `names.txt` — dataset: ~228k baby names (the makemore corpus).
- `src/path_to_gpt2/` — package skeleton for extracted modules (still empty;
  the working code lives in the notebook for now).

## Roadmap

1. [x] Bigram model — counting + neural net version
2. [ ] MLP bigram — multi-layer network with hidden layer, activations, dropout
3. [ ] Convolutional / attention layers
4. [ ] Full transformer → GPT-2

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv from pyproject.toml + uv.lock
uv run jupyter lab      # launch the notebook
```

Dependencies: `torch`, `jupyterlab`, `matplotlib`, `ipykernel` (see `pyproject.toml`).

## Running

Open `makemore.ipynb` and run top to bottom. The seed (`torch.Generator().manual_seed(2147483647)`)
keeps results reproducible. Expected output: sampled names that look increasingly
plausible, and training loss dropping over iterations.
