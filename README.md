# path-to-gpt2

Building a language model from scratch, one step at a time — starting with Karpathy's
**makemore** and working up toward a GPT-2-style transformer.

Current stage: **MLP character-level language model** (makemore, part 2) —
embeddings, hidden layer, and minibatch training.

## What's in here

- `makemore.ipynb` — bigram model (makemore, part 1) on baby names:
  1. **Count-based bigram** — a 27x27 count table over the character alphabet,
     normalized into a probability table, used to sample name-like strings.
  2. **Evaluation** — log-likelihood of the data under the bigram model as the
     statistical measure of how well it predicts the next character.
  3. **Neural net bigram** — one-hot encode the previous character, dot it with a
     learned weight matrix `W` (27x27), exponentiate and normalize to get
     probabilities, train with cross-entropy loss. First with manual gradient
     descent, then with autograd (`loss.backward()`) over 1000 iterations.
- `makemore-2-mlp.ipynb` — MLP bigram model (makemore, part 2):
  1. **Context window** — predict the next character from the previous `block_size = 3`
     characters instead of just one.
  2. **Embeddings** — each character gets a learned 10-dim vector instead of a
     one-hot encoding; concatenate the context and flatten into one input vector.
  3. **Hidden layer** — a single `tanh` hidden layer (200 units) between the
     flattened embedding and the output logits; cross-entropy loss on the logits.
  4. **Minibatch training** — batches of 32 random examples instead of full-batch
     descent; train/dev/test split (80/10/10) to measure generalization loss.
  5. **Visualization & sampling** — scatter plot of the learned embedding
     dimensions, then sample plausible names from the trained model.
- `names.txt` — dataset: ~228k baby names (the makemore corpus).
- `src/path_to_gpt2/` — package skeleton for extracted modules (still empty;
  the working code lives in the notebook for now).

## Roadmap

1. [x] Bigram model — counting + neural net version
2. [x] MLP bigram — embeddings, hidden layer, minibatch training
3. [ ] MLP refinements — layer normalization, weight initialization, activation experiments
4. [ ] Convolutional / attention layers
5. [ ] Full transformer → GPT-2

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv from pyproject.toml + uv.lock
uv run jupyter lab      # launch the notebook
```

Dependencies: `torch`, `jupyterlab`, `matplotlib`, `ipykernel` (see `pyproject.toml`).

## Running

Open a notebook and run it top to bottom:

- `makemore.ipynb` — the bigram model; training loss drops over iterations and
  the sampled names become increasingly plausible.
- `makemore-2-mlp.ipynb` — the MLP model; watch the train/dev loss gap for
  overfitting, and the embedding scatter plot to see how similar characters
  cluster. The seed (`torch.Generator().manual_seed(2147483647)`) keeps results
  reproducible.
