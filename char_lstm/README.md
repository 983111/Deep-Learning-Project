# Shakespearean Text Generator using a Character-Level LSTM

This project implements a character-level LSTM language model from scratch in NumPy. The model learns patterns in a small text corpus and generates next-character predictions autoregressively from a seed string.

## Project Overview

The pipeline is:

1. Convert characters to integer IDs.
2. Map IDs to dense vectors with an embedding layer.
3. Process sequences with an LSTM cell.
4. Decode hidden states to vocabulary logits.
5. Sample next characters with softmax and temperature scaling.

## Repository Structure

```
char_lstm/
├── model.py        # LSTM cell, embedding, decoder, Adam optimizer
├── train.py        # Training loop and model serialization
├── inference.py    # Inference CLI and interactive generation
├── visualize.py    # Loss visualization (ASCII + PNG via matplotlib)
└── README.md
```

## Dependencies

Install dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Direct dependencies:

- numpy
- matplotlib

## Quick Start

Run commands from the `char_lstm/` directory.

```bash
cd char_lstm
python train.py --epochs 500
python visualize.py
python inference.py --seed "to be" --temp 0.8 --len 120
```

You can also run interactive inference:

```bash
python inference.py
```

## Training Loss Visualization

After running `python visualize.py`, the training loss image is saved to:

- `char_lstm/saved_model/loss_curve.png`

Embed it in this README once generated:

```markdown
![Training loss curve](saved_model/loss_curve.png)
```

Expected embedded result:

![Training loss curve](saved_model/loss_curve.png)

## Sample Generated Output

Example generated text (representative):

```text
Seed: to be
Output: to be that is the question and the world is a test of learning
```

## Reproducibility Notes

- Training is stochastic due to random initialization and probabilistic sampling.
- Use the same dependency versions in `requirements.txt` for consistent behavior across machines.
- Generated text quality improves with more epochs and larger hidden size.
