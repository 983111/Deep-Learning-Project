"""
character_level_lstm/train.py
─────────────────────────────
Trains the character-level LSTM on a small built-in corpus.
Usage:
    python train.py                  # default 500 epochs
    python train.py --epochs 1000    # more epochs
    python train.py --epochs 200 --lr 5e-3
"""

import argparse
import json
import os
import numpy as np
from model import LSTMCell, EmbeddingLayer, LinearDecoder, Adam, softmax

# ─── Default training corpus ────────────────────────────────────────────────────
CORPUS = """
hello how are you
hello world this is a test
how are you doing today
the quick brown fox jumps over the lazy dog
machine learning is fascinating
neural networks learn from data
deep learning uses multiple layers
recurrent networks handle sequences
long short term memory networks remember context
hello my name is claude
how is the weather today
i love learning new things every day
language models predict the next token
characters form words and words form sentences
the cat sat on the mat
to be or not to be that is the question
she sells seashells by the seashore
peter piper picked a peck of pickled peppers
"""

# ─── Vocabulary ─────────────────────────────────────────────────────────────────

def build_vocab(text):
    chars = sorted(set(text))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    return c2i, i2c, len(chars)


# ─── Single sequence forward + backward (BPTT) ──────────────────────────────────

def forward_backward(seq_indices, embed, lstm, decoder, h0=None, c0=None):
    """
    seq_indices : list of int, length T+1 (input[0..T-1] → target[1..T])
    Returns total cross-entropy loss, gradients dict, final (h, c)
    """
    T = len(seq_indices) - 1
    H = lstm.H

    h = h0 if h0 is not None else np.zeros(H)
    c = c0 if c0 is not None else np.zeros(H)

    # ── Forward ──────────────────────────
    embeds, caches_lstm = [], []
    hs, cs = [h], [c]
    logits_list = []
    loss = 0.0

    for t in range(T):
        x_idx    = seq_indices[t]
        tgt_idx  = seq_indices[t + 1]

        e        = embed.forward(x_idx)          # (embed_dim,)
        h, c, cache = lstm.forward(e, hs[-1], cs[-1])
        logits   = decoder.forward(h)            # (vocab,)
        probs    = softmax(logits)

        loss    -= np.log(probs[tgt_idx] + 1e-12)

        embeds.append(e)
        caches_lstm.append(cache)
        hs.append(h); cs.append(c)
        logits_list.append((logits, probs, tgt_idx))

    # ── Backward (BPTT) ──────────────────
    dh_next = np.zeros(H)
    dc_next = np.zeros(H)

    # Accumulate grads
    dW_x = np.zeros_like(lstm.W_x)
    dW_h = np.zeros_like(lstm.W_h)
    db   = np.zeros_like(lstm.b)
    dWd  = np.zeros_like(decoder.W)
    dbd  = np.zeros_like(decoder.b)
    dE   = np.zeros_like(embed.E)

    for t in reversed(range(T)):
        logits, probs, tgt_idx = logits_list[t]

        # Softmax + cross-entropy gradient
        d_logits       = probs.copy()
        d_logits[tgt_idx] -= 1.0           # gradient of CE w.r.t. logits

        dh_decoder, dec_grads = decoder.backward(d_logits)
        dWd += dec_grads["W"]
        dbd += dec_grads["b"]

        dh = dh_decoder + dh_next

        dx, dh_next, dc_next, lstm_grads = lstm.backward(dh, dc_next, caches_lstm[t])

        dW_x += lstm_grads["W_x"]
        dW_h += lstm_grads["W_h"]
        db   += lstm_grads["b"]

        # Embedding gradient
        dE[seq_indices[t]] += dx

    grads = {
        "lstm_W_x": dW_x, "lstm_W_h": dW_h, "lstm_b": db,
        "dec_W": dWd,      "dec_b": dbd,
        "emb_E": dE,
    }
    return loss / T, grads, hs[-1], cs[-1]


# ─── Param / grad dicts helpers ─────────────────────────────────────────────────

def get_params(embed, lstm, decoder):
    return {
        "lstm_W_x": lstm.W_x, "lstm_W_h": lstm.W_h, "lstm_b": lstm.b,
        "dec_W":    decoder.W, "dec_b":   decoder.b,
        "emb_E":    embed.E,
    }


# ─── Inference ──────────────────────────────────────────────────────────────────

def predict(seed: str, c2i, i2c, embed, lstm, decoder,
            max_len: int = 60, temperature: float = 0.8) -> str:
    """
    Given a seed string, autoregressively predict next characters.
    temperature < 1  → more focused / deterministic
    temperature > 1  → more creative / random
    """
    h = np.zeros(lstm.H)
    c = np.zeros(lstm.H)

    # Warm up on seed
    for ch in seed:
        if ch not in c2i:
            continue
        e = embed.forward(c2i[ch])
        h, c, _ = lstm.forward(e, h, c)

    result = seed
    current_char = seed[-1] if seed else "\n"

    for _ in range(max_len):
        idx = c2i.get(current_char, c2i.get(" ", 0))
        e   = embed.forward(idx)
        h, c, _ = lstm.forward(e, h, c)
        logits   = decoder.forward(h)

        # Temperature sampling
        logits_t = logits / temperature
        probs    = softmax(logits_t)
        next_idx = np.random.choice(len(probs), p=probs)
        next_ch  = i2c[next_idx]

        result += next_ch
        current_char = next_ch
        if next_ch == "\n":
            break

    return result


# ─── Main training loop ──────────────────────────────────────────────────────────

def train(epochs=500, embed_dim=16, hidden_size=128, lr=1e-3, seq_len=25):
    text = CORPUS.strip().lower()
    c2i, i2c, vocab_size = build_vocab(text)

    print(f"Vocabulary size : {vocab_size} characters")
    print(f"Corpus length   : {len(text)} characters")
    print(f"Architecture    : Embedding({vocab_size}→{embed_dim}) → "
          f"LSTM({embed_dim}→{hidden_size}) → Linear({hidden_size}→{vocab_size})")
    print(f"Optimizer       : Adam  lr={lr}")
    print("─" * 60)

    # Model components
    embed   = EmbeddingLayer(vocab_size, embed_dim)
    lstm    = LSTMCell(embed_dim, hidden_size)
    decoder = LinearDecoder(hidden_size, vocab_size)
    opt     = Adam(lr=lr)

    # Encode full corpus
    indices = [c2i[c] for c in text]

    best_loss = float("inf")
    history   = []

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        n_batches  = 0

        # Slide a window over the corpus
        for start in range(0, len(indices) - seq_len - 1, seq_len // 2):
            chunk = indices[start: start + seq_len + 1]
            loss, grads, _, _ = forward_backward(chunk, embed, lstm, decoder)

            # Gradient clipping (prevents exploding gradients)
            total_norm = np.sqrt(sum(np.sum(g**2) for g in grads.values()))
            clip = 5.0
            if total_norm > clip:
                scale = clip / (total_norm + 1e-8)
                grads = {k: v * scale for k, v in grads.items()}

            params = get_params(embed, lstm, decoder)
            opt.step(params, grads)

            epoch_loss += loss
            n_batches  += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        history.append(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss

        if epoch % 50 == 0 or epoch == 1:
            sample = predict("hel", c2i, i2c, embed, lstm, decoder,
                             max_len=40, temperature=0.7)
            print(f"Epoch {epoch:4d} | Loss: {avg_loss:.4f} | "
                  f"Best: {best_loss:.4f}")
            print(f"  Sample › '{sample.strip()}'")
            print()

    print("─" * 60)
    print("Training complete!")

    # ── Final demonstrations ──────────────────────────────────────────
    print("\n📊 Final predictions (temperature=0.5, greedy-ish):\n")
    seeds = ["hel", "how", "the", "mac", "neu", "i l"]
    for seed in seeds:
        out = predict(seed, c2i, i2c, embed, lstm, decoder,
                      max_len=50, temperature=0.5)
        print(f"  Input: '{seed}'  →  '{out.strip()}'")

    # ── Save artefacts ───────────────────────────────────────────────
    os.makedirs("saved_model", exist_ok=True)
    np.savez("saved_model/weights.npz",
             emb_E=embed.E, lstm_W_x=lstm.W_x, lstm_W_h=lstm.W_h,
             lstm_b=lstm.b, dec_W=decoder.W, dec_b=decoder.b)
    meta = {"vocab": c2i, "embed_dim": embed_dim,
            "hidden_size": hidden_size, "vocab_size": vocab_size}
    with open("saved_model/meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    with open("saved_model/loss_history.json", "w") as f:
        json.dump(history, f)

    print("\n✅ Model saved to saved_model/")
    return history, c2i, i2c, embed, lstm, decoder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train char-level LSTM")
    parser.add_argument("--epochs",      type=int,   default=500)
    parser.add_argument("--embed_dim",   type=int,   default=16)
    parser.add_argument("--hidden_size", type=int,   default=128)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--seq_len",     type=int,   default=25)
    args = parser.parse_args()

    train(epochs=args.epochs, embed_dim=args.embed_dim,
          hidden_size=args.hidden_size, lr=args.lr, seq_len=args.seq_len)
