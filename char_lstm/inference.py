"""
character_level_lstm/inference.py
──────────────────────────────────
Load a trained model and predict interactively.

Usage:
    # After training:
    python inference.py                        # interactive REPL
    python inference.py --seed "hel" --temp 0.7
    python inference.py --seed "how" --len 80
"""

import argparse
import json
import numpy as np
from model import LSTMCell, EmbeddingLayer, LinearDecoder, softmax


def load_model(model_dir="saved_model"):
    with open(f"{model_dir}/meta.json") as f:
        meta = json.load(f)

    weights = np.load(f"{model_dir}/weights.npz")

    c2i         = meta["vocab"]
    i2c         = {int(i): c for c, i in c2i.items()}
    embed_dim   = meta["embed_dim"]
    hidden_size = meta["hidden_size"]
    vocab_size  = meta["vocab_size"]

    embed              = EmbeddingLayer(vocab_size, embed_dim)
    lstm               = LSTMCell(embed_dim, hidden_size)
    decoder            = LinearDecoder(hidden_size, vocab_size)

    embed.E            = weights["emb_E"]
    lstm.W_x           = weights["lstm_W_x"]
    lstm.W_h           = weights["lstm_W_h"]
    lstm.b             = weights["lstm_b"]
    decoder.W          = weights["dec_W"]
    decoder.b          = weights["dec_b"]

    return c2i, i2c, embed, lstm, decoder


def predict(seed, c2i, i2c, embed, lstm, decoder,
            max_len=80, temperature=0.7):
    h = np.zeros(lstm.H)
    c = np.zeros(lstm.H)

    for ch in seed:
        if ch not in c2i:
            continue
        e = embed.forward(c2i[ch])
        h, c, _ = lstm.forward(e, h, c)

    result = seed
    current_char = seed[-1] if seed else " "

    for _ in range(max_len):
        idx = c2i.get(current_char, c2i.get(" ", 0))
        e   = embed.forward(idx)
        h, c, _ = lstm.forward(e, h, c)
        logits   = decoder.forward(h)

        logits_t = logits / temperature
        probs    = softmax(logits_t)
        next_idx = np.random.choice(len(probs), p=probs)
        next_ch  = i2c[next_idx]

        result += next_ch
        current_char = next_ch
        if next_ch == "\n":
            break

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",  type=str,   default=None)
    parser.add_argument("--temp",  type=float, default=0.7)
    parser.add_argument("--len",   type=int,   default=80)
    parser.add_argument("--model", type=str,   default="saved_model")
    args = parser.parse_args()

    print("Loading model...")
    c2i, i2c, embed, lstm, decoder = load_model(args.model)
    print(f"✅ Model loaded  (vocab={len(c2i)}, hidden={lstm.H})\n")

    if args.seed:
        result = predict(args.seed, c2i, i2c, embed, lstm, decoder,
                         max_len=args.len, temperature=args.temp)
        print(f"Input  : '{args.seed}'")
        print(f"Output : '{result.strip()}'")
    else:
        print("Interactive mode — type a seed string (or 'quit' to exit)\n")
        while True:
            seed = input("Seed > ").strip().lower()
            if seed in ("quit", "exit", "q"):
                break
            if not seed:
                continue
            for temp in [0.5, 0.8, 1.1]:
                out = predict(seed, c2i, i2c, embed, lstm, decoder,
                              max_len=60, temperature=temp)
                label = ["focused", "balanced", "creative"][int(temp*10 % 3)]
                print(f"  temp={temp} ({label:8s}) → '{out.strip()}'")
            print()


if __name__ == "__main__":
    main()
