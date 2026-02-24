"""
character_level_lstm/model.py
─────────────────────────────
Pure-NumPy LSTM implementation.

Architecture
------------
  Input char  →  one-hot  →  Embedding (E)
               →  LSTM cell (H hidden units)
               →  Linear decoder (vocab_size)
               →  Softmax
               →  predicted next char

Back-prop through time (BPTT) is implemented manually so you can
see every gradient flowing through gates — no framework magic.
"""

import numpy as np


# ─── Activations ───────────────────────────────────────────────────────────────

def sigmoid(x):
    return np.where(x >= 0,
                    1 / (1 + np.exp(-np.clip(x, -500, 500))),
                    np.exp(np.clip(x, -500, 500)) / (1 + np.exp(np.clip(x, -500, 500))))

def sigmoid_grad(s):          # s is already sigmoid(x)
    return s * (1 - s)

def tanh_grad(t):             # t is already tanh(x)
    return 1 - t ** 2

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


# ─── LSTM Cell (single time-step forward + backward) ───────────────────────────

class LSTMCell:
    """
    One LSTM cell.

    Gates (using combined weight matrix for efficiency):
        z = W_x @ x + W_h @ h_prev + b      shape: (4H,)
        f, i, g, o = split(z)               each (H,)
        f  = sigmoid(f)   (forget gate)
        i  = sigmoid(i)   (input  gate)
        g  = tanh(g)      (cell   gate / candidate)
        o  = sigmoid(o)   (output gate)
        c  = f*c_prev + i*g
        h  = o * tanh(c)
    """

    def __init__(self, input_size: int, hidden_size: int):
        H, D = hidden_size, input_size
        scale = 0.01

        # Combined weight matrix  [f | i | g | o]
        self.W_x = np.random.randn(4 * H, D)  * scale
        self.W_h = np.random.randn(4 * H, H)  * scale
        self.b   = np.zeros(4 * H)

        self.H = H

    def forward(self, x, h_prev, c_prev):
        """
        x      : (D,)
        h_prev : (H,)
        c_prev : (H,)

        Returns h, c, cache
        """
        H = self.H
        z = self.W_x @ x + self.W_h @ h_prev + self.b  # (4H,)

        f = sigmoid(z[     : H  ])
        i = sigmoid(z[  H  : 2*H])
        g = np.tanh( z[ 2*H: 3*H])
        o = sigmoid(z[ 3*H:     ])

        c = f * c_prev + i * g
        tanh_c = np.tanh(c)
        h = o * tanh_c

        cache = (x, h_prev, c_prev, f, i, g, o, c, tanh_c)
        return h, c, cache

    def backward(self, dh, dc, cache):
        """
        dh    : gradient w.r.t. h  (H,)
        dc    : gradient w.r.t. c  (H,) from future
        cache : saved from forward()

        Returns dx, dh_prev, dc_prev, grads_dict
        """
        x, h_prev, c_prev, f, i, g, o, c, tanh_c = cache
        H = self.H

        # Output gate
        do        = dh * tanh_c                        # (H,)
        dtanh_c   = dh * o                             # (H,)
        dc_total  = dc + dtanh_c * tanh_grad(tanh_c)  # (H,)

        # Cell state components
        df = dc_total * c_prev
        di = dc_total * g
        dg = dc_total * i
        dc_prev = dc_total * f

        # Pre-activation gradients
        df_raw = df * sigmoid_grad(f)
        di_raw = di * sigmoid_grad(i)
        dg_raw = dg * (1 - g**2)          # tanh gradient
        do_raw = do * sigmoid_grad(o)

        dz = np.concatenate([df_raw, di_raw, dg_raw, do_raw])  # (4H,)

        # Weight gradients
        dW_x = np.outer(dz, x)
        dW_h = np.outer(dz, h_prev)
        db   = dz

        # Input / state gradients
        dx     = self.W_x.T @ dz   # (D,)
        dh_prev = self.W_h.T @ dz  # (H,)

        grads = {"W_x": dW_x, "W_h": dW_h, "b": db}
        return dx, dh_prev, dc_prev, grads


# ─── Embedding Layer ────────────────────────────────────────────────────────────

class EmbeddingLayer:
    """Learnable character embeddings  vocab_size → embed_dim."""

    def __init__(self, vocab_size: int, embed_dim: int):
        self.E = np.random.randn(vocab_size, embed_dim) * 0.01
        self._last_idx = None

    def forward(self, idx: int):
        self._last_idx = idx
        return self.E[idx].copy()            # (embed_dim,)

    def backward(self, d_embed):
        dE = np.zeros_like(self.E)
        dE[self._last_idx] = d_embed
        return dE


# ─── Linear Decoder ─────────────────────────────────────────────────────────────

class LinearDecoder:
    """h → logits (vocab_size)."""

    def __init__(self, hidden_size: int, vocab_size: int):
        self.W = np.random.randn(vocab_size, hidden_size) * 0.01
        self.b = np.zeros(vocab_size)
        self._last_h = None

    def forward(self, h):
        self._last_h = h
        return self.W @ h + self.b     # (vocab_size,)

    def backward(self, d_logits):
        dW = np.outer(d_logits, self._last_h)
        db = d_logits
        dh = self.W.T @ d_logits
        return dh, {"W": dW, "b": db}


# ─── Adam Optimizer ─────────────────────────────────────────────────────────────

class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, params: dict, grads: dict):
        self.t += 1
        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])
            g = grads[key]
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * g**2
            m_hat = self.m[key] / (1 - self.beta1**self.t)
            v_hat = self.v[key] / (1 - self.beta2**self.t)
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
