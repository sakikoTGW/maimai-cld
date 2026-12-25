"""Frozen time reference for the additive CLD model (18 seeds per outer fold)."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import ndtr

_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
_TIMING = (
    "gap_s_log1p", "bpm_log1p", "pseudo_offset_s", "seconds_from_start_log1p",
    "local_nps_before", "local_nps_after", "packet_size_log1p",
    "on_beat_fraction", "subdivision_log2", "beat_phase",
)


@lru_cache(maxsize=3)
def _weights(fold):
    path = Path(__file__).with_name("weights") / f"temporal{fold}.npz"
    with np.load(path, allow_pickle=False) as state:
        return dict(state)


def _ranges(values):
    """Inclusive range maxima using overlapping power-of-two blocks."""
    n = len(values)
    table = [values]
    step = 1
    while 2 * step <= n:
        block = table[-1]
        table.append(np.maximum(block, np.roll(block, -step)))
        step *= 2
    table = np.stack(table)

    def maxima(lo, hi):
        levels = np.floor(np.log2(np.maximum(1, hi - lo + 1))).astype(int)
        start = np.minimum(lo, hi)
        end = hi + 1 - (1 << levels)
        return np.where(hi < lo, 0, np.maximum(table[levels, start], table[levels, end]))

    return maxima


def _features(packets, names, order):
    p = np.asarray(packets, dtype=np.float32)
    names = list(names)
    if p.ndim != 2 or p.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("Expected a matrix with one distinct name per packet channel")
    if len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("At least two finite packets are required")
    n = len(p)
    x = np.zeros((n, 114), dtype=np.float32)
    order = list(order)
    for name in _TIMING:
        x[:, order.index(name)] = p[:, names.index(name)]
    gap = np.maximum(np.expm1(x[:, order.index("gap_s_log1p")]).astype(float), 0)
    gap[0] = 0
    t = gap.cumsum()
    if not np.isfinite(t[-1]) or t[-1] <= 0:
        raise ValueError("Duration must be finite and positive")
    size = np.rint(np.expm1(x[:, order.index("packet_size_log1p")])).astype(float)
    bpm = np.expm1(x[:, order.index("bpm_log1p")])
    idx = np.arange(n)
    prefix = np.r_[0., np.cumsum(size)]
    max_size = _ranges(size)
    max_gap = _ranges(np.diff(t, prepend=0))
    # Channels 45:58 and the two instance-count columns per scale stay zero.
    windows = x[:, 58:106]
    for i, width in enumerate(_SCALES):
        left = t.searchsorted(t - width)
        right = t.searchsorted(t + width, side="right") - 1
        for offset, lo, hi in ((8*i, left, idx), (8*i+4, idx, right)):
            windows[:, offset] = (prefix[hi + 1] - prefix[lo]) / width
            windows[:, offset+1] = max_size(lo, hi)
            windows[:, offset+3] = max_gap(lo + 1, hi) / width
    g = np.array([np.log1p(t[-1]), np.log1p(size.sum()), size.sum() / t[-1],
                  windows[:, 12].max(), bpm.mean(), bpm.max(), np.log1p(n), 0],
                 dtype=np.float32)
    x[:, 106:] = g
    return x, g, gap


def _infer(x, g, gap, w):
    def normalize(v, prefix):
        std = w[prefix + "std"]
        return (v - w[prefix + "mean"]) / np.where(std < 1e-6, 1., std)

    def linear(v, layer):
        return v @ w[layer + "_w"] + w[layer + "_b"][:, None, :]

    def gelu(v):
        return v * ndtr(v)

    z = gelu(linear(normalize(x, "x"), "input"))
    z = gelu(linear(z, "hidden"))
    pulses = np.logaddexp(0., linear(z, "pulse")[:, :, 0])
    tau = np.clip(np.exp(w["log_tau"]).astype(float), 0.5, 60.)
    # Direct recurrence remains stable even on charts with long silent gaps.
    strain = np.empty((len(gap), len(tau)), dtype=float)
    decay = np.exp(-gap[:, None] / tau[None, :])
    strain[0] = pulses[:, 0]
    for i in range(1, len(gap)):
        strain[i] = pulses[:, i] + strain[i-1] * decay[i]
    load = pulses + np.maximum(w["acc"], 0)[:, None] * strain.T
    if load.shape[1] < 6:
        padded = np.pad(load, ((0, 0), (0, 6 - load.shape[1])))
    else:
        padded = load
    peaks = np.sort(padded, axis=1)[:, -6:][:, ::-1]
    h = np.column_stack((
        peaks, load.mean(1), peaks[:, 0], load.std(1).clip(min=1.e-7),
        strain.mean(0), pulses.mean(1), np.broadcast_to(normalize(g, "g"), (len(tau), 8)),
    )).astype(np.float32)
    final = gelu(linear(h[:, None, :], "global"))
    return w["bias"] + linear(final, "readout")[:, 0, 0]


def predict_time(packets, names, fold) -> float:
    """Predict the calibrated time reference from packet_temporal_v1 channels."""
    if not isinstance(fold, (int, np.integer)) or fold not in (0, 1, 2):
        raise ValueError("fold must be 0, 1 or 2")
    state = _weights(int(fold))
    x, g, gap = _features(packets, names, state["names"])
    raw = _infer(x, g, gap, state)
    return float(raw.mean(dtype=float) * state["slope"] + state["intercept"])
