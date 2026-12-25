"""The additive CLD model fitted on three song-family partitions."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

GROUPS = ("trill", "staircase", "jack", "slide_tap", "double_slide", "loop_slide", "far_jump")
WEIGHTS = Path(__file__).resolve().parent / "weights"


@lru_cache(maxsize=3)
def _load(fold):
    if fold not in (0, 1, 2):
        raise ValueError("fold must be 0, 1 or 2")
    with np.load(WEIGHTS / f"readout{fold}.npz", allow_pickle=False) as fp:
        return {key: fp[key] for key in fp.files}


def readout(time_prediction, features, fold):
    """Return the rating and its additive terms for one outer fold."""
    params = _load(fold)
    time, notes, space, config = (np.asarray(a, dtype=np.float64) for a in features)
    if (time.shape, notes.shape, space.shape, config.shape) != ((167,), (110,), (80,), (7, 15)):
        raise ValueError("Expected time[167], notes[110], space[80], config[7,15]")
    if not all(np.isfinite(a).all() for a in (time_prediction, time, notes, space, config)):
        raise ValueError("Non-finite model input")

    # Knot order and the flattening order must agree with the original fit.
    q50, q75, cap = params["knots"]
    x = np.clip(config, 0, cap)
    h = np.concatenate((x, np.maximum(0, x - q50), np.maximum(0, x - q75)), axis=1)
    u = np.r_[1.0, (time[:17] - params["tm"]) / params["ts"]]
    c = (h.ravel() - np.einsum("i,ij->j", u, params["projection"])) * params["factor"]
    w = params["coef"]
    contributions = (c * w[:315]).reshape(7, 45).sum(axis=1)

    terms = {"time": float(params["offset"] + params["slope"] * time_prediction)}
    start = 315
    for field, output, raw in (("clock", "time", time), ("notes", "notes", notes),
                               ("space", "space", space)):
        v = ((raw - params[field + "_mu"]) * params[field + "_scale"]).clip(-5, 5)
        end = start + raw.size
        terms[output] = terms.get(output, 0.0) + float(v @ w[start:end])
        start = end
    terms.update(zip(GROUPS, map(float, contributions)))
    return {"rating": sum(terms.values()), "terms": terms,
            "time_prediction": float(time_prediction), "fold": int(fold)}


def predict(packets, names, fold=None):
    """Predict a chart. By default average the three outer models for new inputs."""
    from .features import extract
    from .temporal import predict_time

    if fold is not None and fold not in (0, 1, 2):
        raise ValueError("fold must be 0, 1 or 2")
    packets = np.asarray(packets, dtype=np.float32)
    names = list(names)
    if packets.ndim != 2 or packets.shape[1] != 45 or len(names) != 45 or len(set(names)) != 45:
        raise ValueError("Expected 45 distinct named packet channels")
    if len(packets) < 6 or not np.isfinite(packets).all():
        raise ValueError("At least six finite time steps are required")
    features = extract(packets, names)
    folds = range(3) if fold is None else [fold]
    # Many small matrix products run faster on one BLAS worker.
    with threadpool_limits(limits=1, user_api="blas"):
        rows = [readout(predict_time(packets, names, j), features, j) for j in folds]
    terms = {k: float(np.mean([r["terms"][k] for r in rows])) for k in rows[0]["terms"]}
    return {"rating": sum(terms.values()), "terms": terms, "folds": rows}


def predict_file(path, slot, parser_path, *, bpm=None, fold=None):
    """Score one simai difficulty slot from a local maidata.txt file."""
    from .parse import parse_file

    packets, names = parse_file(path, slot, parser_path, bpm=bpm)
    return predict(packets, names, fold=fold)
