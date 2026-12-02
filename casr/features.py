"""Interpretable late-commitment features from a *64-step* trajectory.

Compact CASR (default): four explicit, interpretable features:
  L: later-weighted remaining uncertainty
  R: later-weighted uncertainty of the revealed tokens
  C: later-weighted entropy reduction / commitment gain
  V: late-weighted EMA second moment of changes in remaining entropy

All features are computed ONLY from the first 64-step trajectory; neither the
128-step candidate nor the gold answer is used at inference; the code exposes only the fixed four-feature representation.
"""
from pathlib import Path
import numpy as np

CHANNELS = (
    'remaining_entropy_after_mean',
    'remaining_entropy_before_mean',
    'entropy_drop_proxy_mean',
    'revealed_token_entropy_mean',
)
FEATURE_NAMES_4D = (
    'late_residual_entropy',
    'late_reveal_uncertainty',
    'late_commitment_gain',
    'late_historical_volatility',
)


def _read_series(path, steps):
    """Strict extraction; interpolation affects only explicitly nonfinite values."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        if 'total_steps' not in z:
            raise KeyError(f'{path}: missing total_steps')
        actual = int(np.asarray(z['total_steps']).ravel()[0])
        if actual != steps:
            raise ValueError(f'{path}: steps {actual} != {steps}')
        result = {}
        for key in CHANNELS:
            if key not in z:
                raise KeyError(f'{path}: {key} missing')
            ar = np.asarray(z[key], dtype=float).reshape(-1).copy()
            if len(ar) != steps:
                raise ValueError(f'{path}: {key} length {len(ar)} != {steps}')
            good = np.isfinite(ar)
            if good.sum() < max(4, int(.5 * steps)):
                raise ValueError(f'{path}: {key} fewer than half finite')
            if not good.all():
                indices = np.arange(steps)
                ar[~good] = np.interp(indices[~good], indices[good], ar[good])
            result[key] = ar
    return result


def temporal_weights(steps, late_gamma=2.0):
    """Monotonically increasing, normalized weights; gamma=0 is a fair ablation."""
    if steps < 2 or not np.isfinite(late_gamma) or not (0 <= late_gamma <= 8):
        raise ValueError('steps must be >=2 and late_gamma must be in [0, 8]')
    progress = np.arange(1, steps + 1, dtype=float) / steps
    weights = progress ** float(late_gamma)
    return weights / weights.sum()


def _compact(series, steps, late_gamma, history_beta):
    if not np.isfinite(history_beta) or not 0 <= history_beta < 1:
        raise ValueError('history_beta must be in [0,1)')
    w = temporal_weights(steps, late_gamma)
    after = series[CHANNELS[0]]
    drop = series[CHANNELS[2]]
    revealed = series[CHANNELS[3]]

    # First difference is zero because there is no prior generation step.
    changes = np.diff(after, prepend=after[0])
    moment = np.empty(steps, dtype=float)
    v = 0.0
    for t in range(steps):
        v = history_beta * v + (1.0 - history_beta) * float(changes[t] ** 2)
        moment[t] = v
    vec = np.array([
        np.dot(w, after),                  # L: late residual entropy
        np.dot(w, revealed),               # R: late uncertainty when revealing
        np.dot(w, drop),                   # C: late commitment gain
        np.sqrt(np.dot(w, moment)),        # V: historical volatility, entropy units
    ], dtype=float)
    assert vec.shape == (4,)
    return vec


def extract(path, steps, mode='compact', late_gamma=2.0, history_beta=0.9):
    """Return exactly four commitment features and a fixed late-entropy baseline.

    Only the 64-step features are used by the regeneration gate.
    """
    if mode != 'compact':
        raise ValueError('The public CASR implementation has one four-feature model')
    series = _read_series(path, steps)
    vec = _compact(series, steps, late_gamma, history_beta)
    if vec.shape != (4,) or not np.isfinite(vec).all():
        raise ValueError(f'{path}: invalid four-dimensional trajectory features')
    after = series[CHANNELS[0]]
    bins = [after[ix].mean() for ix in np.array_split(np.arange(steps), 8)]
    late_entropy = float(np.mean(bins[-2:]))
    return vec, late_entropy
