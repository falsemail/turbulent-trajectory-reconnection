"""Invariant relative-motion sequences and a net-correctness graph head."""

import numpy as np
import torch
from torch import nn

from refinement import flank_state


def interpolate(paths, samples):
    times = np.linspace(0, paths.shape[1] - 1, samples)
    left = times.astype(int)
    right = np.minimum(left + 1, paths.shape[1] - 1)
    fraction = (times - left)[None, :, None]
    return paths[:, left] * (1 - fraction) + paths[:, right] * fraction


def local_context(old, new, anchors, duration, rows, cols, mode):
    """Messages along a candidate path using relative offset and displacement."""
    samples = 9
    if mode == "no_messages":
        return np.zeros((len(rows), samples, 7), dtype=np.float32)
    fraction = np.linspace(0, 1, samples)[None, :, None]
    refs = interpolate(np.asarray(anchors[:, :duration + 1], dtype=np.float64), samples)
    if mode == "linear":
        refs = refs[:, :1] + fraction * (refs[:, -1:] - refs[:, :1])
    a, u, _ = flank_state(old, 5, True, 1)
    b, v, _ = flank_state(new, 5, False, 1)
    a, u, b, v = a[rows, None], u[rows, None], b[cols, None], v[cols, None]
    t = fraction
    chord = (1 - t) * a + t * b
    path = chord + t * (1 - t) * ((1 - t) * (duration * u - (b - a)) - t * (duration * v - (b - a)))
    offsets = refs[None] - path[:, None]
    dist = (offsets**2).sum(axis=-1)
    radius = np.partition(dist, min(5, refs.shape[0] - 1), axis=1)[:, min(5, refs.shape[0] - 1)]
    radius = np.maximum(radius, 0.1)
    weight = np.exp(-2 * (dist - dist.min(axis=1, keepdims=True)) / radius[:, None])
    weight /= weight.sum(axis=1, keepdims=True)
    persistence = (offsets - offsets[:, :, :1])**2
    start_end = (offsets - offsets[:, :, -1:])**2
    relative_motion = np.gradient(offsets, axis=2) * (samples - 1) / duration
    mean = np.einsum("nkt,nktd->ntd", weight, relative_motion)
    dispersion = np.sum(weight * ((relative_motion - mean[:, None])**2).sum(axis=-1), axis=1)
    position = np.einsum("nkt,nktd->ntd", weight, offsets)
    projection = (position * mean).sum(-1) / np.sqrt(radius)
    return np.stack((np.log1p(radius), np.log1p((weight * dist).sum(axis=1)),
                     np.log1p((weight * persistence.sum(-1)).sum(axis=1)),
                     np.log1p((weight * start_end.sum(-1)).sum(axis=1)),
                     np.log1p((mean**2).sum(-1)), np.log1p(dispersion),
                     np.arcsinh(projection)), axis=-1).astype(np.float32)


def temporal_features(cases, i, window, mode):
    if not window["cycles"]:
        return np.empty((0, 9, 21), dtype=np.float32)
    baseline = window["base"]
    edges = sorted({(r, c) for rows, cols in window["cycles"] for r, c in zip(rows, cols)}
                   | {(r, int(baseline[r])) for rows, _ in window["cycles"] for r in rows})
    rows, cols = np.asarray(edges).T
    encoded = local_context(cases.old[i], cases.new[i], cases.anchors[i],
                            int(cases.gap[i])+1, rows, cols, mode)
    lookup = dict(zip(edges, encoded))
    series = []
    for rows, cols in window["cycles"]:
        left = np.stack([lookup[r, baseline[r]] for r in rows])
        right = np.stack([lookup[r, c] for r, c in zip(rows, cols)])
        series.append(np.concatenate((left.mean(0), right.mean(0), (right - left).std(0)), axis=1))
    return np.stack(series)


class CycleNet(nn.Module):
    """One scalar per cycle, trained on its signed change in correct identities."""

    def __init__(self, dim, use_time):
        super().__init__()
        self.temporal = nn.GRU(21, 12, batch_first=True) if use_time else None
        self.score = nn.Sequential(nn.Linear(dim + (12 if use_time else 0), 24), nn.SiLU(),
                                   nn.Dropout(.10), nn.Linear(24, 1))

    def forward(self, features, series):
        if self.temporal is not None:
            _, state = self.temporal(series)
            features = torch.cat((features, state[0]), dim=1)
        return self.score(features).squeeze(1)
