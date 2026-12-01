"""Bidirectional target-reference space-time graph across an observation gap."""

import torch
from torch import nn
from torch.nn import functional as F


def flank(track):
    """Smoothed position and velocity at the end of a chronological tracklet."""
    t = torch.arange(-4, 1, dtype=track.dtype, device=track.device)
    last = track[:, :, -5:]
    slope = (last * (t + 2)[None, None, :, None]).sum(2) / 10
    position = last.mean(2) + 2 * slope
    return position, slope


def reference_views(anchors, gap, steps, mode):
    """Return gap-only paths, including both gap-facing endpoints."""
    rows = torch.arange(len(anchors), device=anchors.device)
    t = torch.arange(steps + 1, device=anchors.device)
    index = torch.minimum(t[None], gap[:, None])
    reverse = (gap[:, None] - t[None]).clamp_min(0)
    paths = anchors.transpose(1, 2)
    left = paths[rows[:, None], index]
    right = paths[rows[:, None], reverse]
    if mode == "linear":
        fraction = index[:, :, None, None] / gap[:, None, None, None]
        begin = paths[:, :1]
        end = paths[rows, gap][:, None]
        left = begin + fraction * (end - begin)
        right = end + fraction * (begin - end)
    return left, right


class AnchorBridge(nn.Module):
    """Visible reference nodes send motion messages to each latent target."""

    def __init__(self):
        super().__init__()
        self.flank_encoder = nn.GRU(7, 20, batch_first=True)
        self.edge_encoder = nn.Sequential(nn.Linear(15, 24), nn.SiLU(), nn.Linear(24, 19))
        self.temporal = nn.GRU(41, 24, batch_first=True)
        self.motion = nn.Sequential(nn.Linear(47, 32), nn.SiLU(), nn.Linear(32, 3))
        self.embedding = nn.Sequential(nn.Linear(44, 24), nn.SiLU(), nn.Linear(24, 12))

    def _messages(self, p, v, references, t, gap, scale):
        # Query points are propagated without seeing any hidden target position.
        q = p[:, None] + (t[None, :, None, None] + 0.5) * v[:, None]
        mid = (references[:, :-1] + references[:, 1:]) * 0.5
        displacement = references[:, 1:] - references[:, :-1]
        initial = displacement[:, :1]
        offsets = mid[:, :, None] - q[:, :, :, None]
        distance = offsets.square().sum(-1)
        nearest, indices = distance.topk(min(6, references.shape[2]), dim=-1, largest=False)
        edge_index = indices[..., None].expand(-1, -1, -1, -1, 3)
        offsets = offsets.gather(3, edge_index)
        advance = displacement[:, :, None].expand(-1, -1, p.shape[1], -1, -1).gather(3, edge_index)
        base = initial[:, :, None].expand(-1, len(t), p.shape[1], -1, -1).gather(3, edge_index)
        geo = (nearest[..., -1:] + 0.025).sqrt()[..., None]
        motion_unit = scale[:, None, None, None, None]
        frac = (t[None] + 0.5) / gap[:, None]
        time = frac[:, :, None, None, None].expand(*advance.shape[:-1], 1)
        relative_v = advance - v[:, None, :, None]
        edge = torch.cat((
            offsets / geo,
            advance / motion_unit,
            relative_v / motion_unit,
            (advance - base) / motion_unit,
            nearest.sqrt()[..., None].clamp_max(5),
            geo.clamp_max(5).expand(*advance.shape[:-1], 1),
            time,
        ), dim=-1).clamp(-8, 8)
        states = self.edge_encoder(edge)
        attention = torch.softmax(states[..., 0] - 2 * nearest / geo.squeeze(-1).square(), dim=3)
        mean_velocity = (relative_v * attention[..., None]).sum(3) / scale[:, None, None, None]
        embedding = (states[..., 1:] * attention[..., None]).sum(3)
        return torch.cat((embedding, mean_velocity), dim=-1)

    def _direction(self, tracks, refs, gap, steps, scale, messages):
        batch, n, frames, _ = tracks.shape
        p, v = flank(tracks)
        t = torch.arange(steps, dtype=tracks.dtype, device=tracks.device)
        history_time = torch.linspace(-1, 0, frames, dtype=tracks.dtype, device=tracks.device)
        track_history = torch.cat((
            (tracks - p[:, :, None]).clamp(-5, 5),
            (v / scale[:, None, None])[:, :, None].expand(-1, -1, frames, -1).clamp(-6, 6),
            history_time[None, None, :, None].expand(batch, n, -1, -1),
        ), dim=-1)
        _, history = self.flank_encoder(track_history.reshape(batch * n, frames, 7))
        history = history[0].view(batch, n, -1)
        if messages:
            signal = self._messages(p, v, refs, t, gap, scale)
        else:
            signal = torch.zeros((batch, steps, n, 21), dtype=tracks.dtype, device=tracks.device)
        # History enters each time step, while only the first gap steps are queried.
        sequence = torch.cat((signal, history[:, None].expand(-1, steps, -1, -1)), dim=-1)
        states, _ = self.temporal(sequence.transpose(1, 2).reshape(batch * n, steps, 41))
        last = states.view(batch, n, steps, 24)[torch.arange(batch, device=gap.device)[:, None],
                                                  torch.arange(n, device=gap.device)[None], gap[:, None] - 1]
        context = torch.cat((history, last), dim=-1)
        velocity = v / scale[:, None, None]
        correction = 1.75 * self.motion(torch.cat((context, velocity.clamp(-6, 6)), dim=-1)).tanh()
        drift = v * gap[:, None, None] + correction * (scale * gap)[:, None, None]
        return p, v, drift, F.normalize(self.embedding(context), dim=-1)

    def forward(self, old, new, anchors, horizon, mode):
        if mode not in {"recorded", "linear", "no_messages"}:
            raise ValueError("unknown reference view")
        # 10 corresponds to the initial median neighbor spacing in windows.py.
        old, new, anchors = old / 10, new / 10, anchors / 10
        gap = horizon - (new.shape[2] - 1)
        steps = int(gap.max())
        left = right = None
        if mode != "no_messages":
            left, right = reference_views(anchors, gap, steps, mode)
        _, velocity = flank(old)
        _, reverse_velocity = flank(new.flip(2))
        scale = torch.cat((velocity, reverse_velocity), dim=1).norm(dim=-1).median(dim=1).values.clamp_min(0.02)
        p, u, d, a = self._direction(old, left, gap, steps, scale, mode != "no_messages")
        q, v, e, z = self._direction(new.flip(2), right, gap, steps, scale, mode != "no_messages")
        forward, backward = p + d, q + e
        pair = 0.5 * (torch.cdist(forward, q).square() + torch.cdist(p, backward).square())
        # Retain a shared, physically interpretable velocity-continuity term.
        velocity_difference = torch.cdist(u, -v).square() * (gap[:, None, None].square() / 12)
        affinity = a @ z.transpose(1, 2)
        cost = (pair + velocity_difference).log1p() - 0.03 * affinity
        return cost, forward, backward, p, q


def loss(output, target):
    cost, forward, backward, p, q = output
    rows = torch.arange(len(target), device=target.device)[:, None]
    reverse = target.argsort(dim=1)
    motion = F.smooth_l1_loss(forward, q[rows, target]) + F.smooth_l1_loss(backward, p[rows, reverse])
    row = F.cross_entropy((-cost / 0.10).transpose(1, 2), target)
    column = F.cross_entropy(-cost / 0.10, reverse)
    return 0.30 * motion + (row + column) / 2
