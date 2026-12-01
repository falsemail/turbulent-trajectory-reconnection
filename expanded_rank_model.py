"""Learn whole-ring risk with competing assignments and the option to keep."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cycle_risk_model import Features
from joint_cycle_model import CAPACITY, Forecast, JointRingNet, weighted_mean

BATCH_RINGS = 640


class CompetingRingNet(JointRingNet):
    """Exchange messages between candidate rings that occupy the same row."""

    def __init__(self, context_size, edge_size, competition):
        super().__init__(context_size, edge_size)
        self.competition = competition
        self.offer = nn.Sequential(nn.Linear(60, 16), nn.SiLU())
        self.conflict = nn.Sequential(nn.Linear(33, 24), nn.SiLU(), nn.Linear(24, 36))

    def forward(self, context, sequence, edge, owners, sizes, points, point_count):
        _, hidden = self.sequence(sequence)
        ring_state = torch.cat((self.ring(context), hidden[0]), dim=1)
        edge_state = self.edge(edge)
        edge_owner = owners[:, None].expand_as(edge_state)
        zero = edge_state.new_zeros((len(context), edge_state.shape[1]))
        mean = zero.index_add(0, owners, edge_state) / sizes[:, None]
        maximum = zero.new_full(zero.shape, -torch.inf).scatter_reduce(
            0, edge_owner, edge_state, reduce="amax", include_self=True
        )
        if self.competition:
            # An alternative that overlaps any row also overlaps the corresponding
            # column in the original permutation. Keep is represented by zero
            # exchanges, and self messages are excluded from the alternative mean.
            offer = self.offer(torch.cat((ring_state[owners], edge_state), dim=1))
            totals = offer.new_zeros((point_count, offer.shape[1])).index_add(0, points, offer)
            occurrences = offer.new_zeros(point_count).index_add(0, points, torch.ones_like(points, dtype=offer.dtype))
            other_count = occurrences[points] - 1
            alternative = (totals[points] - offer) / other_count.clamp_min(1)[:, None]
            edge_message = self.conflict(torch.cat(
                (offer, alternative - offer, other_count.log1p()[:, None]), dim=1
            ))
            ring_message = edge_message.new_zeros(ring_state.shape).index_add(0, owners, edge_message)
            ring_state = ring_state + ring_message / sizes[:, None]

        logits, repair_logits = self.distribution(torch.cat((ring_state, mean, maximum), dim=1)).chunk(2, dim=1)
        counts = torch.arange(CAPACITY + 1, device=sizes.device)
        remaining = sizes[:, None] - counts
        harm = torch.softmax(logits.masked_fill(remaining < 0, -1e9), dim=1)
        mixed = (counts > 0) & (remaining > 0)
        repair_cap = (remaining - mixed.to(remaining.dtype)).clamp_min(0)
        repairs = repair_cap * torch.sigmoid(repair_logits)
        atomic = self.atomic(torch.cat((ring_state[owners], edge_state), dim=1))
        return harm, repairs, atomic


def window_batches(offsets, rng=None):
    lengths = np.diff(offsets)
    windows = np.flatnonzero(lengths)
    if not len(windows):
        return
    if rng is not None:
        windows = rng.permutation(windows)
    ends = lengths[windows].cumsum()
    cuts = np.unique(np.searchsorted(ends, np.arange(BATCH_RINGS, ends[-1], BATCH_RINGS)) + 1)
    for chunk in np.split(windows, cuts):
        if not len(chunk):
            continue
        sizes = lengths[chunk]
        ids = np.repeat(offsets[chunk] - np.r_[0, sizes.cumsum()][:-1], sizes)
        ids += np.arange(len(ids))
        yield ids, np.repeat(np.arange(len(chunk)), sizes), len(chunk)


def alternatives(points, rng):
    """Sample a distinct competing ring for each edge with at least one rival."""
    order = np.argsort(points, kind="stable")
    sorted_points = points[order]
    _, starts, lengths = np.unique(sorted_points, return_index=True, return_counts=True)
    group_start = np.repeat(starts, lengths)
    group_size = np.repeat(lengths, lengths)
    have_other = group_size > 1
    self_position = np.flatnonzero(have_other)
    other = group_start[have_other] + rng.integers(group_size[have_other] - 1)
    other += other >= self_position
    return order[self_position], order[other]


def ranking_loss(harm, repairs, observed_harm, observed_repairs, counts, weights,
                 sizes, owners, points, rng):
    # A single observed ring utility decides the ordering. A second loss against
    # keep compares each exchange to a fixed zero. The ordinal and likelihood
    # losses still determine the absolute count predictions.
    harm_loss = counts + (counts - 1).clamp_min(0)
    predicted = (harm * (repairs - harm_loss)).sum(1)
    observed = observed_repairs - harm_loss[observed_harm]
    keep_loss = F.binary_cross_entropy_with_logits(
        predicted * .5, .5 + .5 * observed.sign(), reduction="none"
    )
    left, right = alternatives(points, rng)
    a, b = owners[left], owners[right]
    preference = .5 + .5 * (observed[a] - observed[b]).sign()
    pair_loss = F.binary_cross_entropy_with_logits(
        (predicted[a] - predicted[b]) * .5, preference, reduction="none"
    )
    pair_weight = (weights / sizes)[a]
    return weighted_mean(keep_loss, weights) + (
        (pair_loss * pair_weight).sum() / pair_weight.sum().clamp_min(1.)
    )


def fit(packets, epochs, seed, *, competition=True):
    """Return checkpoints using complete, shuffled windows for both variants."""
    packets = [p for p in packets if len(p["edge"])]
    if not packets:
        raise ValueError("Training needs at least one candidate ring")
    obs = Features.from_training(packets)
    ring_counts = np.concatenate([np.diff(p["window_offset"]) for p in packets])
    # Equalize the mass over windows within a source so large ambiguity
    # components do not dominate training merely by producing more rings.
    obs.weights /= np.repeat(ring_counts, ring_counts).astype(np.float32)
    obs.weights /= obs.weights.mean()
    scale = obs.scale()
    norm = obs.normalized(scale)
    rows = np.concatenate([p["cycle_rows"] for p in packets]).astype(np.int64)
    offsets = np.r_[0, ring_counts.cumsum()]
    torch.manual_seed(seed)
    net = CompetingRingNet(obs.context.shape[1], obs.edge.shape[1], competition)
    rng = np.random.default_rng(seed)
    pair_rng = np.random.default_rng(seed + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=.0018, weight_decay=.04)
    checkpoints = {}
    counts = torch.arange(CAPACITY + 1)
    for epoch in range(1, max(epochs) + 1):
        net.train()
        for batch, ring_windows, window_count in window_batches(offsets, rng):
            args, edge_ids, lengths = norm.batch(batch)
            sizes = torch.from_numpy(lengths.astype(np.float32))
            label = torch.from_numpy(obs.labels[edge_ids].astype(np.int64))
            owner = args[-1]
            points = ring_windows[owner.numpy()] * CAPACITY + rows[edge_ids]
            weights = torch.from_numpy(obs.weights[batch])
            harm, repairs, atomic = net(*args, sizes, torch.from_numpy(points), window_count * CAPACITY)
            true_damage = torch.zeros(len(batch), dtype=torch.int64).index_add(0, owner, (label == 2).long())
            true_repair = torch.zeros(len(batch), dtype=torch.float32).index_add(0, owner, (label == 1).float())
            ix = torch.arange(len(batch))
            likelihood = -torch.log(harm[ix, true_damage].clamp_min(1e-9))
            survival = 1 - harm.cumsum(dim=1)
            survival_true = (true_damage[:, None] > counts).float()
            ordinal = (survival - survival_true).square().sum(1) / sizes
            repair_error = (repairs[ix, true_damage] - true_repair).square() / sizes
            edge_error = F.cross_entropy(atomic, label, reduction="none")
            marginal = (edge_error * (weights / sizes)[owner]).sum() / weights.sum()
            loss = weighted_mean(likelihood + .6 * ordinal + .65 * repair_error, weights) + .7 * marginal
            if competition:
                loss += .22 * ranking_loss(
                    harm, repairs, true_damage, true_repair, counts, weights, sizes, owner, points, pair_rng
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
            opt.step()
        if epoch in epochs:
            checkpoints[epoch] = {
                "scale": scale,
                "state": {k: v.detach().clone() for k, v in net.state_dict().items()},
                "competition": competition,
            }
    return checkpoints


@torch.no_grad()
def predict(state, packet):
    obs = Features.from_packet(packet).normalized(state["scale"])
    if not len(obs.context):
        return Forecast(np.empty((0, CAPACITY + 1)), np.empty(0), np.empty((0, 2)))
    net = CompetingRingNet(obs.context.shape[1], obs.edge.shape[1], state["competition"])
    net.load_state_dict(state["state"])
    net.eval()
    batches = []
    for batch, ring_windows, window_count in window_batches(packet["window_offset"]):
        args, edge_ids, lengths = obs.batch(batch)
        points = ring_windows[args[-1].numpy()] * CAPACITY + packet["cycle_rows"][edge_ids]
        sizes = torch.from_numpy(lengths.astype(np.float32))
        harm, repairs, atomic = net(*args, sizes, torch.from_numpy(points), window_count * CAPACITY)
        batches.append((harm.numpy(), (harm * repairs).sum(1).numpy(), torch.softmax(atomic, 1)[:, 1:].numpy()))
    return Forecast(*(np.concatenate([b[i] for b in batches]) for i in range(3)))


def ensemble(states, packet):
    forecasts = [predict(s, packet) for s in states]
    return Forecast(*(np.mean([getattr(f, k) for f in forecasts], axis=0) for k in ("harm", "repairs", "edge")))
