"""Token scores, kept-set selection and the CF-Prune phase gate.

All functions work on attention probabilities averaged over heads, for batch 1:

``p_act``  [A, Kv0 + Kf + A] action-query probabilities over the joint key axis
           ``[frame-0 video | future video | action]`` (one fused softmax, as in the
           model, so the video mass is measured with the action keys in the denominator).
``p_inst`` [Kv0] cross-attention mass each frame-0 (observation) token places on the
           instruction's real (non-padding) text tokens.

Token layout follows ``rearrange("b c f h w -> b (f h w) c")``: index = f*h*w + y*w + x.
The two cameras are concatenated horizontally (agentview | wrist), so ``x < w // 2`` is
the third-person view and ``x >= w // 2`` the wrist view.

CF-Prune reference: Complementary Future Token Pruning for World Action Models,
arXiv 2610.19957. Adaptations to a joint video/action DiT with text cross-attention are
marked ADAPTATION.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Grid:
    frames: int  # latent frames including frame 0
    height: int  # tokens per column
    width: int  # tokens per row (both cameras)

    @property
    def per_frame(self) -> int:
        return self.height * self.width

    @property
    def num_future(self) -> int:
        return (self.frames - 1) * self.per_frame

    def future_view_masks(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Boolean masks over the future-token axis: (third_person, wrist)."""
        x = torch.arange(self.width, device=device).repeat(self.height)  # [per_frame]
        third = (x < self.width // 2).repeat(self.frames - 1)
        return third, ~third

    def future_frame_index(self, device) -> torch.Tensor:
        """Latent frame (1..F-1) of each future token."""
        return torch.arange(1, self.frames, device=device).repeat_interleave(self.per_frame)

    def future_obs_index(self, device) -> torch.Tensor:
        """Frame-0 token at the same spatial position as each future token."""
        return torch.arange(self.per_frame, device=device).repeat(self.frames - 1)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    x = x.float().clamp_min(0)
    total = x.sum()
    return x / total if total > 0 else torch.full_like(x, 1.0 / x.numel())


def entropy(dist: torch.Tensor) -> float:
    p = _normalize(dist)
    return float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())


def future_mass(p_act: torch.Tensor, grid: Grid) -> torch.Tensor:
    """[Kf] total action-query mass on each future token."""
    start = grid.per_frame
    return p_act[:, start : start + grid.num_future].float().sum(dim=0)


def av_scores(p_act: torch.Tensor, grid: Grid) -> torch.Tensor:
    return future_mass(p_act, grid)


def vv_scores(p_vid: torch.Tensor, grid: Grid) -> torch.Tensor:
    """[Kf] video->video mass received by each future video token.

    ``p_vid`` is [Sq, Kv0 + Kf]: the video queries' probabilities over the *video* keys
    only (the video branch attends with ``k = [frame-0 | future]``, no action keys).
    The score is the column sum over all queries, divided by the number of queries so it
    does not depend on how many future tokens were kept on this step. Frame-0 tokens are
    never pruned, so only the future block is scored.
    """
    start = grid.per_frame
    fut = p_vid[:, start : start + grid.num_future].float()
    return fut.sum(dim=0) / max(1, p_vid.shape[0])


def cf_action_scores(p_act: torch.Tensor, grid: Grid) -> torch.Tensor:
    """CF-Prune action relevance over future tokens.

    Wrist view: action->future-frame attention, using the action queries that belong to
    that future frame's time window (actions split evenly over future latent frames).
    Third-person view: action->observation attention at the same spatial position,
    broadcast over future frames.
    ADAPTATION: the two definitions live on different scales, so each view is normalized
    to unit mass before the joint ranking.
    """
    device = p_act.device
    num_actions = p_act.shape[0]
    third, wrist = grid.future_view_masks(device)
    frame_of = grid.future_frame_index(device)
    obs_of = grid.future_obs_index(device)
    start = grid.per_frame
    fut = p_act[:, start : start + grid.num_future].float()  # [A, Kf]

    groups = torch.arange(num_actions, device=device) * (grid.frames - 1) // num_actions + 1  # [A] in 1..F-1
    in_window = groups.view(-1, 1) == frame_of.view(1, -1)  # [A, Kf]
    wrist_score = (fut * in_window).sum(dim=0)
    obs_mass = p_act[:, : grid.per_frame].float().sum(dim=0)  # [Kv0]
    third_score = obs_mass[obs_of]

    score = torch.zeros(grid.num_future, device=device)
    score[third] = _normalize(third_score[third])
    score[wrist] = _normalize(wrist_score[wrist])
    return score


def cf_instruction_scores(p_inst: torch.Tensor, grid: Grid) -> torch.Tensor:
    """Observation->instruction relevance broadcast over future frames.

    ADAPTATION: FastWAM reads text through cross-attention, whose row always sums to 1
    over the context. The informative quantity is the share of that mass on the real
    instruction tokens (vs. zero-padding slots and the proprio token).
    """
    return p_inst.float()[grid.future_obs_index(p_inst.device)]


def topk_indices(score: torch.Tensor, k: int, exclude: torch.Tensor | None = None) -> torch.Tensor:
    s = score.float().clone()
    if exclude is not None and exclude.numel():
        s[exclude] = float("-inf")
    k = max(0, min(int(k), int(torch.isfinite(s).sum().item())))
    return torch.topk(s, k).indices


def diff_scores(x0_future: torch.Tensor, z0: torch.Tensor, grid: Grid) -> torch.Tensor:
    """[Kf] Diff score: L2 distance of each future token's clean estimate (x - sigma v at the warm-up step) to the
    current-frame latent at the same (h, w), over the token's full latent patch. ``x0_future`` [Kf, D], ``z0`` [per_frame, D]."""
    return (x0_future.float() - z0.float()[grid.future_obs_index(z0.device)]).norm(dim=-1)


def fps_grid(h: int, w: int, k: int, anchors: tuple[tuple[int, int], ...] = ()) -> list[tuple[int, int]]:
    """Deterministic max-min spatial coverage (Farthest Point Sampling) on an h x w grid.
    Seeds with fixed anchors (e.g. wrist fingertips) or the grid center, then greedily adds
    the point maximizing squared Euclidean distance to the already-selected set."""
    if k <= 0:
        return []
    pts = [(r, c) for r in range(h) for c in range(w)]
    if k >= len(pts):
        return pts
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    chosen: list[tuple[int, int]] = []
    for a in anchors:
        if 0 <= a[0] < h and 0 <= a[1] < w and a not in chosen:
            chosen.append(a)
            if len(chosen) == k:
                return chosen
    if not chosen:
        chosen.append(min(pts, key=lambda p: ((p[0] - cy) ** 2 + (p[1] - cx) ** 2, p[0], p[1])))
    chosen_set = set(chosen)
    while len(chosen) < k:
        best = max(
            (p for p in pts if p not in chosen_set),
            key=lambda p: (
                min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in chosen),
                -((p[0] - cy) ** 2 + (p[1] - cx) ** 2),
                -p[0], -p[1],
            ),
        )
        chosen.append(best)
        chosen_set.add(best)
    return chosen


def min_dcov_grid(
    h: int,
    w: int,
    k: int,
    anchors: tuple[tuple[int, int], ...] = (),
    exclude: tuple[tuple[int, int], ...] | list[tuple[int, int]] | set[tuple[int, int]] = (),
) -> list[tuple[int, int]]:
    """Deterministic greedy minimization of average 2D coverage radius d_cov(S) on an h x w grid.
    Minimizes (1/HW) sum_u min_{q in S} ||x_u - x_q||_2 with interior-first, center-first tie-breaking.
    Strictly nested across budgets k and guarantees zero corner waste prior to interior saturation."""
    if k <= 0:
        return []
    pts = [(r, c) for r in range(h) for c in range(w)]
    excl = set(exclude)
    avail_count = sum(1 for p in pts if p not in excl)
    k = min(int(k), avail_count)
    if k <= 0:
        return []
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dist = {p: {q: math.hypot(p[0] - q[0], p[1] - q[1]) for q in pts} for p in pts}
    is_border = {p: int(p[0] == 0 or p[0] == h - 1 or p[1] == 0 or p[1] == w - 1) for p in pts}
    c_dist = {p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2 for p in pts}

    chosen: list[tuple[int, int]] = []
    chosen_set: set[tuple[int, int]] = set()
    for a in anchors:
        if 0 <= a[0] < h and 0 <= a[1] < w and a not in excl and a not in chosen_set:
            chosen.append(a)
            chosen_set.add(a)
            if len(chosen) == k:
                return chosen

    if chosen:
        min_d = {u: min(dist[u][q] for q in chosen) for u in pts}
    else:
        min_d = {u: float("inf") for u in pts}

    while len(chosen) < k:
        pool = [p for p in pts if p not in chosen_set and p not in excl]
        if not pool:
            break
        if not chosen:
            best = min(
                pool,
                key=lambda p: (round(sum(dist[u][p] for u in pts), 10), is_border[p], c_dist[p], p[0], p[1]),
            )
        else:
            best = min(
                pool,
                key=lambda p: (
                    round(sum(min(min_d[u], dist[u][p]) for u in pts), 10),
                    is_border[p],
                    c_dist[p],
                    p[0],
                    p[1],
                ),
            )
        chosen.append(best)
        chosen_set.add(best)
        for u in pts:
            d_ub = dist[u][best]
            if d_ub < min_d[u]:
                min_d[u] = d_ub
    return chosen


def min_dcov_1sat(h: int, w: int, anchors: tuple[tuple[int, int], ...] = ()) -> int:
    """Smallest prefix length of min_dcov_grid(h, w, anchors) achieving max_u d(u, S) <= 1.0."""
    pts = [(r, c) for r in range(h) for c in range(w)]
    order = min_dcov_grid(h, w, len(pts), anchors=anchors)
    min_d = {u: float("inf") for u in pts}
    for idx, q in enumerate(order, 1):
        for u in pts:
            d = math.hypot(u[0] - q[0], u[1] - q[1])
            if d < min_d[u]:
                min_d[u] = d
        if max(min_d.values()) <= 1.0 + 1e-9:
            return idx
    return len(pts)


def role_split_indices(
    score: torch.Tensor,
    k: int,
    grid: Grid,
    tips: tuple[tuple[int, int], ...] = ((5, 1), (5, 5)),
    far_gamma: float = 0.25,
    wr_far_ratio: float = 0.2,
    wr_far_min: int = 2,
) -> tuple[torch.Tensor, dict]:
    """GeoMass v2 Camera-Role Split selection (50/50 balanced across cameras):
      - 3rd-person (static): execution-horizon discounted foreground change (f=0: 1.0, f>=1: far_gamma^f)
      - Wrist (ego-motion): deterministic min_dcov_grid coverage anchored at fingertips with
        coverage-guarded execution-horizon far spill (disjoint min_dcov_grid on f=1 once near 1-saturated).
    Returns (sorted kept indices [k], metadata dict for GeoMass Empirical-Bayes HT bias)."""
    device = score.device
    pf = grid.per_frame
    h, w, vw = grid.height, grid.width, grid.width // 2
    n_fut_frames = grid.frames - 1
    k = max(1, min(int(k), grid.num_future))
    k_3rd = (k + 1) // 2
    k_wr = k - k_3rd

    # 3rd-person: temporal-discounted foreground change
    s3 = score.float().clone()
    third, _ = grid.future_view_masks(device)
    s3[~third] = float("-inf")
    if far_gamma < 1.0:
        for f in range(1, n_fut_frames):
            sl = slice(f * pf, (f + 1) * pf)
            if far_gamma <= 0.0:
                s3[sl] = float("-inf")
            else:
                s3[sl] = s3[sl] * (far_gamma ** f)
    idx_3rd = topk_indices(s3, k_3rd).cpu().tolist()
    n_3rd_near = sum(1 for j in idx_3rd if j < pf)
    n_3rd_far = len(idx_3rd) - n_3rd_near

    # Wrist: min_dcov_grid on near frame + coverage-guarded execution-horizon disjoint spill to far frame
    wr_per = h * vw
    n_wr_far_overflow = max(0, k_wr - wr_per)
    spill = 0
    if n_fut_frames > 1 and wr_far_ratio > 0.0:
        k_1sat = min_dcov_1sat(h, vw, anchors=tips)
        spill = min(max(0, k_wr - k_1sat), int(round(wr_far_ratio * k_wr)))
        if spill < wr_far_min:
            spill = 0
    n_wr_far = min(wr_per, max(n_wr_far_overflow, spill)) if n_fut_frames > 1 else 0
    n_wr_near = k_wr - n_wr_far

    pts_near = min_dcov_grid(h, vw, n_wr_near, anchors=tips)
    idx_wr_near = [r * w + (vw + c) for (r, c) in pts_near]
    tip_indices = {r * w + (vw + c) for (r, c) in tips[:n_wr_near] if 0 <= r < h and 0 <= c < vw}
    sampled_wrist = {j for j in idx_wr_near if j not in tip_indices}
    idx_wr_far = []
    if n_wr_far > 0 and n_fut_frames > 1:
        n_disjoint = min(n_wr_far, wr_per - len(pts_near))
        pts_far = min_dcov_grid(h, vw, n_disjoint, anchors=(), exclude=pts_near)
        if n_wr_far > len(pts_far):
            pts_far = min_dcov_grid(h, vw, n_wr_far, anchors=tuple(pts_far))
        idx_wr_far = [pf + r * w + (vw + c) for (r, c) in pts_far]
        sampled_wrist.update(idx_wr_far)
    all_wrist = set(idx_wr_near) | set(idx_wr_far)

    kept = torch.tensor(sorted(set(idx_3rd + idx_wr_near + idx_wr_far)), dtype=torch.long, device=device)
    meta = {
        "n_fut_frames": n_fut_frames,
        "wr_per": wr_per,
        "n_tips": len(tip_indices),
        "n_wr_near": n_wr_near,
        "n_wr_far": n_wr_far,
        "n_3rd_near": n_3rd_near,
        "n_3rd_far": n_3rd_far,
        "sampled_wrist": sampled_wrist,
        "all_wrist": all_wrist,
    }
    return kept, meta


def uniform_all_indices(
    k: int,
    grid: Grid,
    device: torch.device,
    tips: tuple[tuple[int, int], ...] = ((5, 1), (5, 5)),
) -> tuple[torch.Tensor, dict]:
    """GeoScaffold-style symmetric uniform spatial coverage (min_dcov_grid) on BOTH cameras (near frame first)."""
    pf = grid.per_frame
    h, w, vw = grid.height, grid.width, grid.width // 2
    n_fut_frames = grid.frames - 1
    k = max(1, min(int(k), grid.num_future))
    k_3rd = (k + 1) // 2
    k_wr = k - k_3rd
    cam_per = h * vw

    pts_3rd = min_dcov_grid(h, vw, min(k_3rd, cam_per), anchors=())
    idx_3rd = [r * w + c for (r, c) in pts_3rd]
    if k_3rd > cam_per and n_fut_frames > 1:
        idx_3rd += [pf + r * w + c for (r, c) in min_dcov_grid(h, vw, min(k_3rd - cam_per, cam_per), anchors=())]

    n_wr_near = min(k_wr, cam_per)
    pts_wr = min_dcov_grid(h, vw, n_wr_near, anchors=tips)
    idx_wr = [r * w + (vw + c) for (r, c) in pts_wr]
    tip_indices = {r * w + (vw + c) for (r, c) in tips[:n_wr_near] if 0 <= r < h and 0 <= c < vw}
    n_wr_far = 0
    if k_wr > cam_per and n_fut_frames > 1:
        n_wr_far = min(k_wr - cam_per, cam_per)
        idx_wr += [pf + r * w + (vw + c) for (r, c) in min_dcov_grid(h, vw, n_wr_far, anchors=tips)]

    kept = torch.tensor(sorted(set(idx_3rd + idx_wr)), dtype=torch.long, device=device)
    meta = {
        "n_fut_frames": n_fut_frames,
        "wr_per": cam_per,
        "n_tips": len(tip_indices),
        "n_wr_near": n_wr_near,
        "n_wr_far": n_wr_far,
        "n_3rd_near": min(k_3rd, cam_per),
        "n_3rd_far": max(0, k_3rd - cam_per),
        "sampled_wrist": {j for j in idx_wr if j not in tip_indices},
        "all_wrist": set(idx_wr),
    }
    return kept, meta


def per_view_topk(score: torch.Tensor, k: int, grid: Grid) -> torch.Tensor:
    """Top ceil(k/2) of the third-person camera's future tokens and top floor(k/2) of the wrist camera's."""
    third, wrist = grid.future_view_masks(score.device)
    k_third = (int(k) + 1) // 2
    return torch.cat([topk_indices(score, k_third, exclude=torch.nonzero(~third).flatten()),
                      topk_indices(score, int(k) - k_third, exclude=torch.nonzero(~wrist).flatten())])


def complementary_topk(s_act: torch.Tensor, s_inst: torch.Tensor, k: int) -> torch.Tensor:
    """CF-Prune's disjoint union: half the budget by action relevance, the rest by
    instruction relevance among the tokens not already kept."""
    k_act = (int(k) + 1) // 2
    keep_act = topk_indices(s_act, k_act)
    keep_inst = topk_indices(s_inst, int(k) - keep_act.numel(), exclude=keep_act)
    return torch.cat([keep_act, keep_inst])


def random_indices(num: int, k: int, generator: torch.Generator, device) -> torch.Tensor:
    return torch.randperm(num, generator=generator)[: int(k)].to(device)


def gate_score(p_act: torch.Tensor, grid: Grid) -> dict[str, float]:
    """CF-Prune entropy contrast C = (H_third - H_wrist) + (H_early - H_late).

    High C means action attention concentrates on the wrist view and on later actions:
    a precision phase, where CF-Prune disables pruning.
    """
    device = p_act.device
    third, wrist = grid.future_view_masks(device)
    start = grid.per_frame
    fut = p_act[:, start : start + grid.num_future].float()
    mass = fut.sum(dim=0)
    half = p_act.shape[0] // 2
    h_third = entropy(mass[third])
    h_wrist = entropy(mass[wrist])
    h_early = entropy(fut[:half].sum(dim=0))
    h_late = entropy(fut[half:].sum(dim=0))
    return {
        "h_third": h_third,
        "h_wrist": h_wrist,
        "h_early": h_early,
        "h_late": h_late,
        "c_view": h_third - h_wrist,
        "c_temp": h_early - h_late,
        "c": (h_third - h_wrist) + (h_early - h_late),
    }


__all__ = [
    "Grid",
    "av_scores",
    "vv_scores",
    "cf_action_scores",
    "cf_instruction_scores",
    "complementary_topk",
    "entropy",
    "fps_grid",
    "role_split_indices",
    "uniform_all_indices",
    "future_mass",
    "gate_score",
    "random_indices",
    "topk_indices",
]
