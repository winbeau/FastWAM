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

try:
    import pacewam as _sparse_core
except ImportError:
    _sparse_core = None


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


def ucov_plan(
    h: int,
    w: int,
    counts: list[int],
    anchors: tuple[tuple[int, int], ...] = (),
    exclude: tuple[tuple[int, int], ...] | list[tuple[int, int]] | set[tuple[int, int]] = (),
) -> list[list[tuple[int, int]]]:
    """GeoMass v3 unified spatial coverage (lex_ucf): zero-hyperparameter lexicographic union-first
    min-d_cov selection on an h x w grid across len(counts) frames.
    Precomputes a budget-independent round-robin plan seeded by ``anchors`` (origin (0,0) first, then tips)
    and slices ``plan[f][:counts[f]]``, guaranteeing strict prefix nesting across all budgets."""
    n_frames = len(counts)
    if n_frames == 0:
        return []
    pts = [(r, c) for r in range(h) for c in range(w)]
    n_pts = len(pts)
    excl = set(exclude)
    avail_pts = [p for p in pts if p not in excl]
    n_avail = len(avail_pts)
    if n_avail == 0:
        return [[] for _ in range(n_frames)]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dist = {p: {q: math.hypot(p[0] - q[0], p[1] - q[1]) for q in pts} for p in pts}
    c_dist = {p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2 for p in pts}

    valid_anchors: list[tuple[int, int]] = []
    for a in anchors:
        if 0 <= a[0] < h and 0 <= a[1] < w and a not in excl and a not in valid_anchors:
            valid_anchors.append(a)

    plan: list[list[tuple[int, int]]] = [[] for _ in range(n_frames)]
    frame_sets: list[set[tuple[int, int]]] = [set() for _ in range(n_frames)]
    frame_min_d: list[dict[tuple[int, int], float]] = [{u: float("inf") for u in pts} for _ in range(n_frames)]
    union_set: set[tuple[int, int]] = set()
    union_min_d: dict[tuple[int, int], float] = {u: float("inf") for u in pts}

    def _dcov_with(cur_min_d: dict[tuple[int, int], float], p: tuple[int, int], is_empty: bool) -> float:
        if is_empty:
            return sum(dist[u][p] for u in pts) / n_pts
        return sum(min(cur_min_d[u], dist[u][p]) for u in pts) / n_pts

    anchor_idx = 0
    max_need = min(n_avail, max((int(c) for c in counts), default=0))
    for _ in range(max_need):
        for f in range(n_frames):
            if len(plan[f]) >= n_avail:
                continue
            if len(union_set) >= n_avail:
                union_set.clear()
                union_min_d = {u: float("inf") for u in pts}
            if anchor_idx < len(valid_anchors) and valid_anchors[anchor_idx] not in frame_sets[f]:
                best = valid_anchors[anchor_idx]
                anchor_idx += 1
            else:
                pool = [p for p in avail_pts if p not in union_set and p not in frame_sets[f]]
                if not pool:
                    pool = [p for p in avail_pts if p not in frame_sets[f]]
                u_empty = not union_set
                f_empty = not frame_sets[f]
                best = min(
                    pool,
                    key=lambda p: (
                        round(_dcov_with(union_min_d, p, u_empty), 10),
                        round(c_dist[p], 10),
                        round(_dcov_with(frame_min_d[f], p, f_empty), 10),
                        p[0],
                        p[1],
                    ),
                )
            plan[f].append(best)
            frame_sets[f].add(best)
            union_set.add(best)
            for u in pts:
                d_ub = dist[u][best]
                if d_ub < frame_min_d[f][u]:
                    frame_min_d[f][u] = d_ub
                if d_ub < union_min_d[u]:
                    union_min_d[u] = d_ub
    return [plan[f][:max(0, min(int(counts[f]), n_avail))] for f in range(n_frames)]


def dcov_stagger_plan(h: int, w: int, counts: list[int]) -> list[list[tuple[int, int]]]:
    """Zero-anchor sequential greedy min-d_cov without replacement across frames.
    For f = 0..F-1, picks counts[f] points from pool = [p not in union_set and p not in f_set]
    (resetting union_set only when full) minimizing lexicographic:
        (frame_dcov(f_set | {p}), union_dcov(union_set | {p}), center_dist(p), r, c).
    """
    if _sparse_core is not None:
        return _sparse_core.selection.dcov_stagger_plan(h, w, counts)
    n_frames = len(counts)
    if n_frames == 0:
        return []
    pts = [(r, c) for r in range(h) for c in range(w)]
    n_pts = len(pts)
    if n_pts == 0:
        return [[] for _ in range(n_frames)]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dist = {p: {q: math.hypot(p[0] - q[0], p[1] - q[1]) for q in pts} for p in pts}
    c_dist = {p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2 for p in pts}

    def _dcov_with(cur_min_d: dict[tuple[int, int], float], p: tuple[int, int], is_empty: bool) -> float:
        if is_empty:
            return sum(dist[u][p] for u in pts) / n_pts
        return sum(min(cur_min_d[u], dist[u][p]) for u in pts) / n_pts

    plan: list[list[tuple[int, int]]] = [[] for _ in range(n_frames)]
    union_set: set[tuple[int, int]] = set()
    union_min_d: dict[tuple[int, int], float] = {u: float("inf") for u in pts}

    for f in range(n_frames):
        need = max(0, min(int(counts[f]), n_pts))
        f_set: set[tuple[int, int]] = set()
        f_min_d: dict[tuple[int, int], float] = {u: float("inf") for u in pts}
        for _ in range(need):
            if len(union_set) >= n_pts:
                union_set.clear()
                union_min_d = {u: float("inf") for u in pts}
            pool = [p for p in pts if p not in union_set and p not in f_set]
            if not pool:
                union_set.clear()
                union_min_d = {u: float("inf") for u in pts}
                pool = [p for p in pts if p not in f_set]
            f_empty = not f_set
            u_empty = not union_set
            best = min(
                pool,
                key=lambda p: (
                    round(_dcov_with(f_min_d, p, f_empty), 10),
                    round(_dcov_with(union_min_d, p, u_empty), 10),
                    round(c_dist[p], 10),
                    p[0],
                    p[1],
                ),
            )
            plan[f].append(best)
            f_set.add(best)
            union_set.add(best)
            for u in pts:
                d_ub = dist[u][best]
                if d_ub < f_min_d[u]:
                    f_min_d[u] = d_ub
                if d_ub < union_min_d[u]:
                    union_min_d[u] = d_ub
    return plan


def shift_dcov_plan(h: int, w: int, counts: list[int], seed: int) -> list[list[tuple[int, int]]]:
    """Cranley-Patterson randomized dcov_stagger: one uniform toroidal shift (dr, dc) per call.
    Guarantees exact uniform marginal pi_j = counts[f] / (h * w) (zero skew on any grid)
    while preserving 100% cross-frame disjointness and low spatial coverage variance."""
    if _sparse_core is not None:
        return _sparse_core.selection.shift_dcov_plan(h, w, counts, seed, _torch=torch)
    base = dcov_stagger_plan(h, w, counts)
    if h <= 0 or w <= 0:
        return base
    g = torch.Generator(device="cpu").manual_seed((int(seed) + 4001) & 0x7FFFFFFF)
    dr = int(torch.randint(0, h, (1,), generator=g).item())
    dc = int(torch.randint(0, w, (1,), generator=g).item())
    return [[((r + dr) % h, (c + dc) % w) for (r, c) in pts_f] for pts_f in base]


def sys_zorder_plan(h: int, w: int, counts: list[int], seed: int) -> list[list[tuple[int, int]]]:
    """Morton Z-order systematic sampling across frames with exact uniform marginal pi_j = counts[f] / (h * w).
    Applies a uniform cyclic shift along the 2D Morton curve; 100% cross-frame disjoint whenever sum(counts) <= h * w."""
    if _sparse_core is not None:
        return _sparse_core.selection.sys_zorder_plan(h, w, counts, seed, _torch=torch)
    n_frames = len(counts)
    if n_frames == 0:
        return []
    n_pts = h * w
    if n_pts == 0:
        return [[] for _ in range(n_frames)]

    def _morton(r: int, c: int) -> int:
        z = 0
        for bit in range(4):
            z |= ((r >> bit) & 1) << (2 * bit + 1)
            z |= ((c >> bit) & 1) << (2 * bit)
        return z

    z_pts = sorted(((r, c) for r in range(h) for c in range(w)), key=lambda p: _morton(p[0], p[1]))
    ks = [max(0, min(int(c), n_pts)) for c in counts]
    k_tot = sum(ks)
    if k_tot == 0:
        return [[] for _ in range(n_frames)]

    g = torch.Generator(device="cpu").manual_seed((int(seed) + 5003) & 0x7FFFFFFF)
    rot = int(torch.randint(0, n_pts, (1,), generator=g).item())
    u_frac = min(float(torch.rand(1, generator=g).item()), 1.0 - 1e-9)

    if k_tot <= n_pts:
        slots = [(rot + min(n_pts - 1, int(math.floor(((u_frac + t) * n_pts) / float(k_tot))))) % n_pts for t in range(k_tot)]
        plan: list[list[tuple[int, int]]] = [[] for _ in range(n_frames)]
        assigned = [0] * n_frames
        for sl in slots:
            f_best = min(
                (f for f in range(n_frames) if assigned[f] < ks[f]),
                key=lambda f: ((assigned[f] + 0.5) / float(ks[f]), f),
            )
            plan[f_best].append(z_pts[sl])
            assigned[f_best] += 1
        return plan

    plan = []
    for f, kf in enumerate(ks):
        if kf <= 0:
            plan.append([])
            continue
        rot_f = (rot + int(round(f * float(n_pts) / float(n_frames)))) % n_pts
        plan.append([
            z_pts[(rot_f + min(n_pts - 1, int(math.floor(((u_frac + t) * n_pts) / float(kf))))) % n_pts]
            for t in range(kf)
        ])
    return plan


def _gilbert2d_order(h: int, w: int) -> list[tuple[int, int]]:
    """Generalized Hilbert curve (gilbert2d) over an arbitrary h x w grid, returned as (r, c) cells in curve order.
    A Hamiltonian path with unit (4-connected) steps on 4x4 / 5x5 / 7x7 (no Morton-Z discontinuous jumps)."""
    if _sparse_core is not None:
        return _sparse_core.selection._gilbert2d_order(h, w)
    out: list[tuple[int, int]] = []
    if h <= 0 or w <= 0:
        return out

    def _sgn(v: int) -> int:
        return (v > 0) - (v < 0)

    def _gen(x: int, y: int, ax: int, ay: int, bx: int, by: int) -> None:
        wd, ht = abs(ax + ay), abs(bx + by)
        dax, day, dbx, dby = _sgn(ax), _sgn(ay), _sgn(bx), _sgn(by)
        if ht == 1:
            for _ in range(wd):
                out.append((y, x))
                x, y = x + dax, y + day
            return
        if wd == 1:
            for _ in range(ht):
                out.append((y, x))
                x, y = x + dbx, y + dby
            return
        ax2, ay2, bx2, by2 = ax // 2, ay // 2, bx // 2, by // 2
        w2, h2 = abs(ax2 + ay2), abs(bx2 + by2)
        if 2 * wd > 3 * ht:
            if (w2 % 2) and (wd > 2):
                ax2, ay2 = ax2 + dax, ay2 + day
            _gen(x, y, ax2, ay2, bx, by)
            _gen(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
        else:
            if (h2 % 2) and (ht > 2):
                bx2, by2 = bx2 + dbx, by2 + dby
            _gen(x, y, bx2, by2, ax2, ay2)
            _gen(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
            _gen(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2))

    if w >= h:
        _gen(0, 0, w, 0, 0, h)
    else:
        _gen(0, 0, 0, h, w, 0)
    return out


def _sys_interleave(n_pts: int, ks: list[int], seed: int) -> list[list[int]]:
    """Curve-index systematic sampling shared by sys_hilbert / sys_zorder_u (same RNG stream as sys_zorder: rot, then u_frac).
    k_tot = sum(ks) equispaced slots along a length-n_pts curve, one uniform cyclic shift rot, Bresenham-interleaved over
    frames by (assigned + 0.5) / k_f; a slot already held by every eligible frame moves cyclically to the next free index.
    Gives the exact marginal pi_j = k_f / n_pts, zero within-frame duplicates and union = min(n_pts, k_tot) for ALL budgets;
    when k_tot <= n_pts it is bit-identical to sys_zorder_plan's disjoint branch."""
    n_frames = len(ks)
    plan_idx: list[list[int]] = [[] for _ in range(n_frames)]
    k_tot = sum(ks)
    if n_pts <= 0 or k_tot == 0:
        return plan_idx
    g = torch.Generator(device="cpu").manual_seed((int(seed) + 5003) & 0x7FFFFFFF)
    rot = int(torch.randint(0, n_pts, (1,), generator=g).item())
    u_frac = min(float(torch.rand(1, generator=g).item()), 1.0 - 1e-9)
    used: list[set[int]] = [set() for _ in range(n_frames)]
    for t in range(k_tot):
        sl0 = (rot + int(math.floor(((u_frac + t) * n_pts) / float(k_tot)))) % n_pts
        for off in range(n_pts):
            sl = (sl0 + off) % n_pts
            elig = [f for f in range(n_frames) if len(plan_idx[f]) < ks[f] and sl not in used[f]]
            if elig:
                f_best = min(elig, key=lambda f: ((len(plan_idx[f]) + 0.5) / float(ks[f]), f))
                plan_idx[f_best].append(sl)
                used[f_best].add(sl)
                break
    return plan_idx


def sys_hilbert_plan(h: int, w: int, counts: list[int], seed: int) -> list[list[tuple[int, int]]]:
    """Systematic sampling along the generalized Hilbert curve (gilbert2d) across frames (see _sys_interleave):
    exact uniform marginal, zero within-frame duplicates, union = min(h * w, sum(counts)) for every budget."""
    if _sparse_core is not None:
        return _sparse_core.selection.sys_hilbert_plan(h, w, counts, seed, _torch=torch)
    n_frames = len(counts)
    if n_frames == 0:
        return []
    n_pts = h * w
    if n_pts == 0:
        return [[] for _ in range(n_frames)]
    h_pts = _gilbert2d_order(h, w)
    ks = [max(0, min(int(c), n_pts)) for c in counts]
    return [[h_pts[i] for i in idx] for idx in _sys_interleave(n_pts, ks, seed)]


def sys_zorder_u_plan(h: int, w: int, counts: list[int], seed: int) -> list[list[tuple[int, int]]]:
    """sys_zorder with the k_tot > n_pts branch fixed: same Morton curve and RNG stream, single Bresenham-interleaved branch
    for ALL budgets (see _sys_interleave). Bit-identical to sys_zorder_plan whenever sum(counts) <= h * w; otherwise the
    cross-frame union is maximal (= h * w) instead of collapsing through rot_f aliasing."""
    if _sparse_core is not None:
        return _sparse_core.selection.sys_zorder_u_plan(h, w, counts, seed, _torch=torch)
    n_frames = len(counts)
    if n_frames == 0:
        return []
    n_pts = h * w
    if n_pts == 0:
        return [[] for _ in range(n_frames)]

    def _morton(r: int, c: int) -> int:
        z = 0
        for bit in range(4):
            z |= ((r >> bit) & 1) << (2 * bit + 1)
            z |= ((c >> bit) & 1) << (2 * bit)
        return z

    z_pts = sorted(((r, c) for r in range(h) for c in range(w)), key=lambda p: _morton(p[0], p[1]))
    ks = [max(0, min(int(c), n_pts)) for c in counts]
    return [[z_pts[i] for i in idx] for idx in _sys_interleave(n_pts, ks, seed)]


def ucov_1sat(h: int, w: int, anchors: tuple[tuple[int, int], ...] = ()) -> int:
    """Smallest prefix length of ucov_plan(h, w, [h*w], anchors)[0] achieving max_u d(u, S) <= 1.0."""
    pts = [(r, c) for r in range(h) for c in range(w)]
    order = ucov_plan(h, w, [len(pts)], anchors=anchors)[0]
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
    far_gamma: float = 0.5,
    wr_far_ratio: float = 0.2,
    wr_far_min: int = 0,
    wr_sampler: str = "ucov",
    per_frame: bool = False,
    seed: int = 0,
    wr_budget_frac: float = 0.5,
    lookahead_gamma: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """Camera-Role Stratification:
      - Static 3rd-person camera: foreground change (`diff`)
      - Ego-motion wrist camera: `random` (uniform without replacement, Priority 0), `fps`, `min_dcov`, or `ucov`.
    When ``per_frame=True``, splits budget evenly across all future frames (no near-frame inflation).
    Returns (sorted kept indices [k], metadata dict)."""
    device = score.device
    pf = grid.per_frame
    h, w, vw = grid.height, grid.width, grid.width // 2
    n_fut_frames = grid.frames - 1
    k = max(1, min(int(k), grid.num_future))
    wr_per = h * vw
    s_raw = score.float()

    if per_frame:
        # Per-frame stratified camera-role selection across all F future frames with execution-horizon weighting.
        if abs(lookahead_gamma - 1.0) < 1e-6 or n_fut_frames <= 1:
            f_base, f_rem = divmod(k, n_fut_frames)
            kf_list = [f_base + (1 if f < f_rem else 0) for f in range(n_fut_frames)]
        else:
            w_tot = 1.0 + max(0.0, float(lookahead_gamma)) * (n_fut_frames - 1)
            k0 = max(1, min(pf, int(round(k / w_tot))))
            k_rem = max(0, k - k0)
            fb, fr = divmod(k_rem, n_fut_frames - 1)
            kf_list = [k0] + [min(pf, fb + (1 if i < fr else 0)) for i in range(n_fut_frames - 1)]
        idx_3rd: list[int] = []
        idx_wr: list[int] = []
        exec_3rd: set[int] = set()
        exec_wr: set[int] = set()
        rem_flip = 0
        # Cross-frame without-replacement uniform random stream (exact marginal pi = k_w / P, zero cross-frame collisions)
        stagger_pool: list[int] = []
        stagger_round = 0
        def _take_stagger(kw_need: int) -> list[tuple[int, int]]:
            nonlocal stagger_pool, stagger_round
            picked_p: list[int] = []
            picked_set: set[int] = set()
            while len(picked_p) < kw_need:
                if not stagger_pool:
                    g = torch.Generator(device="cpu").manual_seed((int(seed) + 1009 + stagger_round * 97) & 0x7FFFFFFF)
                    stagger_pool = torch.randperm(wr_per, generator=g).tolist()
                    stagger_round += 1
                cand = stagger_pool.pop(0)
                if cand not in picked_set:
                    picked_p.append(cand)
                    picked_set.add(cand)
            return [(p // vw, p % vw) for p in picked_p]

        # 2x2 quadrant-stratified cross-frame uniform random stream (zero anchors, guarantees balanced spatial coverage)
        q_cells: list[list[int]] = [[], [], [], []]
        r_cut, c_cut = h // 2, vw // 2
        for rr in range(h):
            for cc in range(vw):
                qid = (0 if rr < r_cut else 2) + (0 if cc < c_cut else 1)
                q_cells[qid].append(rr * vw + cc)
        q_pools: list[list[int]] = [[], [], [], []]
        q_rounds = [0, 0, 0, 0]
        gq0 = torch.Generator(device="cpu").manual_seed((int(seed) + 2027) & 0x7FFFFFFF)
        q_order = torch.randperm(4, generator=gq0).tolist()
        q_cursor = 0
        def _take_quad_stagger(kw_need: int) -> list[tuple[int, int]]:
            nonlocal q_cursor
            picked_p: list[int] = []
            picked_set: set[int] = set()
            while len(picked_p) < kw_need:
                qid = q_order[q_cursor % 4]
                q_cursor += 1
                cells = q_cells[qid]
                if not cells:
                    continue
                if not q_pools[qid]:
                    gq = torch.Generator(device="cpu").manual_seed((int(seed) + 3001 + qid * 131 + q_rounds[qid] * 97) & 0x7FFFFFFF)
                    perm_q = torch.randperm(len(cells), generator=gq).tolist()
                    q_pools[qid] = [cells[i] for i in perm_q]
                    q_rounds[qid] += 1
                cand = q_pools[qid].pop(0)
                if cand not in picked_set:
                    picked_p.append(cand)
                    picked_set.add(cand)
            return [(p // vw, p % vw) for p in picked_p]

        k3_list: list[int] = []
        kw_list: list[int] = []
        for f in range(n_fut_frames):
            kf = kf_list[f]
            if kf <= 0:
                k3_list.append(0)
                kw_list.append(0)
                continue
            if abs(wr_budget_frac - 0.5) < 1e-6:
                k3, kw = kf // 2, kf // 2
                if kf % 2 == 1:
                    if rem_flip % 2 == 0:
                        k3 += 1
                    else:
                        kw += 1
                    rem_flip += 1
            else:
                kw = max(0, min(kf, int(round(kf * wr_budget_frac))))
                k3 = kf - kw
            k3_list.append(min(k3, wr_per))
            kw_list.append(min(kw, wr_per))

        dcov_frames = (
            dcov_stagger_plan(h, vw, kw_list) if wr_sampler == "dcov_stagger"
            else shift_dcov_plan(h, vw, kw_list, int(seed)) if wr_sampler == "shift_dcov"
            else sys_zorder_plan(h, vw, kw_list, int(seed)) if wr_sampler == "sys_zorder"
            else sys_zorder_u_plan(h, vw, kw_list, int(seed)) if wr_sampler == "sys_zorder_u"
            else sys_hilbert_plan(h, vw, kw_list, int(seed)) if wr_sampler == "sys_hilbert"
            else None
        )

        for f in range(n_fut_frames):
            k3, kw = k3_list[f], kw_list[f]
            if k3 <= 0 and kw <= 0:
                continue
            # 3rd-person: foreground diff top-k3 inside frame f
            if k3 > 0:
                cand_3rd = [f * pf + r * w + c for r in range(h) for c in range(vw)]
                cand_t = torch.tensor(cand_3rd, dtype=torch.long, device=device)
                top_l = torch.topk(s_raw[cand_t], k3).indices
                ch_3rd = cand_t[top_l].cpu().tolist()
                idx_3rd.extend(ch_3rd)
                if f == 0:
                    exec_3rd.update(ch_3rd)
            # Wrist: zero-anchor dcov_stagger / shift_dcov / sys_zorder, unbiased rand_stagger, or legacy samplers
            if kw > 0:
                if wr_sampler in ("dcov_stagger", "shift_dcov", "sys_zorder", "sys_zorder_u", "sys_hilbert"):
                    pts_f = dcov_frames[f]
                elif wr_sampler == "quad_rand_stagger":
                    pts_f = _take_quad_stagger(kw)
                elif wr_sampler == "rand_stagger":
                    pts_f = _take_stagger(kw)
                elif wr_sampler == "random":
                    g = torch.Generator(device="cpu").manual_seed((int(seed) + 1009 + f) & 0x7FFFFFFF)
                    perm = torch.randperm(wr_per, generator=g)[:kw].tolist()
                    pts_f = [(p // vw, p % vw) for p in perm]
                elif wr_sampler == "fps":
                    pts_f = fps_grid(h, vw, kw, anchors=())
                elif wr_sampler == "ucov":
                    pts_f = ucov_plan(h, vw, [kw], anchors=())[0]
                else:
                    pts_f = min_dcov_grid(h, vw, kw, anchors=())
                ch_wr = [f * pf + r * w + (vw + c) for (r, c) in pts_f]
                idx_wr.extend(ch_wr)
                if f == 0:
                    exec_wr.update(ch_wr)
        s_3rd_exec_idx = [r * w + c for r in range(h) for c in range(vw)]
        s_3rd_exec = s_raw[torch.tensor(s_3rd_exec_idx, dtype=torch.long, device=device)].detach().cpu()
        exec_3rd_local = [((j // w) * vw + (j % w)) for j in sorted(exec_3rd)]
        all_wrist = set(idx_wr)
        kept = torch.tensor(sorted(set(idx_3rd + idx_wr)), dtype=torch.long, device=device)
        meta = {
            "n_fut_frames": n_fut_frames,
            "wr_per": wr_per,
            "n_tips": 0,
            "n_wr_near": len(exec_wr),
            "n_wr_far": len(all_wrist) - len(exec_wr),
            "n_3rd_near": len(exec_3rd),
            "n_3rd_far": len(idx_3rd) - len(exec_3rd),
            "sampled_wrist": all_wrist,
            "all_wrist": all_wrist,
            "exec_wrist": exec_wr,
            "exec_3rd": exec_3rd,
            "exec_3rd_local": exec_3rd_local,
            "s_3rd_exec": s_3rd_exec,
        }
        return kept, meta

    if abs(wr_budget_frac - 0.5) < 1e-6:
        k_3rd = (k + 1) // 2
        k_wr = k - k_3rd
    else:
        k_wr = max(0, min(k, int(round(k * wr_budget_frac))))
        k_3rd = k - k_wr

    # 3rd-person: lookahead-discounted foreground change
    s3 = s_raw.clone()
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
    exec_3rd = {j for j in idx_3rd if j < pf}
    n_3rd_near = len(exec_3rd)
    n_3rd_far = len(idx_3rd) - n_3rd_near

    # Executed-horizon 3rd-person raw diff scores [wr_per] and kept local indices for s2_w95 / s1
    s_3rd_exec_idx = [r * w + c for r in range(h) for c in range(vw)]
    s_3rd_exec = s_raw[torch.tensor(s_3rd_exec_idx, dtype=torch.long, device=device)].detach().cpu()
    exec_3rd_local = [((j // w) * vw + (j % w)) for j in sorted(exec_3rd)]

    # Wrist sampling
    ucov_anchors = ((0, 0),) + tuple(tips)
    idx_wr_far: list[int] = []
    if k_wr > wr_per and n_fut_frames > 1:
        n_wr_near = wr_per
        pts_near = [(r, c) for r in range(h) for c in range(vw)]
        rem_wr = k_wr - wr_per
        for f in range(1, n_fut_frames):
            take_f = min(wr_per, rem_wr)
            if take_f <= 0:
                break
            if wr_sampler == "random":
                g = torch.Generator(device="cpu").manual_seed((int(seed) + 1009 + f) & 0x7FFFFFFF)
                perm = torch.randperm(wr_per, generator=g)[:take_f].tolist()
                pts_f = [(p // vw, p % vw) for p in perm]
            else:
                pts_f = ucov_plan(h, vw, [take_f], anchors=ucov_anchors)[0]
            idx_wr_far.extend(f * pf + r * w + (vw + c) for (r, c) in pts_f)
            rem_wr -= take_f
        n_wr_far = len(idx_wr_far)
    else:
        spill = 0
        if n_fut_frames > 1 and wr_far_ratio > 0.0 and wr_sampler != "random":
            k_1sat = ucov_1sat(h, vw, anchors=ucov_anchors) if wr_sampler == "ucov" else min_dcov_1sat(h, vw, anchors=tips)
            spill = min(max(0, k_wr - k_1sat), int(round(wr_far_ratio * k_wr)))
            if spill < wr_far_min:
                spill = 0
        n_wr_far = min(wr_per, spill) if n_fut_frames > 1 else 0
        n_wr_near = k_wr - n_wr_far
        if wr_sampler == "random":
            g = torch.Generator(device="cpu").manual_seed((int(seed) + 1009) & 0x7FFFFFFF)
            perm = torch.randperm(wr_per, generator=g)[:n_wr_near].tolist()
            pts_near = [(p // vw, p % vw) for p in perm]
        elif wr_sampler == "ucov":
            pts_near = ucov_plan(h, vw, [n_wr_near], anchors=ucov_anchors)[0]
        elif wr_sampler == "fps":
            pts_near = fps_grid(h, vw, n_wr_near, anchors=tips)
        else:
            pts_near = min_dcov_grid(h, vw, n_wr_near, anchors=tips)
        if n_wr_far > 0 and n_fut_frames > 1:
            n_disjoint = min(n_wr_far, wr_per - len(pts_near))
            if wr_sampler == "ucov":
                pts_far = ucov_plan(h, vw, [n_disjoint], anchors=(), exclude=pts_near)[0]
                if n_wr_far > len(pts_far):
                    pts_far = ucov_plan(h, vw, [n_wr_far], anchors=tuple(pts_far))[0]
            else:
                pts_far = min_dcov_grid(h, vw, n_disjoint, anchors=(), exclude=pts_near)
                if n_wr_far > len(pts_far):
                    pts_far = min_dcov_grid(h, vw, n_wr_far, anchors=tuple(pts_far))
            idx_wr_far = [pf + r * w + (vw + c) for (r, c) in pts_far]
    idx_wr_near = [r * w + (vw + c) for (r, c) in pts_near]
    tip_indices = set() if wr_sampler == "random" else {r * w + (vw + c) for (r, c) in tips if (r, c) in pts_near}
    sampled_wrist = {j for j in idx_wr_near if j not in tip_indices}
    sampled_wrist.update(idx_wr_far)
    exec_wr = set(idx_wr_near)
    all_wrist = exec_wr | set(idx_wr_far)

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
        "exec_wrist": exec_wr,
        "exec_3rd": exec_3rd,
        "exec_3rd_local": exec_3rd_local,
        "s_3rd_exec": s_3rd_exec,
    }
    return kept, meta


def uniform_all_indices(
    k: int,
    grid: Grid,
    device: torch.device,
    tips: tuple[tuple[int, int], ...] = ((5, 1), (5, 5)),
) -> tuple[torch.Tensor, dict]:
    """GeoScaffold-style symmetric uniform spatial coverage (U-COV) on BOTH cameras (near frame first)."""
    pf = grid.per_frame
    h, w, vw = grid.height, grid.width, grid.width // 2
    n_fut_frames = grid.frames - 1
    k = max(1, min(int(k), grid.num_future))
    k_3rd = (k + 1) // 2
    k_wr = k - k_3rd
    cam_per = h * vw

    pts_3rd = ucov_plan(h, vw, [min(k_3rd, cam_per)], anchors=((0, 0),))[0]
    idx_3rd_near = [r * w + c for (r, c) in pts_3rd]
    idx_3rd = list(idx_3rd_near)
    if k_3rd > cam_per and n_fut_frames > 1:
        idx_3rd += [pf + r * w + c for (r, c) in ucov_plan(h, vw, [min(k_3rd - cam_per, cam_per)], anchors=((0, 0),))[0]]

    n_wr_near = min(k_wr, cam_per)
    ucov_anchors = ((0, 0),) + tuple(tips)
    pts_wr = ucov_plan(h, vw, [n_wr_near], anchors=ucov_anchors)[0]
    idx_wr_near = [r * w + (vw + c) for (r, c) in pts_wr]
    idx_wr = list(idx_wr_near)
    tip_indices = {r * w + (vw + c) for (r, c) in tips if (r, c) in pts_wr}
    n_wr_far = 0
    if k_wr > cam_per and n_fut_frames > 1:
        n_wr_far = min(k_wr - cam_per, cam_per)
        idx_wr += [pf + r * w + (vw + c) for (r, c) in ucov_plan(h, vw, [n_wr_far], anchors=ucov_anchors)[0]]

    kept = torch.tensor(sorted(set(idx_3rd + idx_wr)), dtype=torch.long, device=device)
    meta = {
        "n_fut_frames": n_fut_frames,
        "wr_per": cam_per,
        "n_tips": len(tip_indices),
        "n_wr_near": n_wr_near,
        "n_wr_far": n_wr_far,
        "n_3rd_near": len(idx_3rd_near),
        "n_3rd_far": max(0, k_3rd - cam_per),
        "sampled_wrist": {j for j in idx_wr if j not in tip_indices},
        "all_wrist": set(idx_wr),
        "exec_wrist": set(idx_wr_near),
        "exec_3rd": set(idx_3rd_near),
        "exec_3rd_local": [((j // w) * vw + (j % w)) for j in sorted(idx_3rd_near)],
        "s_3rd_exec": torch.ones(cam_per, dtype=torch.float32),
    }
    return kept, meta


def cf_csmc_bias(
    m_fut: torch.Tensor,
    kept: torch.Tensor | list[int],
    n_frames: int,
    height: int,
    width: int,
    tau: float = 0.02,
    lam: float = 1.0,
    n_exec_frames: int | None = None,
) -> tuple[torch.Tensor, dict[tuple[int, int], float]]:
    """Stratum-exact (camera, frame) Mass Conservation bias (and Execution-Anchored ea_csmc).
    For each camera c in {0, 1} and future frame f in {0, ..., n_frames - 1}:
        rho_{c,f} = sum_{j in S_{c,f}} m_fut[j] / sum_{j in V_{c,f}} m_fut[j]
        b_raw_{c,f} = clip(log((1 + tau) / (rho_{c,f} + tau)), 0, 6)
    When ``n_exec_frames`` is set (ea_csmc), non-executed lookahead frames f >= n_exec_frames are
    execution-anchored: b_{c,f} = min(b_raw_{c,f}, b_raw_{c,0}) (whenever S_{c,0} is non-empty).
    Empty strata S_{c,f} or zero-mass strata return 0.0 gracefully.
    """
    if _sparse_core is not None:
        return _sparse_core.reweight.cf_csmc_bias(
            m_fut, kept, n_frames, height, width, tau=tau, lam=lam, n_exec_frames=n_exec_frames
        )
    m = m_fut.detach().float().reshape(-1).cpu()
    per = height * width
    vw = width // 2
    n_tok = n_frames * per
    if int(m.numel()) != n_tok:
        raise ValueError(f"cf_csmc_bias: m_fut len {int(m.numel())} != {n_tok}")
    kept_list = kept.detach().cpu().tolist() if torch.is_tensor(kept) else [int(j) for j in kept]
    tau_f = max(0.0, float(tau))
    lam_f = float(lam)
    j_all = torch.arange(n_tok, dtype=torch.long)
    fr_all = j_all // per
    cam_all = ((j_all % per) % width >= vw).long()

    strata_kept: dict[tuple[int, int], list[int]] = {}
    for j in kept_list:
        key = (int(((j % per) % width) >= vw), int(j // per))
        strata_kept.setdefault(key, []).append(j)

    b_raw: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        for f in range(n_frames):
            s_cf = strata_kept.get((c, f))
            if not s_cf:
                b_raw[(c, f)] = 0.0
                continue
            v_mask = (cam_all == c) & (fr_all == f)
            tot = float(m[v_mask].sum().item())
            if tot <= 1e-12:
                b_raw[(c, f)] = 0.0
                continue
            kept_mass = float(m[s_cf].sum().item())
            rho = max(0.0, min(1.0, kept_mass / tot))
            denom = rho + tau_f
            if denom <= 1e-12:
                dl = 6.0
            else:
                dl = max(0.0, min(6.0, math.log((1.0 + tau_f) / denom)))
            b_raw[(c, f)] = dl

    b_cf: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        has_f0 = bool(strata_kept.get((c, 0)))
        for f in range(n_frames):
            dl = b_raw[(c, f)]
            if n_exec_frames is not None and f >= n_exec_frames and has_f0 and strata_kept.get((c, f)):
                dl = min(dl, b_raw[(c, 0)])
            b_cf[(c, f)] = lam_f * dl

    out = torch.tensor(
        [b_cf[(int(((j % per) % width) >= vw), int(j // per))] for j in kept_list],
        dtype=torch.float32,
    )
    return out, b_cf


def zsig_ea_csmc_bias(
    m_fut: torch.Tensor,
    signal: torch.Tensor,
    kept: torch.Tensor | list[int],
    n_frames: int,
    height: int,
    width: int,
    tau: float = 0.02,
    lam: float = 1.0,
    n_exec_frames: int | None = None,
    power: float = 1.0,
    use_z_ratio: bool = True,
    subtract_floor: bool = False,
    ea_z_ratio: bool = False,
) -> tuple[torch.Tensor, dict[tuple[int, int], float]]:
    """Softmax-Coupled Signal-Conserving Reweighting (zsig_ea / zsig2_ea / sig_ea / ezsig2_ea / ezsig1_ea).
    Conserves motion-weighted attention output using Stage-1 token change d_j = ||x0[j] - z0[j]||_2
    and the exact softmax denominator contraction factor Z_ratio.
    When ``subtract_floor=True`` (ezsig2_ea / ezsig1_ea), subtracts per-frame isotropic denoising
    noise floor d_floor(f) = Quantile_0.25({d_j : j in F_f}) via Pythagoras max(0, d_j^2 - d_floor^2).
    When ``ea_z_ratio=True``, accounts for the execution-anchor clamp on lookahead frames in Z_ratio.
    ``m_fut`` must be per-query mean action attention mass so sum(m_fut) = m_fut_tot in [0, 1].
    """
    if _sparse_core is not None:
        return _sparse_core.reweight.zsig_ea_csmc_bias(
            m_fut, signal, kept, n_frames, height, width,
            tau=tau, lam=lam, n_exec_frames=n_exec_frames,
            power=power, use_z_ratio=use_z_ratio, subtract_floor=subtract_floor, ea_z_ratio=ea_z_ratio,
        )
    m = m_fut.detach().float().reshape(-1).cpu().clamp_min(0.0)
    d = signal.detach().float().reshape(-1).cpu().clamp_min(0.0)
    per = height * width
    vw = width // 2
    n_tok = n_frames * per
    if int(m.numel()) != n_tok:
        raise ValueError(f"zsig_ea_csmc_bias: m_fut len {int(m.numel())} != {n_tok}")
    if int(d.numel()) != n_tok:
        raise ValueError(f"zsig_ea_csmc_bias: signal len {int(d.numel())} != {n_tok}")
    kept_list = kept.detach().cpu().tolist() if torch.is_tensor(kept) else [int(j) for j in kept]
    tau_f = max(0.0, float(tau))
    lam_f = float(lam)
    pow_f = float(power)
    if pow_f == 0.0:
        w = torch.ones_like(m)
    elif subtract_floor:
        w = torch.zeros_like(d)
        for f in range(n_frames):
            d_f = d[f * per : (f + 1) * per]
            if d_f.numel() == 0:
                continue
            d_fl = float(torch.quantile(d_f, 0.25).item())
            e_ex = (d_f * d_f - d_fl * d_fl).clamp_min(0.0)
            if pow_f == 2.0:
                w[f * per : (f + 1) * per] = e_ex
            elif pow_f == 1.0:
                w[f * per : (f + 1) * per] = e_ex.sqrt()
            else:
                w[f * per : (f + 1) * per] = e_ex.sqrt().pow(pow_f)
    else:
        w = d.pow(pow_f)
    ms = m * w

    j_all = torch.arange(n_tok, dtype=torch.long)
    fr_all = j_all // per
    cam_all = ((j_all % per) % width >= vw).long()

    strata_kept: dict[tuple[int, int], list[int]] = {}
    for j in kept_list:
        key = (int(((j % per) % width) >= vw), int(j // per))
        strata_kept.setdefault(key, []).append(j)

    m_cf_dict: dict[tuple[int, int], float] = {}
    rho_mass: dict[tuple[int, int], float] = {}
    rho_sig: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        for f in range(n_frames):
            v_mask = (cam_all == c) & (fr_all == f)
            m_cf = float(m[v_mask].sum().item())
            ms_cf = float(ms[v_mask].sum().item())
            m_cf_dict[(c, f)] = m_cf
            s_cf = strata_kept.get((c, f))
            if s_cf and m_cf > 1e-12:
                rm = max(0.0, min(1.0, float(m[s_cf].sum().item()) / m_cf))
                rs = max(0.0, min(1.0, float(ms[s_cf].sum().item()) / ms_cf)) if ms_cf > 1e-12 else rm
                rho_mass[(c, f)] = rm
                rho_sig[(c, f)] = rs
            else:
                rho_mass[(c, f)] = 0.0
                rho_sig[(c, f)] = 0.0

    if use_z_ratio:
        raw_tot = sum(m_cf_dict.values())
        scale = ((1.0 - 1e-6) / raw_tot) if raw_tot > (1.0 - 1e-6) else 1.0
        m_fut_tot = min(1.0 - 1e-6, raw_tot)
        kept_ratio_sum = 0.0
        for c in (0, 1):
            has_f0 = bool(strata_kept.get((c, 0)))
            for f in range(n_frames):
                s_cf = strata_kept.get((c, f))
                m_cf = m_cf_dict[(c, f)] * scale
                if s_cf and m_cf > 1e-12:
                    rs_eff = rho_sig[(c, f)]
                    if ea_z_ratio and n_exec_frames is not None and f >= n_exec_frames and has_f0:
                        rs_eff = max(rs_eff, rho_sig[(c, 0)])
                    eff_r = min(1.0, rho_mass[(c, f)] / max(rs_eff, 1e-12))
                    kept_ratio_sum += m_cf * eff_r
        z_raw = (1.0 - m_fut_tot) / max(1e-6, 1.0 - kept_ratio_sum)
        z_ratio = max(max(1e-6, 1.0 - m_fut_tot), min(1.0, z_raw))
    else:
        z_ratio = 1.0

    b_raw: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        for f in range(n_frames):
            s_cf = strata_kept.get((c, f))
            if not s_cf or m_cf_dict[(c, f)] <= 1e-12:
                b_raw[(c, f)] = 0.0
                continue
            num = z_ratio * (1.0 + tau_f)
            den = rho_sig[(c, f)] + tau_f
            dl = max(-2.0, min(6.0, math.log(max(num, 1e-12) / max(den, 1e-12))))
            b_raw[(c, f)] = dl

    b_cf: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        has_f0 = bool(strata_kept.get((c, 0)))
        for f in range(n_frames):
            dl = b_raw[(c, f)]
            if n_exec_frames is not None and f >= n_exec_frames and has_f0 and strata_kept.get((c, f)):
                dl = min(dl, b_raw[(c, 0)])
            b_cf[(c, f)] = lam_f * dl

    out = torch.tensor(
        [b_cf[(int(((j % per) % width) >= vw), int(j // per))] for j in kept_list],
        dtype=torch.float32,
    )
    return out, b_cf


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
    "cf_csmc_bias",
    "zsig_ea_csmc_bias",
    "cf_instruction_scores",
    "complementary_topk",
    "dcov_stagger_plan",
    "shift_dcov_plan",
    "sys_zorder_plan",
    "sys_hilbert_plan",
    "sys_zorder_u_plan",
    "entropy",
    "fps_grid",
    "role_split_indices",
    "uniform_all_indices",
    "future_mass",
    "gate_score",
    "random_indices",
    "topk_indices",
]
