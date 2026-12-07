"""CPU checks of the reweight-pure10 round (2026-12-06): ``prune.pure10`` (pure 10-step spatial sparsity on the fixed
near-frame geometric set S = FK body B + sink 84 + fingertips (78, 82) + stratified wrist sample of size n_w),
independent Action / Video reweighting, Bug A (oldbody) / Bug B (noself) ablations, nolg2, and all10."""

import math

import pytest
import torch
import torch.nn.functional as F

from fastwam.casestudy import fovea as fv
from fastwam.casestudy import selection as sel
from fastwam.casestudy.config import Pure10Config, parse_config

GRID = sel.Grid(frames=3, height=7, width=14)
FK = [r * 14 + c for r in range(2, 6) for c in range(1, 6)]  # 20 agentview body tokens (84 not in FK)
FK_WITH_SINK = sorted(set(FK) | {84})  # 21 agentview body tokens including sink 84
LG2 = math.log(2.0)

ARMS = {
    "nw": ("none", "none", False),
    "act": ("strict", "none", False),
    "vid": ("none", "strict", False),
    "both": ("strict", "strict", False),
    "both_oldbody": ("oldbody", "oldbody", False),
    "both_noself": ("strict", "noself", False),
    "both_nolg2": ("nolg2", "nolg2", False),
    "all10_both": ("strict", "noself", True),
}


def _cfg(wrist_n=16, action_bias="strict", video_bias="strict", all10=False, **extra_prune):
    return {
        "method": "prune",
        "num_inference_steps": 10,
        "record_attention": True,
        "record_future_share": True,
        "record_video_frame0": True,
        "record_motion": True,
        "score_layer": 18,
        "prune": {
            "pure10": {
                "wrist_n": wrist_n,
                "action_bias": action_bias,
                "video_bias": video_bias,
                "all10": all10,
            },
            **extra_prune,
        },
    }


def test_pure10_config_parse_and_validate():
    assert parse_config({"method": "dense"}).prune is None
    assert parse_config({"method": "prune", "prune": {"selection": "av", "keep_ratio": 0.2}}).prune.pure10 is None
    for n_w in (16, 8):
        for name, (ab, vb, all10) in ARMS.items():
            cfg = parse_config(_cfg(wrist_n=n_w, action_bias=ab, video_bias=vb, all10=all10))
            assert isinstance(cfg.prune.pure10, Pure10Config)
            assert (cfg.prune.pure10.wrist_n, cfg.prune.pure10.action_bias, cfg.prune.pure10.video_bias, cfg.prune.pure10.all10) == (
                n_w, ab, vb, all10
            )
            assert cfg.prune.step0_gain == 1.0 and cfg.prune.warmup_steps == 1
            assert cfg.record_future_share and cfg.record_video_frame0

    # Invalid configs must be rejected
    for bad in (
        _cfg(wrist_n=0),
        _cfg(wrist_n=48),
        _cfg(wrist_n=1, video_bias="noself"),
        _cfg(action_bias="noself"),
        _cfg(action_bias="bogus"),
        _cfg(video_bias="bogus"),
        _cfg(step0_gain=1.05),
        _cfg(warmup_steps=2),
        _cfg(fovea="interlace_w"),
        _cfg(reselect_every_step=True),
        _cfg(full_steps=[5]),
        _cfg(steer={"lam": 1.0}),
    ):
        with pytest.raises(ValueError):
            parse_config(bad)


@pytest.mark.parametrize("n_w,bw_name", ((16, "bw16"), (8, "bw8")))
def test_pure10_set_matches_read_body(n_w, bw_name):
    """S is identical across all pure10 arms and equals read_body(bw16 / bw8)'s token set."""
    bw_rows, bw_bias, _ = fv.read_body(bw_name, GRID, {"fk": FK}, (78, 82), 0)
    for name, (ab, vb, _) in ARMS.items():
        rows, act_vec, vid_mat, info = fv.pure10_spec(GRID, {"fk": FK}, n_w, ab, vb)
        assert torch.equal(rows, bw_rows), f"{name}: token set differs from {bw_name}"
        assert len(info["wrist_sampled"]) == n_w
        if name == "both_oldbody":
            for idx, j in enumerate(rows.tolist()):
                assert float(act_vec[idx]) == pytest.approx(bw_bias[j])
                assert float(vid_mat[0, idx]) == pytest.approx(bw_bias[j])


@pytest.mark.parametrize("n_w", (16, 8))
def test_pure10_bias_formulas(n_w):
    rows, act_nw, vid_nw, info = fv.pure10_spec(GRID, {"fk": FK}, n_w, "none", "none")
    assert torch.equal(act_nw, torch.zeros_like(act_nw))
    assert torch.equal(vid_nw, torch.zeros_like(vid_nw))

    rows_list = rows.tolist()
    b_set = set(FK)
    wp_set = set(info["wrist_sampled"])
    fg_set = b_set | {84, 78, 82}
    assert fg_set | wp_set == set(rows_list) and not (fg_set & wp_set)
    lg_w = math.log(47.0 / n_w)
    lg_w_cond = math.log(46.0 / (n_w - 1))
    lg_b = math.log(49.0 / len(FK))

    # P10_act: action strict, video 0
    _, act_a, vid_a, _ = fv.pure10_spec(GRID, {"fk": FK}, n_w, "strict", "none")
    assert torch.equal(vid_a, torch.zeros_like(vid_a))
    for idx, j in enumerate(rows_list):
        want = LG2 + (lg_w if j in wp_set else 0.0)
        assert float(act_a[idx]) == pytest.approx(want)

    # P10_vid: action 0, video strict (including diagonal)
    _, act_v, vid_v, _ = fv.pure10_spec(GRID, {"fk": FK}, n_w, "none", "strict")
    assert torch.equal(act_v, torch.zeros_like(act_v))
    for ri in range(len(rows_list)):
        assert torch.allclose(vid_v[ri], act_a)

    # P10_both: both strict
    _, act_b, vid_b, _ = fv.pure10_spec(GRID, {"fk": FK}, n_w, "strict", "strict")
    assert torch.equal(act_b, act_a) and torch.equal(vid_b, vid_v)

    # P10_both_oldbody: body gets legacy log(49/|B|)
    _, act_old, vid_old, _ = fv.pure10_spec(GRID, {"fk": FK}, n_w, "oldbody", "oldbody")
    for idx, j in enumerate(rows_list):
        want = LG2 + (lg_b if j in b_set else (lg_w if j in wp_set else 0.0))
        assert float(act_old[idx]) == pytest.approx(want)
        assert float(vid_old[0, idx]) == pytest.approx(want)

    # P10_both_nolg2: wrist log(47/n_w) only, no log 2
    _, act_nl, vid_nl, _ = fv.pure10_spec(GRID, {"fk": FK}, n_w, "nolg2", "nolg2")
    for idx, j in enumerate(rows_list):
        want = lg_w if j in wp_set else 0.0
        assert float(act_nl[idx]) == pytest.approx(want)
        assert float(vid_nl[0, idx]) == pytest.approx(want)

    # P10_both_noself: action strict; video diagonal = 0, off-diagonal conditional unbiased
    _, act_ns, vid_ns, _ = fv.pure10_spec(GRID, {"fk": FK}, n_w, "strict", "noself")
    assert torch.equal(act_ns, act_a)
    for ri, qi in enumerate(rows_list):
        for cj, kj in enumerate(rows_list):
            if ri == cj:
                want = 0.0
            elif kj not in wp_set:
                want = LG2
            elif qi in wp_set:
                want = LG2 + lg_w_cond
            else:
                want = LG2 + lg_w
            assert float(vid_ns[ri, cj]) == pytest.approx(want), f"mismatch at ({qi}, {kj})"


def test_pure10_sink_in_body_not_duplicated():
    rows, act_vec, vid_mat, info = fv.pure10_spec(GRID, {"fk": FK_WITH_SINK}, 16, "strict", "noself")
    assert info["sink"] == []
    assert rows.numel() == len(FK_WITH_SINK) + 2 + 16
    assert torch.diagonal(vid_mat).abs().max().item() == 0.0


def test_pure10_noself_sdpa_matches_manual():
    """Verify 2D noself mask [1, 1, n_q, f0 + n_q] in PyTorch SDPA matches manual attention."""
    rows, _, vid_mat, _ = fv.pure10_spec(GRID, {"fk": FK}, 16, "strict", "noself")
    f0, n_q, h, d = 98, int(rows.numel()), 4, 16
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, h, n_q, d, generator=g)
    k = torch.randn(1, h, f0 + n_q, d, generator=g)
    v = torch.randn(1, h, f0 + n_q, d, generator=g)
    mask = torch.zeros((1, 1, n_q, f0 + n_q), dtype=torch.float32)
    mask[0, 0, :, f0:] = vid_mat
    out_sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d) + mask
    out_ref = torch.matmul(torch.softmax(logits, dim=-1), v)
    assert torch.allclose(out_sdpa, out_ref, atol=1e-5, rtol=1e-5)
