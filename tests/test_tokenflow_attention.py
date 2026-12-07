"""
tokenflow_utils.sdpa_extended_attention が TokenFlow 原実装の拡張自己注意と等価であることを確認するテスト．
"""
import os
import sys

import pytest
import torch

CODE_DIR = os.path.join(os.path.dirname(__file__), "..", "IP-FaceDiff", "code", "code")
sys.path.insert(0, os.path.abspath(CODE_DIR))

from tokenflow_utils import sdpa_extended_attention  # noqa: E402


def reference_attention(q, k, v):
    """
    TokenFlow 原実装と同じ手順 (ヘッドごとの bmm と softmax) で注意を計算する．

    Args:
        q (torch.Tensor): 形状 (F, H, S, D)．
        k (torch.Tensor): 形状 (F, H, L, D)．
        v (torch.Tensor): 形状 (F, H, L, D)．

    Returns:
        torch.Tensor: 形状 (F*H, S, D)（フレーム優先の並び）．
    """
    n_frames, h, s, d = q.shape
    scale = d ** -0.5
    outs = [torch.bmm((torch.bmm(q[:, j], k[:, j].transpose(-1, -2)) * scale).softmax(-1), v[:, j]) for j in range(h)]
    out = torch.cat(outs, dim=0)  # (H*F, S, D)：ヘッド優先
    return out.view(h, n_frames, s, d).permute(1, 0, 2, 3).reshape(h * n_frames, s, d)


@pytest.mark.parametrize("n_frames", [1, 3, 5])
def test_sdpa_matches_reference(n_frames):
    """
    ランダムな Q,K,V に対して SDPA 版と原実装の出力が一致することを確認する．

    Args:
        n_frames (int): キーフレーム数．

    Returns:
        None
    """
    torch.manual_seed(0)
    h, s, d = 4, 16, 8
    q_src, k_src, v_src = (torch.randn(n_frames, h, s, d) for _ in range(3))
    q_unc, q_cnd = torch.randn(n_frames, h, s, d), torch.randn(n_frames, h, s, d)
    k_unc, v_unc, k_cnd, v_cnd = (torch.randn(n_frames, h, s * n_frames, d) for _ in range(4))

    outs = sdpa_extended_attention(q_src, k_src, v_src, q_unc, k_unc, v_unc, q_cnd, k_cnd, v_cnd)
    refs = (reference_attention(q_src, k_src, v_src),
            reference_attention(q_unc, k_unc, v_unc),
            reference_attention(q_cnd, k_cnd, v_cnd))
    for out, ref in zip(outs, refs):
        assert out.shape == ref.shape
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)
