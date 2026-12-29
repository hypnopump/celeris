# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Chunked pose reduction against an explicit Fourier sum, including pose indexing.

Run on CPU in CI; CELERIS_DEVICE=cuda also checks the actual GPU GEMMs.
"""
from typing import Any
from types import SimpleNamespace

import pytest
import torch

from celeris import engine, gpu
from celeris.engine import Classifier2D


@pytest.mark.parametrize("evidence,scale,temp", [(False, False, 1.), (True, False, 1.7),
                                                (False, True, 1.3), (True, True, 1.)])
@pytest.mark.parametrize("mc", [2, 13, 1000])
def test_coarse_scores_fourier_oracle(evidence, scale, temp, mc):
    torch.manual_seed(17)
    dev = gpu.default()
    K, R, n, T, b, bh = 5, 4, 3, 3, 8, 5
    refs = torch.randn(b, K * R, bh, dtype=torch.complex64, device=dev)
    q = torch.randn(n, b, bh, dtype=torch.complex64, device=dev)
    tg = torch.tensor([-1.2, 0, 1.2], device=dev)
    ex = torch.exp(-2j * torch.pi * torch.arange(bh, device=dev)[:, None] * tg / b)
    ey = torch.exp(-2j * torch.pi * tg[:, None] * torch.fft.fftfreq(b, device=dev)[None])
    z = (q[..., None] * ex[None, None]).permute(1, 2, 0, 3).reshape(b, bh, n * T)
    d = torch.rand(n, K * R, device=dev) + 1
    prior = torch.rand(K, device=dev).log().repeat_interleave(R)
    c = dict(R=R, T1=T, b_al=b, mc=mc, EyT=ey, logprior=prior, temp=temp, by_evidence=evidence)
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = SimpleNamespace(n_classes=K, particle_scale=scale)
    actual, poses = clf._coarse_scores(c, refs, z, d)

    # Independent direct sum over both Fourier axes: (class*rotation, particle, ty, tx).
    cc = torch.einsum("ymf,nyf,fx,ty->mntx", refs, q, ex, ey).real
    ll = cc.clamp_min(0).square() / d.T[:, :, None, None] if scale else 2 * cc - d.T[:, :, None, None]
    ll = (ll + prior[:, None, None, None]) / temp
    flat = ll.view(K, R, n, T, T).permute(0, 2, 1, 3, 4).reshape(K, n, -1)
    expected, best = flat.max(-1)
    if evidence:
        expected = torch.logsumexp(flat, -1)
    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=2e-5)
    assert torch.equal(poses, best)


@pytest.mark.parametrize("evidence", [False, True])
def test_coarse_scores_ties_and_nonfinite(evidence):
    dev = gpu.default()
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = SimpleNamespace(n_classes=3, particle_scale=False)
    c = dict(R=4, T1=3, b_al=2, mc=5, EyT=torch.ones(3, 2, dtype=torch.complex64, device=dev),
             logprior=torch.zeros(12, device=dev), temp=1., by_evidence=evidence)
    refs = torch.zeros(2, 12, 2, dtype=torch.complex64, device=dev)
    z = torch.ones(2, 2, 6, dtype=torch.complex64, device=dev)
    d = torch.zeros(2, 12, device=dev)
    d[1] = torch.nan
    scores, poses = clf._coarse_scores(c, refs, z, d)
    assert torch.equal(poses[:, 0], torch.zeros(3, dtype=torch.long, device=dev))
    torch.testing.assert_close(scores[:, 0], torch.full((3,), 36., device=dev).log() if evidence
                               else torch.zeros(3, device=dev))
    assert torch.isnan(scores[:, 1]).all()  # caller drops these particles, as in the dense path


def test_average_batch_fits_free_memory():
    """Classifier2D.average's step: the fixed 512 on a CPU, within half the free device memory on a GPU (1.4 GB left
    at bm 320: a few tens of particles, not 512), never under 8."""
    from celeris.engine import AVERAGE_BYTES, average_batch
    assert average_batch(512, 320, None) == 512
    n = average_batch(512, 320, int(1.4e9))
    assert 8 <= n < 512 and n * AVERAGE_BYTES * 320 ** 2 <= 0.5 * 1.4e9, n
    assert average_batch(512, 64, int(20e9)) == 512
    assert average_batch(512, 600, 0) == 8
    assert average_batch(4, 320, int(20e9)) == 4             # (never above the batch asked for)


@pytest.mark.parametrize("b,rotations,n", [(34, 37, 3), (40, 47, 109), (64, 64, 128)])
def test_fused_coarse_scores(monkeypatch: pytest.MonkeyPatch, b: int, rotations: int, n: int) -> None:
    from celeris import splat
    dev = gpu.default()
    arch = gpu.nvidia_arch(dev)
    if not arch or arch[1] < (8, 0) or not splat.enabled(torch.empty(1, device=dev)):
        pytest.skip("requires SM80 or newer and Triton")
    g = torch.Generator().manual_seed(206)
    classes, shifts = 5, 5
    rows = rotations * classes
    refs = torch.randn(b, rows, b // 2 + 1, dtype=torch.complex64, generator=g).to(dev)
    z = torch.randn(b, b // 2 + 1, n * shifts, dtype=torch.complex64, generator=g).to(dev)
    power = torch.rand(n, rows, generator=g).to(dev)
    phase = torch.randn(shifts, b, dtype=torch.complex64, generator=g).to(dev)
    prior = torch.rand(classes, generator=g).repeat_interleave(rotations).to(dev)
    c = dict(R=rotations, T1=shifts, b_al=b, mc=rotations * 2, EyT=phase, logprior=prior, temp=1., by_evidence=False)
    clf = Classifier2D.__new__(Classifier2D)
    clf.p = SimpleNamespace(n_classes=classes, particle_scale=False)
    # All poses tie for the first particle. Two nonfinite rotations
    # must select the earliest NaN in the second particle's first class.
    z[:, :, :shifts] = 0
    power[0] = 0
    power[1, 2:4] = float("nan")
    monkeypatch.setenv("CELERIS_CLASS_SHIFT", "0")
    expected = clf._coarse_scores(c, refs, z, power)
    calls = []
    kernel = splat.class_pose_max

    def record(*args: Any) -> None:
        calls.append(args[2].shape[1])
        kernel(*args)

    monkeypatch.setattr(splat, "class_pose_max", record)
    monkeypatch.setattr(gpu, "kernel_fallback", lambda what, exc: pytest.fail(str(exc)))
    monkeypatch.setenv("CELERIS_CLASS_SHIFT", "1")
    actual = clf._coarse_scores(c, refs, z, power)
    assert calls == [2 * rotations, 2 * rotations, rotations]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("unknown", [False, True])
def test_prior_products_keep_every_allowed_score(unknown: bool) -> None:
    dev = gpu.default()
    b, f, t, k, r, n, tile = 14, 8, 5, 9, 60, 60, 16
    gen = torch.Generator().manual_seed(195)

    def rand(*shape: int) -> torch.Tensor:
        # Small integer inputs also make the exact comparison portable to CPU BLAS.
        return torch.view_as_complex(torch.randint(-3, 4, (*shape, 2), generator=gen).float()).to(dev)

    refs, z, phase = rand(b, k*r, f), rand(b, f, n*t), rand(t, b)
    target = torch.randperm(n, generator=gen).to(dev)
    dist = (torch.arange(r, device=dev) - target[:, None] + 15) % 30 - 15
    lp = (-dist.float().square()).masked_fill(dist.abs() > 1, -torch.inf)
    if unknown:
        lp[5] = 0.
    dst = torch.full((t, k*r, n, t), torch.nan, device=dev)
    stop = engine._prior_products(refs, z, phase, lp, tile, dst)
    assert stop == k*r // tile * tile
    assert torch.isnan(dst[:, stop:]).all()
    expected = (phase @ (refs[:, :stop] @ z).flatten(1)).real.view_as(dst[:, :stop])
    bias = lp.T.repeat(k, 1)[None, :stop, :, None]
    torch.testing.assert_close(dst[:, :stop] + bias, expected + bias, rtol=0, atol=0)


@pytest.mark.parametrize("active", [0, 1, 8, 13, 31, 35])
def test_class_numerator_matches_dense_products(active: int) -> None:
    """Include a full tile, partial packing, dense fallback and untouched tail."""
    dev = gpu.default()
    b, n, t, m, tile = 18, 19, 5, 35, 8
    gen = torch.Generator().manual_seed(195)
    dtype = torch.float16 if gpu.nvidia_arch(dev) else torch.float32
    phase = torch.randn(2*b, t, generator=gen).to(dev, dtype)
    g1, g2 = torch.randn(2, b, n*t, b+2, generator=gen).to(dev, dtype)
    wts = torch.zeros(t, m, n, t)
    rows = torch.randperm(m, generator=gen)[:active]
    wts[:, rows] = torch.rand(t, active, n, t, generator=gen)
    wts = wts.to(dev)
    expected = torch.randn(b, m, b+2, generator=gen).to(dev)
    actual = expected.clone()
    for i in range(0, m, tile):
        block = wts[:, i:i+tile]
        h = (phase @ block.reshape(t, -1).to(dtype)).view(2, b, block.shape[1], n*t)
        expected[:, i:i+tile] += (torch.bmm(h[0], g1) + torch.bmm(h[1], g2)).float() / 17.
    engine._class_numerator(actual, wts, wts.sum((0, 3)), phase, g1, g2, tile, 17., compact=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("b,r,width,k", [(34, 37, 9, 5), (40, 47, 9, 8), (48, 19, 5, 3)])
def test_fine_spectra_match_pairwise_search(b: int, r: int, width: int, k: int) -> None:
    """Compare sampled class-angle pairs, including repeated and out-of-order selections."""
    dev = gpu.default()
    gen = torch.Generator().manual_seed(262)
    up = torch.randn(k, 2*b, 2*b, generator=gen).to(dev)
    mask = (torch.rand(b, b//2+1, generator=gen) > 0.2).float().to(dev)
    psi = torch.arange(r, device=dev) * (360. / r)
    offsets = torch.linspace(-360. / r, 360. / r, width, device=dev)
    grid, _ = engine._fine_rotation_grids(psi, offsets, b, b)
    table = engine._fine_spectra(up, grid, mask)
    for count in (1, 37, 128):
        classes = torch.randint(k, (count,), generator=gen).to(dev)
        coarse = torch.randint(r, (count,), generator=gen).to(dev)
        imgs = torch.nn.functional.grid_sample(up[classes, None], grid[coarse], align_corners=False)
        pairwise = torch.fft.rfft2(imgs.reshape(count, width, b, b), norm="forward") * mask
        torch.testing.assert_close(table[classes, coarse], pairwise, rtol=0, atol=0)
