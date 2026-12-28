# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The filament prior may eliminate work only where the score is already masked."""
import pytest
import torch

from celeris import engine, gpu


@pytest.mark.parametrize("unknown", [False, True])
def test_prior_products_keep_every_allowed_score(unknown):
    dev = gpu.default()
    b, f, t, k, r, n, tile = 14, 8, 5, 9, 60, 60, 16
    gen = torch.Generator().manual_seed(195)

    def rand(*shape):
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


def test_prior_tiles_reject_dense_or_uneven_groups():
    assert engine._prior_tiles(torch.zeros(60, 60), 9, 16) == (0, [])
    assert engine._prior_tiles(torch.full((61, 60), -torch.inf), 9, 16) == (0, [])


@pytest.mark.parametrize("active", [0, 1, 8, 13, 31, 35])
def test_class_numerator_matches_dense_products(active):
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


@pytest.mark.parametrize("split", [False, True])
def test_half_references_released_before_replacement(split):
    """Exercise the shared and independent likelihood passes without loading a stack."""
    import weakref
    from types import SimpleNamespace

    dev = gpu.default()
    worker = SimpleNamespace(dev=dev, devs=[dev], p=SimpleNamespace(n_classes=1),
                             _half=lambda rows: rows % 2, _read_ahead=lambda *args: None)
    ctx = dict(b=2, b_al=2, M=1, likelihood_only=True,
               refs=torch.tensor(3, device=dev), r2w=torch.tensor(9, device=dev))
    first = [weakref.ref(ctx[key]) for key in ("refs", "r2w")]
    seen = []

    def second(h):
        assert h == 1 and all(ref() is None for ref in first)
        return torch.tensor(4, device=dev), torch.tensor(16, device=dev)

    def check(device, c, idx, acc):
        seen.append((idx.tolist(), c.get("hset", 0), c["refs"].item(), c["r2w"].item()))

    worker._batch = check
    engine.Classifier2D._run_pass(worker, torch.arange(4), ctx, 2, None, second if split else None)
    assert seen == [([0, 2], 0, 3, 9), (([1, 3], 1, 4, 16) if split else ([1, 3], 0, 3, 9))]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_class_numerator_zero_in_product_dtype(dtype, monkeypatch):
    """Cover zero, tie-to-even at zero, the next weight, and a dense tail."""
    dev = gpu.default()
    if dtype == torch.float16 and not gpu.nvidia_arch(dev):
        pytest.skip("the CPU M-step uses float32")
    t, n, b, tile = 5, 16, 16, 8
    m = 4 * tile + 1
    wts = torch.zeros(t, m, n, t, device=dev)
    wts[0, 1:-1, 0, 0] = 2.**-25
    wts[0, 2, 0, 0] += 2.**-47
    wts[1, 9, 0, 0] = 2.**-24
    wts[0, -1, 0, 0] = 1.
    marg = wts.sum((0, 3))
    saved = marg.clone()
    phase = torch.ones(2*b, t, dtype=dtype, device=dev)
    g = torch.full((b, n*t, b+2), 16., dtype=dtype, device=dev)
    expected = torch.zeros(b, m, b+2, device=dev)
    actual = torch.zeros_like(expected)
    engine._class_numerator(expected, wts, marg, phase, g, g, tile, 1., compact=False)
    calls = []
    original = torch.bmm

    def count(a, b):
        calls.append(a.shape[1])
        return original(a, b)

    monkeypatch.setattr(torch, "bmm", count)
    engine._class_numerator(actual, wts, marg, phase, g, g, tile, 1., compact=True)
    assert calls == [tile, tile] * (1 if dtype == torch.float16 else 4) + [1, 1]
    assert torch.equal(actual, expected)
    assert torch.equal(marg, saved)
    assert actual[0, 2, 0] > 0
    assert (actual[0, 1, 0] == 0).item() == (dtype == torch.float16)


@pytest.mark.parametrize("b,r,width,k", [(34, 37, 9, 5), (40, 47, 9, 8), (48, 19, 5, 3)])
def test_fine_spectra_match_pairwise_search(b, r, width, k):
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
