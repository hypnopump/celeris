# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""classviews.match: class images made as projections of a map at known views (turned in plane, shifted, noisy) are
matched back to those views; density_at reads a refinement's view density relative to uniform."""
import pytest
import numpy as np
import torch

from celeris import abinitio as ab, classviews as cv, gpu


def _blob_map(b=32, seed=2):
    g = np.random.default_rng(seed)
    c = np.arange(b) - b // 2
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    v = np.zeros((b, b, b), np.float32)
    for _ in range(12):                                         # an asymmetric cluster of small blobs
        p = g.uniform(-7, 7, 3)
        v += np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * g.uniform(1.0, 1.6) ** 2))
    return v


def test_known_views_recovered():
    dev = gpu.default()
    b, apix = 32, 4.0
    v = _blob_map(b)
    V = ab.Volume(b, dev)
    V.set_real(torch.as_tensor(v, device=dev))
    rot = torch.tensor([10.0, 120.0, 250.0, 40.0])
    tilt = torch.tensor([20.0, 90.0, 60.0, 150.0])
    psi = torch.tensor([30.0, -70.0, 100.0, 0.0])
    A = ab.euler_to_matrix(rot, tilt, psi).to(dev)
    img = torch.fft.irfft2(V.project(A), s=(b, b), norm="forward").cpu().numpy()
    img = np.roll(img, (1, -2), axis=(1, 2)) + 0.05 * img.std() * np.random.default_rng(0).normal(size=img.shape)
    m = cv.match(v, apix, img, apix, step_deg=4.0, psi_step_deg=5.0, lowpass_a=9.0)
    r_, t_ = np.radians(rot.numpy()), np.radians(tilt.numpy())
    true = np.stack([np.sin(t_) * np.cos(r_), np.sin(t_) * np.sin(r_), np.cos(t_)], 1)
    ang = np.degrees(np.arccos(np.clip((m["direction"] * true).sum(1), -1, 1)))
    assert (m["cc"] > 0.9).all(), m["cc"]
    assert (ang < 10.0).all(), ang


def test_density_relative_to_uniform():
    g = torch.Generator().manual_seed(0)
    q = torch.randn(40000, 4, generator=g)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    A = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    r, t, _ = (a.numpy() for a in ab.matrix_to_euler(A))
    d = np.array([[0, 0, 1.0], [1.0, 0, 0]])
    dens = cv.density_at(d, r, t, "C1")
    assert np.all(np.abs(dens - 1.0) < 0.3), dens              # uniform poses: ~1 everywhere
    top = t < 15
    dens2 = cv.density_at(d, r[top], t[top], "C1")
    assert dens2[0] > 5 and dens2[1] < 0.05, dens2             # only top views: full at the pole, empty at the side


def test_shift_window_matches_fftshift() -> None:
    dev = gpu.default()
    for b in (15, 16):
        cc = torch.arange(3 * b * b, device=dev).view(3, b, b)
        for radius in (0, 4, b // 2, b // 2 + 1):
            window = slice(b // 2 - radius, b // 2 + radius + 1)
            expected = torch.fft.fftshift(cc, dim=(-2, -1))[:, window, window]
            indices = cv._shift_indices(b, radius, dev)
            assert torch.equal(cc.flatten(1).index_select(1, indices), expected.flatten(1))


def test_shift_screen_retains_close_fft_winners(monkeypatch: pytest.MonkeyPatch) -> None:
    from celeris import engine

    dev = torch.device(gpu.default())
    monkeypatch.setattr(gpu, "nvidia_arch", lambda d: ("test", (9, 0), []))
    monkeypatch.setattr(engine, "gpu_free", lambda d: 2 << 30)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    gen = torch.Generator().manual_seed(101)
    P = torch.randn(512, 128, 128, generator=gen).to(dev)
    P /= P.norm(dim=(-1, -2), keepdim=True)
    P[2] = 0.99999 * P[1]
    P[3] = P[1]
    C = torch.stack([P[1].roll((4, -4), (0, 1)), P[7].roll((-3, 2), (0, 1))])
    screen = cv._shift_screen(P, C, 4)
    shifts = cv._shift_indices(128, 4, dev)
    PF = torch.fft.rfft2(P)
    got = cv._screened_scores(screen, PF, C, shifts, C.new_full((2,), -2.0))
    assert torch.isfinite(got[0, 1:4]).all()
    assert torch.isneginf(got[0, 7])
    exact = torch.stack([torch.fft.irfft2(PF * r.conj()).flatten(1).index_select(1, shifts).amax(1)
                         for r in torch.fft.rfft2(C)])
    assert torch.equal(got.argmax(1), exact.argmax(1))
    torch.testing.assert_close(got.amax(1), exact.amax(1), atol=3e-7, rtol=0)
    assert cv._screened_scores(screen, PF, torch.zeros_like(C), shifts, C.new_full((2,), -2.0)) is None
    assert torch.isneginf(cv._screened_scores(screen, PF, C, shifts, C.new_full((2,), 1.5))).all()
