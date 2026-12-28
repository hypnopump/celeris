# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Map staging must preserve the source bits and ordinary CPU view semantics."""
import pytest
import torch

from celeris import gpu


def test_cpu_volume_preserves_storage_and_layout():
    x = torch.randn(8, 9, 10).transpose(0, 1)
    assert gpu.host_volume(x) is x
    dest = gpu.host_buffer(x.shape, x.dtype, x.device)
    assert dest.device.type == "cpu"
    assert torch.equal(dest.copy_(x), x)
    assert dest.data_ptr() != x.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.device(gpu.default()).type != "cuda", reason="CUDA transfer")
@pytest.mark.parametrize("dtype,shape", [(torch.float32, (3072, 4096)), (torch.float32, (256, 256, 512)),
                                         (torch.float16, (256, 256, 512))])
def test_large_cuda_volume_bits(dtype, shape):
    # Include signed zeros, subnormals and NaN payloads in the copied data.
    x = torch.empty(shape, device="cuda", dtype=dtype)
    bits = x.view(torch.int16).flatten()
    bits.view(-1, 65536).copy_(torch.arange(-32768, 32768, device="cuda").short())
    before = x.cpu().view(torch.int16)
    result = gpu.host_volume(x)
    assert not result.is_pinned()
    assert torch.equal(result.view(torch.int16), before)
    assert torch.equal(x.view(torch.int16).cpu(), before)
    if x.ndim == 2:
        crop = x[:, 11:-23]
        staged = gpu.host_volume(crop)
        assert staged.is_contiguous()
        assert torch.equal(staged.view(torch.int16), before[:, 22:-46])
    view = x.transpose(0, -1)
    copied = gpu.host_volume(view)
    assert copied.stride() == view.stride()
    assert torch.equal(copied.transpose(0, -1).view(torch.int16), before)
