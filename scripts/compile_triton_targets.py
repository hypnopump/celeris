# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Compile representative Celeris Triton signatures without executing or loading the CUDA kernels."""
from collections.abc import Iterator
import argparse
import json
from pathlib import Path
import sys

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from celeris import splat  # noqa: E402


def signatures() -> Iterator[tuple[str, str, dict, dict]]:
    """Runtime types followed by the same constants and compiler options as splat.py."""
    for lifted in (False, True):
        for channels in (3, 4):
            yield "insert", "*fp32 " * 8 + "i32 i32 i32 i32 fp32", dict(HAS_KZ=lifted, NCH=channels, BLOCK=256), {}
    grid = "i32 i32 i32 fp32 i32 i32 i32 i32 i32"
    yield "project", "*fp32 " * 6 + grid, dict(BLOCK=256), {}
    score = "*fp32 " * 4 + "*i64 " + "*fp32 " * 9
    yield "score", score + grid, dict(order_ptr=None, BLOCK=128), {}
    yield "score", score + "*i32 " + grid, dict(BLOCK=128), {}
    moments = "*fp32 " * 7 + "*i64 " + "*fp32 " * 3 + grid
    yield "moments", moments, dict(SH=25, BJ=4, BF=64), dict(num_warps=4)
    yield "read_spectra", "*fp32 *i64 *i64 *fp32 i32 i32 i32 i32 fp32", dict(scales=None, shells=None, BLOCK=256), {}
    for shifts in (5, 7, 9):
        constants = dict(T=shifts, Q=1 << (shifts - 1).bit_length(), BLOCK=128)
        yield "class_shift", "*fp32 " * 5 + "i32 " * 5, constants, {}
        yield "class_pose", "*fp32 " * 4 + "*i64 i32 i32 i32 i32", dict(T=shifts, BLOCK=2048), dict(enable_fp_fusion=False)
    yield "ctf", "*fp32 " * 9 + "fp32 fp32 i32", dict(INTACT=False, BLOCK=256), dict(enable_fp_fusion=False)


def compile_target(sm: int) -> Iterator:
    splat._build()
    target = GPUTarget("cuda", sm, 32)
    for name, types, constants, options in signatures():
        fn = splat._K[name]
        args = [key for key in fn.arg_names if key not in constants]
        params = dict(zip(args, types.split(), strict=True))
        signature = {k: "constexpr" if k in constants else params[k] for k in fn.arg_names}
        src = ASTSource(fn, signature=signature, constexprs=constants)
        kernel = triton.compile(src, target=target, options=options)
        arch = next(line.split()[1] for line in kernel.asm["ptx"].splitlines() if line.startswith(".target "))
        if arch.rstrip("af") != f"sm_{sm}" or not kernel.asm["cubin"].startswith(b"\x7fELF"):
            raise ValueError(f"Invalid output for {name} on {sm}")
        yield dict(kernel=name, target=arch, signature=types, constants=constants, options=options,
                   cubin_bytes=len(kernel.asm["cubin"]), shared_bytes=kernel.metadata.shared)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sm", type=int, nargs="+", default=[80, 89, 90, 100])
    args = parser.parse_args()
    outputs = {sm: list(compile_target(sm)) for sm in args.sm}
    print(json.dumps(dict(triton=triton.__version__, targets=outputs), indent=2))


if __name__ == "__main__":
    main()
