# ty: ignore[invalid-argument-type, invalid-assignment, invalid-type-form]
# ty: ignore[not-iterable, not-subscriptable, unsupported-operator]
"""Warp kernels behind the random streams of seeded states.

A GPU takes about as long to launch a whole kernel as any single torch operation, of
which a draw would need well over a hundred.
"""

import math
from typing import Any

import torch
import warp as wp


_MUL = wp.vec2ul(0xD2511F53, 0xCD9E8D57)
_WEYL = wp.vec2ui(0x9E3779B9, 0xBB67AE85)
_TWO_PI = wp.float64(math.tau)  # wp.PI has single precision


@wp.func
def philox(low: wp.uint64, high: wp.uint64, key: wp.uint64) -> wp.vec4ui:
    """Philox4x32-10 (Salmon et al., SC'11): four random words of a counter and a key."""
    word = wp.uint64(32)
    c0, c1 = wp.uint32(low), wp.uint32(low >> word)
    c2, c3 = wp.uint32(high), wp.uint32(high >> word)
    k0, k1 = wp.uint32(key), wp.uint32(key >> word)
    for _ in range(10):
        p0, p1 = wp.uint64(c0) * _MUL[0], wp.uint64(c2) * _MUL[1]
        c0 = wp.uint32(p1 >> word) ^ c1 ^ k0
        c2 = wp.uint32(p0 >> word) ^ c3 ^ k1
        c1, c3 = wp.uint32(p1), wp.uint32(p0)
        k0, k1 = k0 + _WEYL[0], k1 + _WEYL[1]
    return wp.vec4ui(c0, c1, c2, c3)


@wp.func
def join_words(high: wp.uint32, low: wp.uint32) -> wp.uint64:
    """Both words as one of 64 bits."""
    return (wp.uint64(high) << wp.uint64(32)) | wp.uint64(low)


@wp.func
def to_uniform(high: wp.uint32, low: wp.uint32, n_bits: int) -> wp.float64:
    """Uniform (k + 1/2) 2^-n_bits strictly inside (0, 1) from the top ``n_bits``."""
    top = wp.float64(join_words(high, low) >> wp.uint64(64 - n_bits))
    return (top + wp.float64(0.5)) / wp.float64(wp.uint64(1) << wp.uint64(n_bits))


@wp.kernel(enable_backward=False)
def fill_draws(
    streams: wp.array2d(dtype=wp.int64),
    system_idx: wp.array(dtype=wp.int64),
    starts: wp.array(dtype=wp.int64),
    n_bits: int,
    uniform: wp.bool,
    out: wp.array3d(dtype=wp.float64),
) -> None:
    """Two values per block of a row, whose counters follow its system's position."""
    row, block = wp.tid()
    system = system_idx[row]
    offset = (row - wp.int32(starts[system])) * out.shape[1] + block
    counter = wp.uint64(streams[system, 1] + wp.int64(offset))
    words = philox(counter, wp.uint64(0), wp.uint64(streams[system, 0]))
    first = to_uniform(words[0], words[1], n_bits)
    second = to_uniform(words[2], words[3], n_bits)
    if not uniform:  # Box-Muller, using both outputs
        radius = wp.sqrt(wp.float64(-2.0) * wp.log(first))
        angle = _TWO_PI * second
        first, second = radius * wp.cos(angle), radius * wp.sin(angle)
    out[row, block, 0] = first
    out[row, block, 1] = second


@wp.kernel(enable_backward=False)
def fill_children(
    streams: wp.array2d(dtype=wp.int64), out: wp.array3d(dtype=wp.int64)
) -> None:
    """New keys, with counters at zero."""
    child, parent = wp.tid()
    # draws leave the upper half of the counter at zero
    high = wp.uint64(child) + (wp.uint64(1) << wp.uint64(32))
    counter, key = wp.uint64(streams[parent, 1]), wp.uint64(streams[parent, 0])
    words = philox(counter, high, key)
    out[child, parent, 0] = wp.int64(join_words(words[1], words[0]))
    out[child, parent, 1] = wp.int64(0)


def run_kernel(
    kernel: wp.Kernel, shape: tuple[int, ...], dtype: torch.dtype, *inputs: Any
) -> torch.Tensor:
    """What a kernel fills in, on the CPU for devices without Warp such as MPS."""
    device = inputs[0].device if inputs[0].is_cuda else torch.device("cpu")
    out = torch.empty(shape, dtype=dtype, device=device)
    arrays = [
        wp.from_torch(value.to(device)) if isinstance(value, torch.Tensor) else value
        for value in (*inputs, out)
    ]
    stream = None
    if device.type == "cuda":  # in order with torch's operations
        stream = wp.stream_from_torch(torch.cuda.current_stream(device))
    wp_device = wp.device_from_torch(device)
    wp.launch(kernel, shape[:2], arrays, device=wp_device, stream=stream)
    return out
