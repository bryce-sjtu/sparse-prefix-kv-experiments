"""Per-layer H2D adapter for the pinned, page-first MLA baseline."""

import ctypes
from functools import lru_cache
from itertools import pairwise

import numpy as np


def page_runs(host_indices, device_indices, page_size, host_pages, device_pages):
    """Coalesce consecutive *pairs*. Never reorder the tokens inside a page."""

    def pages(indices, capacity):
        values = indices.numpy().reshape(-1, page_size)
        starts = values[:, 0]
        if (
            not len(starts)
            or starts.min() < 0
            or starts.max() >= capacity * page_size
            or (starts % page_size).any()
            or not np.array_equal(values, starts[:, None] + np.arange(page_size))
        ):
            raise ValueError("SDMA requires in-bounds, aligned physical pages")
        return starts // page_size

    src = pages(host_indices, host_pages)
    dst = pages(device_indices, device_pages)
    if len(src) != len(dst) or len(np.unique(dst)) != len(dst):
        raise ValueError("SDMA requires one source per destination page")
    changes = (np.diff(src) != 1) | (np.diff(dst) != 1)
    boundaries = [0, *(np.flatnonzero(changes) + 1).tolist(), len(src)]
    return tuple((int(src[i]), int(dst[i]), j - i) for i, j in pairwise(boundaries))


@lru_cache(maxsize=1)
def memcpy2d_async():
    # Runtime SDMA only. Never register or map the host pool for AIV access.
    copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy2dAsync
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    copy.argtypes = [ptr, size, ptr, size, size, size, ctypes.c_int, ptr]
    copy.restype = ctypes.c_int
    return copy


def copy_runs(host, device, runs, stream):
    # Upstream's narrow views already select the correct physical layer/slot.
    # One 2D row = one page of that layer, height = consecutive page pairs.
    if (
        host.ndim != 5
        or device.ndim != 5
        or host.shape[1] != 1
        or device.shape[0] != 1
        or host.shape[2:] != device.shape[2:]
        or host.dtype != device.dtype
        or not host[0].is_contiguous()
        or not device.is_contiguous()
    ):
        raise ValueError("Expected page-first host and layer-first device views")
    width = host[0].nbytes
    pitch = host.stride(0) * host.element_size()
    src, dst = host.data_ptr(), device.data_ptr()
    copy = memcpy2d_async()
    for hp, dp, count in runs:
        status = copy(
            dst + dp * width,
            width,
            src + hp * pitch,
            pitch,
            width,
            count,
            1,  # ACL_MEMCPY_HOST_TO_DEVICE
            stream,
        )
        if status:
            raise RuntimeError(f"aclrtMemcpy2dAsync failed ({status}), pages={count}")


def make_layer_loader(pool, sdma, *, index_only=False):
    """Use the same layer views and paired page runs for full and index-only L2."""
    import torch

    native = pool._native_buffers
    if (
        sdma.host_memory_backend() != "none"
        or not pool.pin_memory
        or pool.layout != "page_first_kv_split"
        or native.v.numel()
        or native.index_scales is not None
        or native.index_k.dtype != torch.bfloat16
        or native.index_k.shape[2] != pool.page_size
    ):
        raise ValueError("Run SDMA requires packed MLA, pinned pages and BF16 Indexer K")
    runs = None

    def load(device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft=False):
        nonlocal runs
        if is_draft or io_backend != "kernel_ascend":
            raise ValueError("Only target MLA layers are supported")
        if runs is None:
            runs = page_runs(
                host_indices,
                device_indices,
                pool.page_size,
                min(pool.k_buffer.shape[0], pool.index_k_buffer.shape[0]),
                min(native.k.shape[1], native.index_k.shape[1]),
            )
        binding = pool._npu_layer_bindings[layer_id]
        # Fetch the actual current L2 stream, not the default stream. The
        # caller records this layer's completion event on it after we return.
        stream = torch.npu.current_stream().npu_stream
        stream = int(stream() if callable(stream) else stream)
        if not stream:
            raise RuntimeError("Missing HiCache H2D stream")
        if not index_only:
            copy_runs(binding["host_k"], binding["device_k"], runs, stream)
        if binding["device_index_k"] is not None:
            copy_runs(binding["host_index_k"], binding["device_index_k"], runs, stream)

    return load


def layer_indices(tokens, page_size, layers, slot):
    # [page, layer, token] -> [page * layers + slot, 0, token].
    # Compute only one displacement per page, preserving every token offset.
    pages = tokens.reshape(-1, page_size)
    shift = (pages[:, :1] // page_size * (layers - 1) + slot) * page_size
    return (pages + shift).reshape(-1)


def _page_view(host):
    # Slicing host[:, layer] would have a non-contiguous inter-page stride.
    return host.view(-1, 1, *host.shape[2:])


def transfer_layer(pool, host_indices, device_indices, layer_id, direction, sdma):
    """Queue this layer's components on the current L2 stream before its event."""
    native = pool._native_buffers
    ps = pool.page_size
    if (
        sdma.host_memory_backend() != "none"
        or not pool.pin_memory
        or pool.layout != "page_first_kv_split"
        or native.v.numel()
        or native.index_k.shape[2] != ps
        or host_indices.device.type != "cpu"
        or device_indices.device.type != "cpu"
    ):
        raise ValueError("Layer SDMA requires pinned packed MLA pages and CPU indices")

    binding = pool._npu_layer_bindings[layer_id]

    def copy(host, device, slot, scales=None, host_scales=None):
        sdma.transfer_kv_dim_exchange(
            device_indices=device_indices,
            host_indices=layer_indices(host_indices, ps, host.shape[1], slot),
            device_k=device,
            host_k=_page_view(host),
            device_v=native.v,
            host_v=pool.v_buffer,
            device_index_k_scale=sdma._scale_view(scales),
            host_index_k_scale=_page_view(sdma._scale_view(host_scales))
            if host_scales is not None
            else None,
            page_size=ps,
            direction=direction,
            impl="aclrt",
        )

    copy(pool.k_buffer, binding["device_k"], pool._host_layer_by_controller[layer_id])
    if binding["device_index_k"] is not None:
        # A compact IndexShare pool has a different page stride and layer map.
        copy(
            pool.index_k_buffer,
            binding["device_index_k"],
            native.index_layer_indices.index(layer_id),
            binding["device_index_k_scale"],
            pool.index_k_scale_buffer,
        )
