"""Small real page-first layout for the CPU copy oracle and Ascend 950."""

from types import SimpleNamespace

import torch

from benchmarks.layer_sdma import make_layer_loader


def check_layer_loader(device):
    on_npu = device == "npu"
    layers, pages, ps = 4, 6, 128
    src, dst = [1, 2, 4, 0], [3, 4, 1, 2]

    def tokens(ids):
        return (torch.tensor(ids)[:, None] * ps + torch.arange(ps)).flatten()

    def component(count, dtype, width):
        shape = (pages, count, ps, 1, width)
        host = torch.empty(shape, dtype=dtype, pin_memory=on_npu)
        host.view(torch.uint8).random_(0, 256)
        target = torch.zeros(
            (count, pages, ps, 1, width * host.element_size()), dtype=torch.uint8, device=device
        ).view(dtype)
        expected = torch.zeros_like(target.view(torch.uint8), device="cpu")
        expected[:, dst] = host.view(torch.uint8)[src].transpose(0, 1)
        return host, target, expected

    h, d, expected = component(layers, torch.float8_e4m3fn, 656)
    hi, di, expected_i = component(2, torch.bfloat16, 128)
    native = SimpleNamespace(k=d, v=torch.empty(0), index_k=di, index_scales=None)
    pool = SimpleNamespace(
        _native_buffers=native,
        pin_memory=True,
        page_size=ps,
        layout="page_first_kv_split",
        k_buffer=h,
        index_k_buffer=hi,
        _npu_layer_bindings={},
    )
    for layer, slot in enumerate((0, None, 1, None)):
        pool._npu_layer_bindings[layer] = dict(
            host_k=h[:, layer : layer + 1],
            device_k=d[layer : layer + 1],
            host_index_k=None if slot is None else hi[:, slot : slot + 1],
            device_index_k=None if slot is None else di[slot : slot + 1],
        )
    load = make_layer_loader(pool, SimpleNamespace(host_memory_backend=lambda: "none"))
    hp, dp = tokens(src), tokens(dst)
    if on_npu:
        compute, stream = torch.npu.current_stream(), torch.npu.Stream()
        stream.wait_stream(compute)
    for layer in range(layers):
        if on_npu:
            with torch.npu.stream(stream):
                load(None, hp, dp, layer, "kernel_ascend")
                ready = stream.record_event()
            compute.wait_event(ready)
        else:
            load(None, hp, dp, layer, "kernel_ascend")
        if not torch.equal(d[layer].view(torch.uint8).cpu(), expected[layer]):
            raise AssertionError(f"Main KV byte mismatch at layer {layer}")
        if layer in (0, 2):
            slot = layer // 2
            if not torch.equal(di[slot].view(torch.uint8).cpu(), expected_i[slot]):
                raise AssertionError(f"Indexer K byte mismatch at layer {layer}")
