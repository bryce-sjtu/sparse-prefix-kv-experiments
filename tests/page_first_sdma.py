"""Small real page-first layout for the CPU copy oracle and Ascend 950."""

from types import SimpleNamespace

import torch

from benchmarks.layer_sdma import make_layer_loader


def check_layer_loader(device, *, index_only=False, through_l2=False):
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
        layer_num=layers,
        prepare_transfer_indices=lambda host, device, backend: (host, device),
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
    hp, dp = tokens(src), tokens(dst)
    if index_only:
        expected.zero_()
    if through_l2:
        from sglang.srt.managers.cache_controller import LayerLoadingEvent
        from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine

        engine = L2TransferEngine("kernel_ascend")
        if not index_only:
            pool.make_host_to_device_layer_loader = lambda: make_layer_loader(
                pool, SimpleNamespace(host_memory_backend=lambda: "none")
            )
            events = LayerLoadingEvent(layers)
            ack = engine.submit_host_to_device(
                [L2Transfer(pool, None, hp, dp)],
                transfer_layer_id_max=layers,
                on_layer_done=events.complete,
                layer_events=events,
            )
            for layer in range(layers):
                events.wait(layer)
                torch.testing.assert_close(d[layer].view(torch.uint8).cpu(), expected[layer])
            ack.finish_event.synchronize()
            if not ack.finish_event.query():
                raise AssertionError("Background H2D did not complete")
            torch.testing.assert_close(di.view(torch.uint8).cpu(), expected_i)
            return

        from sglang.srt.hardware_backend.npu.attention.selective_kv_restore import (
            SelectiveKVRestore,
            restore_selected_main_kv,
        )
        from sglang.srt.mem_cache.selective_kv_staging import SelectiveKVStaging

        entry = SimpleNamespace(host_pool=pool, device_pool=None)
        controller = SimpleNamespace(
            mem_pool_host=SimpleNamespace(anchor_entry=entry),
            l2_transfer_engine=engine,
        )
        released = []
        state = SelectiveKVRestore(
            controller,
            {0: range(2), 2: range(2, 4)},
            0,
            hp,
            dp.to(device),
            lambda: released.append(1),
        )
        pool.selective_main_stream = torch.npu.Stream()
        pool._selective_staging = SelectiveKVStaging(h, d, ps, layers, chunk_size=2)
        pool.submit_main_group = pool._selective_staging.submit_group
        try:
            for layer in range(layers):
                state.wait_for_index(layer)
                if layer in (0, 2):
                    slot = layer // 2
                    if not torch.equal(di[slot].view(torch.uint8).cpu(), expected_i[slot]):
                        raise AssertionError(f"Indexer K bytes differ at layer {layer}")
            if torch.count_nonzero(d.view(torch.uint8).cpu()) or released:
                raise AssertionError("Premature main copy or release")
            batch = SimpleNamespace(selective_kv_restores=[state], extend_seq_lens_cpu=[1])
            selected = torch.tensor([0, 129, 265, 399])
            topk = torch.tensor([[0, 0, 129, 265, 399, -1, len(hp)]], device=device)
            finish = restore_selected_main_kv(0, topk, batch, defer=True)
            finish()
            expected.zero_()
            for layer in range(2):
                state.wait_for_layer(layer)
                expected[layer].view(-1, 656)[dp[selected]] = (
                    h[:, layer].view(torch.uint8).reshape(-1, 656)[hp[selected]]
                )
                torch.testing.assert_close(d[layer].view(torch.uint8).cpu(), expected[layer])
            torch.testing.assert_close(d.view(torch.uint8).cpu(), expected)
        finally:
            state.release()
            pool._selective_staging.close()
        if released != [1]:
            raise AssertionError("Expected a single host release")
        return
    load = make_layer_loader(
        pool, SimpleNamespace(host_memory_backend=lambda: "none"), index_only=index_only
    )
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
