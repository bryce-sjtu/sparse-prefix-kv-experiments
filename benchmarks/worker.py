"""One isolated Engine per arm. The controller is never imported by SGLang."""

import json
import os
import sys
import time
import uuid
from pathlib import Path


def write(path, payload):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def require_pinned_host():
    if os.environ.get("SGLANG_HICACHE_HOST_MEM_BACKEND") != "none":
        raise RuntimeError("The SDMA comparison requires SGLANG_HICACHE_HOST_MEM_BACKEND=none")


def scheduler_entry(server_args, port_args, gpu_id, tp_rank, *args, **kwargs):
    # Executed in each of the scheduler processes, before Engine init.
    require_pinned_host()
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from sglang.srt.mem_cache.l2_transfer import L2TransferEngine
    from sglang.srt.mem_cache.pool_host import mla, mla_sdma

    job = Path(os.environ["AB_JOB"])
    arm = os.environ["AB_ARM"]
    layered_index = json.loads((job / "plan.json").read_text()).get("index_h2d") == "per_layer_2d"
    pending = []
    calls = []
    group_spans = []
    layer_waits = []
    index_waits = []
    queries = []
    submit = L2TransferEngine.submit_host_to_device
    flush = Scheduler.flush_cache
    prefix_len = Req._compute_max_prefix_len
    sdma = []
    layer_copies = []
    run_info = {}
    submit_us = []
    background = []
    group_leads = []
    sparse_chunks = []
    exchange = mla_sdma.transfer_kv_dim_exchange

    def observed_exchange(**kw):
        if kw["impl"] != "aclrt":
            raise RuntimeError("Expected legacy SDMA")
        if arm == "main" and kw["direction"].name == "H2D":
            if kw["device_k"].shape[0] != 1 or kw["host_k"].shape[1] != 1:
                raise RuntimeError("Baseline H2D must load exactly one layer")
        exchange(**kw)
        sdma.append(kw["direction"].name)

    def reject_mapped_transfer(*args, **kwargs):
        raise RuntimeError("Mapped-host transfers are disabled in the SDMA comparison")

    mla_sdma.transfer_kv_dim_exchange = observed_exchange
    mla.transfer_kv_all_layer_kv_split_lf_pf = reject_mapped_transfer
    mla.transfer_kv_per_layer_kv_split_pf_lf = reject_mapped_transfer
    mla.transfer_kv_all_layer_kv_split = reject_mapped_transfer
    mla.transfer_kv_per_layer_kv_split = reject_mapped_transfer

    def capped_prefix(self, input_len):
        n = prefix_len(self, input_len)
        # Repeated replays can otherwise hit pages of the previous suffix.
        if self.rid and self.rid.startswith("replay-"):
            n = min(n, int(self.rid.split("-", 2)[1]))
        return n

    def observed(self, transfers, **kw):
        record = kw.get("on_layer_done")
        if record is not None:
            start = len(sdma)

            def on_layer_done(layer):
                nonlocal start
                record(layer)
                if layer == 0 and run_info:
                    run_info["first_layer_submit_us"] = (time.perf_counter_ns() - start_ns) / 1000
                layer_copies.append([layer, sdma[start:].count("H2D")])
                start = len(sdma)

            kw["on_layer_done"] = on_layer_done
        start_ns = time.perf_counter_ns()
        done = submit(self, transfers, **kw)
        elapsed_us = (time.perf_counter_ns() - start_ns) / 1000
        if kw.get("layer_events") is not None:
            background.append((done.finish_event, elapsed_us))
        else:
            submit_us.append(elapsed_us)
        calls.append(
            (
                kw["transfer_layer_id_max"],
                kw.get("on_layer_done") is not None,
                self._h2d_on_current_stream,
            )
        )
        return done

    if arm == "main" or layered_index:
        from sglang.srt.managers.cache_controller import LayerLoadingEvent
        from sglang.srt.mem_cache.pool_host import layer_sdma

        copy_runs = layer_sdma.copy_runs

        def observed_runs(host, device, runs, stream):
            copy_runs(host, device, runs, stream)
            if not run_info:
                run_info.update(pages=sum(n for _, _, n in runs), segments=len(runs), calls=0)
            run_info["calls"] += len(runs)
            sdma.append("H2D")

        layer_sdma.copy_runs = observed_runs

        wait_layer = LayerLoadingEvent.wait

        def observed_layer_wait(self, layer_index):
            wait_layer(self, layer_index)
            if layer_index == 0 and getattr(self, "pending", None) is not None:
                if self.pending.first_wait_ns is None:
                    self.pending.first_wait_ns = time.perf_counter_ns()
            # Indexer and attention can both wait on the same event.
            waits = layer_waits if arm == "main" else index_waits
            if not waits or waits[-1] != layer_index:
                waits.append(layer_index)

        LayerLoadingEvent.wait = observed_layer_wait
    if arm == "dev":
        from sglang.srt.hardware_backend.npu.attention.selective_kv_restore import (
            SelectiveKVRestore,
        )
        from sglang.srt.hardware_backend.npu.modules import (
            deepseek_v2_attention_mla_npu as attention,
        )
        from sglang.srt.mem_cache.selective_kv_staging import (
            GroupTransfer,
            SelectiveKVStaging,
        )

        restore = attention.restore_selected_main_kv

        def observed_restore(layer_id, topk, forward_batch, **kwargs):
            local = bool(getattr(forward_batch, "npu_indexer_topk_is_local", False))
            lengths = (
                forward_batch.npu_dsa_token_shard_plan.query_lens
                if local
                else forward_batch.extend_seq_lens_cpu
            )
            queries.append([layer_id, local, sum(lengths)])
            return restore(layer_id, topk, forward_batch, **kwargs)

        attention.restore_selected_main_kv = observed_restore

        # Record only CPU metadata. No additional device synchronization.
        submit_group = SelectiveKVStaging.submit_group
        wait = GroupTransfer.wait
        record_group = GroupTransfer.record

        def observed_record(self, layer):
            if layer == self.layers[-1]:
                self.tail_record_ns = time.perf_counter_ns()
            record_group(self, layer)

        def observed_group(self, *args, **kwargs):
            group = submit_group(self, *args, **kwargs)
            group_spans.append([group.layers.start, group.layers.stop])
            sparse_chunks.append([self.chunk_size, len(args[0]), len(group.layers)])
            return group

        def observed_wait(self, layer):
            event = wait(self, layer)
            if len(self.layers) > 1:
                if layer == self.layers[0]:
                    self.first_wait_ns = time.perf_counter_ns()
                elif layer == self.layers[-1]:
                    group_leads.append((self.tail_record_ns - self.first_wait_ns) / 1000)
            layer_waits.append(layer)
            return event

        SelectiveKVStaging.submit_group = observed_group
        GroupTransfer.record = observed_record
        GroupTransfer.wait = observed_wait
        release = SelectiveKVRestore.release

        def observed_release(self):
            active = self._release_host is not None
            release(self)
            if active:
                # Retain CPU masks only. Count rows after the end of timing.
                pending.append(
                    (
                        len(self.host_rows),
                        len(self.groups),
                        self._loaded_offsets,
                        self._main_ready is not None,
                        self._bytes_copied,
                    )
                )

        SelectiveKVRestore.release = observed_release

    def control(self, *a, **kw):
        marker = job / "control.json"
        if not marker.is_file():
            return flush(self, *a, **kw)
        cmd = json.loads(marker.read_text())
        if cmd["op"] == "reset":
            run_info.clear()
            submit_us.clear()
            background.clear()
            group_leads.clear()
            sparse_chunks.clear()
            sdma.clear()
            layer_copies.clear()
            pending.clear()
            calls.clear()
            group_spans.clear()
            layer_waits.clear()
            index_waits.clear()
            queries.clear()
            return flush(self, *a, **kw)
        # The deferred flush wrapper waits for is_fully_idle on all TP ranks.
        # Keep Host pages intact. Only the isolated engine's device KV is evicted.
        if not self.is_fully_idle():
            return False
        tree = self.tree_cache
        pool = tree.cache_controller.mem_pool_host.anchor_entry.host_pool
        # Read the worker's timing after the timed request, never in forward.
        dispatch_us, lead_us = [], []
        for task, elapsed_us in background:
            task.job.result()
            if task.worker == task.caller or task.first_wait_ns is None:
                raise RuntimeError("Missing background submission or first-layer wait")
            dispatch_us.append(elapsed_us)
            submit_us.append((task.end_ns - task.start_ns) / 1000)
            lead_us.append((task.last_record_ns - task.first_wait_ns) / 1000)
        n = int(tree.full_evictable_size())
        evicted = tree.evict(EvictParams(num_tokens=n)).num_tokens_evicted if n else 0
        stats = dict(
            seq=cmd["seq"],
            rank=tp_rank,
            evicted=int(evicted),
            host_backend=os.environ["SGLANG_HICACHE_HOST_MEM_BACKEND"],
            remaining=int(tree.full_evictable_size()) + int(tree.full_protected_size()),
            layers=pool.layer_num,
            index_dtype=str(pool.index_k_buffer.dtype),
            index_shape=list(pool.index_k_buffer.shape),
            index_scale_dtype=(
                str(pool.index_k_scale_buffer.dtype)
                if pool.index_k_scale_buffer is not None
                else None
            ),
            queries=queries,
            main_dtype=str(pool.k_buffer.dtype),
            main_shape=list(pool.k_buffer.shape),
            layout=pool.layout,
            io=pool.io_backend,
            selective=getattr(tree, "selective_restore_groups", None) is not None,
            h2d=calls,
            h2d_submit_us=submit_us,
            h2d_dispatch_us=dispatch_us,
            h2d_layer0_lead_us=lead_us,
            group_lead_us=group_leads,
            page_runs=run_info,
            staging_groups=sparse_chunks,
            sdma=sdma,
            index_layers=list(pool._native_buffers.index_layer_indices),
            layer_copies=layer_copies,
            group_spans=group_spans,
            layer_waits=layer_waits,
            index_waits=index_waits,
            restores=[
                dict(
                    history=h,
                    groups=g,
                    full=bulk,
                    reported_copy_bytes=b,
                    selected={k: int(mask.sum()) for k, mask in masks.items()},
                )
                for h, g, masks, bulk, b in pending
            ],
        )
        write(job / f"rank-{tp_rank}.json", stats)
        run_info.clear()
        submit_us.clear()
        background.clear()
        group_leads.clear()
        sparse_chunks.clear()
        sdma.clear()
        layer_copies.clear()
        calls.clear()
        group_spans.clear()
        layer_waits.clear()
        index_waits.clear()
        queries.clear()
        pending.clear()
        return True

    Req._compute_max_prefix_len = capped_prefix
    L2TransferEngine.submit_host_to_device = observed
    Scheduler.flush_cache = control
    return run_scheduler_process(server_args, port_args, gpu_id, tp_rank, *args, **kwargs)


def control(engine, job, op, tp):
    seq = uuid.uuid4().hex
    marker = job / "control.json"
    write(marker, {"op": op, "seq": seq})
    response = engine.loop.run_until_complete(engine.tokenizer_manager.flush_cache(timeout_s=180))
    if not response.success:
        raise RuntimeError(f"Cache control {op} failed: {response}")
    if op == "reset":
        marker.unlink()
        return
    files = [job / f"rank-{i}.json" for i in range(tp)]
    deadline = time.monotonic() + 30
    while True:
        ranks = [json.loads(p.read_text()) for p in files if p.exists()]
        if len(ranks) == tp and all(r["seq"] == seq for r in ranks):
            marker.unlink()
            if any(r["remaining"] for r in ranks):
                raise RuntimeError("Device cache still has resident rows after eviction")
            return ranks
        if time.monotonic() >= deadline:
            raise RuntimeError("Missing TP evidence after cache control")
        time.sleep(0.05)


def validate(arm, case, rid, reply, ranks, plan):
    meta = reply["meta_info"]
    cache = meta.get("cached_tokens_details") or {}
    h = case["history"]
    token_id = reply.get("output_ids")
    if (
        meta.get("id") != rid
        or meta.get("completion_tokens") != 1
        or not isinstance(token_id, list)
        or len(token_id) != 1
        or "abort" in str(meta.get("finish_reason", "")).lower()
    ):
        raise RuntimeError(f"Unexpected one-token response: {meta}")
    check_path(arm, case, cache, ranks, plan, meta.get("cached_tokens", h))
    return token_id[0], cache


def check_path(arm, case, cache, ranks, plan, total):
    cfg, target = plan["profile"], plan["target"]
    tp = cfg["tp"]
    index_dtype = "torch.bfloat16" if plan["indexer"] == "bf16" else cfg["index_dtype"]
    h = case["history"]
    if cache.get("host") != h or cache.get("device") != 0 or cache.get("storage", 0) or total != h:
        raise RuntimeError(f"Expected {h} Host and 0 device hits, got {cache}")
    if {r["rank"] for r in ranks} != set(range(tp)) or len(ranks) != tp:
        raise RuntimeError(f"Incomplete TP{tp} report")
    for r in ranks:
        if (
            r["remaining"]
            or r["layout"] != "page_first_kv_split"
            or r["io"] != "kernel_ascend"
            or r["host_backend"] != "none"
            or r["selective"] != (arm == "dev")
            or r["main_dtype"] != cfg["main_dtype"]
            or r["index_dtype"] != index_dtype
            or (target == "910" and r["index_scale_dtype"] != "torch.float16")
        ):
            raise RuntimeError(f"Unexpected pool configuration: {r}")
        layered_index = plan.get("index_h2d") == "per_layer_2d"
        if plan.get("background_h2d") and any(
            len(r.get(key, [])) != 1
            for key in ("h2d_dispatch_us", "h2d_submit_us", "h2d_layer0_lead_us")
        ):
            raise RuntimeError("Expected one background L2 submission and a first-layer wait")
        if arm == "main" or layered_index:
            layers = list(range(r["layers"]))
            index_layers = set(r["index_layers"])
            main_copy = int(arm == "main")
            copies = main_copy * len(layers) + len(index_layers)
            if layered_index or plan.get("main_h2d") == "memcpy2d_async":
                runs = r["page_runs"]
                if (
                    not runs
                    or runs["pages"] * r["main_shape"][2] != h
                    or not 1 <= runs["segments"] <= runs["pages"]
                    or runs["calls"] != runs["segments"] * copies
                ):
                    raise RuntimeError(f"Incorrect per-layer 2D SDMA coverage: {runs}")
            if (
                len(layers) <= 1
                or r["h2d"] != [[len(layers), True, False]]
                or (arm == "main" and r["restores"])
                or not index_layers.issubset(layers)
                or len(index_layers) != r["index_shape"][1]
                or r["sdma"].count("H2D") != copies
                or r["layer_copies"] != [[i, main_copy + int(i in index_layers)] for i in layers]
                or r["layer_waits" if arm == "main" else "index_waits"] != layers
            ):
                raise RuntimeError(f"Missing per-layer SDMA copies, events or waits: {r}")
        if arm == "dev":
            if len(r["restores"]) != 1 or (
                not layered_index
                and (r["h2d"] != [[1, False, False]] or r["sdma"].count("H2D") != 1)
            ):
                raise RuntimeError(f"Missing private restore or extra H2D: {r}")
            s = r["restores"][0]
            if s["history"] != h or s["full"]:
                raise RuntimeError(f"Unexpected history or bulk restore: {r}")
            # Query slices are equal-width, with padding excluded from query_lens.
            # For 99 suffix tokens at TP16 the last rank has no real queries.
            suffix = case["suffix"]
            width = (suffix + tp - 1) // tp
            local_rows = min(width, max(0, suffix - r["rank"] * width))
            queries = r["queries"]
            starts = [a for a, _, _ in queries]
            if (
                not starts
                or starts[0] != 0
                or starts[-1] >= r["layers"]
                or starts != sorted(set(starts))
                or len(starts) != s["groups"]
                or any(n != (local_rows if local else suffix) for _, local, n in queries)
            ):
                raise RuntimeError(f"Inconsistent per-layer query evidence: {r}")
            ends = starts[1:] + [r["layers"]]
            spans = [[a, end] for (a, _, n), end in zip(queries, ends) if n]
            if plan.get("background_h2d") and len(r["group_lead_us"]) != sum(
                end - start > 1 for start, end in spans
            ):
                raise RuntimeError("Missing sparse group submission timing")
            waits = [layer for a, end in spans for layer in range(a, end)]
            if "chunk_size" in plan and r["staging_groups"] != [
                [plan["chunk_size"], s["selected"][str(a)], end - a] for a, end in spans
            ]:
                raise RuntimeError("Sparse main KV staging differs from the recorded plan")
            if (
                sorted(map(int, s["selected"])) != [a for a, _ in spans]
                or (spans and not any(0 < v < h for v in s["selected"].values()))
                or r["group_spans"] != spans
                or r["layer_waits"] != waits
            ):
                raise RuntimeError(f"Unexpected selected rows, submissions or waits: {r}")


def pause_requested(plan):
    return (plan.get("stop_at") is not None and time.time() >= plan["stop_at"]) or (
        "stop_file" in plan and Path(plan["stop_file"]).exists()
    )


def run(engine, job, plan):
    import hashlib

    import numpy as np

    sample = {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True}
    arm = plan["arm"]
    tp = plan["profile"]["tp"]
    for i, case in enumerate(plan["cases"], 1):
        cid, history = case["case"], case["history"]
        dest = job.parent.parent / "records" / arm / (cid + ".json")
        dest.parent.mkdir(exist_ok=True, parents=True)
        if dest.exists():
            continue
        if pause_requested(plan):
            print("Pausing before", cid, flush=True)
            return
        arr = np.load(
            Path(__file__).resolve().parents[1] / "inputs" / plan["model"] / (cid + ".npy"),
            allow_pickle=False,
        )
        if hashlib.sha256(arr.tobytes()).hexdigest() != case["sha256"]:
            raise ValueError(f"Token mismatch: {cid}")
        ids = arr.tolist()
        print(f"[{arm} {i}/{len(plan['cases'])}] {cid} H={history} S={case['suffix']}", flush=True)
        result = dict(case=case, arm=arm, revision=plan["revision"], repeats=[], job=job.name)
        control(engine, job, "reset", tp)
        warm = engine.generate(
            input_ids=ids[:history] + [int(ids[history] == 0)],
            sampling_params=sample.copy(),
            rid="warm-" + uuid.uuid4().hex,
        )
        if warm["meta_info"].get("completion_tokens") != 1:
            raise RuntimeError(f"Prefix warmup failed: {warm.get('meta_info')}")
        ready = control(engine, job, "evict", tp)
        if any(r["evicted"] < history for r in ready):
            raise RuntimeError("Warm prefix not entirely present before L1 eviction")
        if any(r["host_backend"] != "none" or "D2H" not in r["sdma"] for r in ready):
            raise RuntimeError("Missing SDMA write-through during warmup")
        result["prepared"] = ready[0]
        result["warmup_sdma_writes"] = [r["sdma"].count("D2H") for r in ready]
        for rep in range(plan["repeats"] + 1):
            rid = f"replay-{history}-{cid}-{rep}-{uuid.uuid4().hex}"
            params = sample.copy()
            start = time.perf_counter_ns()
            reply = engine.generate(input_ids=ids, sampling_params=params, rid=rid)
            ms = (time.perf_counter_ns() - start) / 1e6
            ranks = control(engine, job, "evict", tp)
            token, cache = validate(arm, case, rid, reply, ranks, plan)
            row = dict(rep=rep, rid=rid, ttft_ms=ms, first_token=token, cache=cache, ranks=ranks)
            if rep:
                result["repeats"].append(row)
            else:
                result["untimed"] = row
            print(
                f"  {cid} {'measure' if rep else 'discard'} {rep}: {ms:.3f}ms token={token} {cache}",
                flush=True,
            )
        write(dest, result)


def main():
    import importlib.util

    require_pinned_host()
    job = Path(os.environ["AB_JOB"])
    plan = json.loads((job / "plan.json").read_text())
    expected = Path(os.environ["AB_SOURCE"]) / "python/sglang/__init__.py"
    actual = Path(importlib.util.find_spec("sglang").origin).resolve()
    if expected.resolve() != actual:
        raise RuntimeError(f"Unexpected SGLang package: {actual}")
    print("SGLang:", actual, "argv:", plan["argv"], flush=True)
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import prepare_server_args

    if "--imports" in sys.argv:
        import argparse
        from importlib import import_module

        from sglang.srt.mem_cache.pool_host import mla, mla_sdma
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        parser.parse_args(plan["argv"])
        import_module("sglang.srt.hardware_backend.npu.attention.ascend_backend")
        import_module("sglang.srt.hardware_backend.npu.modules.deepseek_v2_attention_mla_npu")
        if plan["model"] == "hy4":
            import_module("sglang.srt.models.hunyuan_v4")
            getattr(
                import_module("sgl_kernel_npu.operators.attention"),
                "kv_quant_sparse_flash_attention",
            )
        if mla.transfer_pages is not mla_sdma.transfer_pages:
            raise RuntimeError("Wrong SDMA adapter")
        if plan["arm"] == "main" and not callable(mla.transfer_layer):
            raise RuntimeError("Missing layer SDMA adapter")
        if plan.get("index_h2d") == "per_layer_2d":
            from sglang.srt.mem_cache.pool_host import layer_sdma

            layer_sdma.memcpy2d_async()
        from sgl_kernel_npu.operators.utils.registry import get_impl_by_name

        get_impl_by_name("data_move.transfer_kv_dim_exchange", "aclrt")
        if plan["arm"] == "dev":
            staging = import_module("sglang.srt.mem_cache.selective_kv_staging")
            getattr(staging.SelectiveKVStaging, "submit_group")
            getattr(staging.GroupTransfer, "wait")
            if not hasattr(mla.MLAComponentSource, "make_host_to_device_layer_loader"):
                raise RuntimeError("Selective component does not implement the L2 loader")
        print("Import preflight passed. No model loaded.")
        return

    class ReplayEngine(Engine):
        run_scheduler_process_func = staticmethod(scheduler_entry)

    engine = ReplayEngine(server_args=prepare_server_args(plan["argv"]))
    try:
        run(engine, job, plan)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
