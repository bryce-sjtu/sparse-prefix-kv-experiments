"""Background submission for the fixed page-first 950 experiment."""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from threading import get_ident
from time import perf_counter_ns


class PendingLayers:
    """A fresh publication gate per transfer, even when device events are reused."""

    def __init__(self, count):
        self.recorded = [Future() for _ in range(count)]
        self.caller = get_ident()
        self.first_wait_ns = None

    def start(self, executor, submit, record):
        def publish(layer):
            record(layer)
            if layer == len(self.recorded) - 1:
                self.last_record_ns = perf_counter_ns()
            self.recorded[layer].set_result(None)

        def run():
            self.worker = get_ident()
            self.start_ns = perf_counter_ns()
            try:
                return submit(publish)
            except BaseException as exc:
                # A consumer may already be blocked on any remaining layer.
                for gate in self.recorded:
                    if not gate.done():
                        gate.set_exception(exc)
                raise
            finally:
                self.end_ns = perf_counter_ns()

        self.job = executor.submit(run)

    def wait_recorded(self, layer):
        # Waiting on an unrecorded NPU event can silently do nothing.
        self.recorded[layer].result()
        if layer == len(self.recorded) - 1:
            self.job.result()  # Also propagate errors recording the completion event.

    def query(self):
        return self.job.done() and self.job.result().finish_event.query()

    def synchronize(self):
        self.job.result().finish_event.synchronize()

    def wait(self, *args):
        self.job.result().finish_event.wait(*args)

    def elapsed_time(self, end):
        completion = self.job.result()
        return completion.start_event.elapsed_time(end.job.result().finish_event)


def submit_background(engine, module, transfers, events, kwargs):
    import torch
    from sglang.srt.mem_cache.l2_transfer import (
        TransferCompletion,
        _timing_events_supported,
        shared_host_layout_domains,
    )

    if (
        engine._h2d_on_current_stream
        or engine.io_backend != "kernel_ascend"
        or shared_host_layout_domains(t.host_pool for t in transfers)
        or any(t.device_translate is not None for t in transfers)
    ):
        raise RuntimeError("Background replay requires fixed physical pages and the L2 stream")
    count = kwargs["transfer_layer_id_max"]
    if count != len(events.load_events):
        raise RuntimeError("H2D layer count does not match the consumer")
    if not hasattr(engine, "_h2d_worker"):
        engine._h2d_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hicache-h2d")
    # Capture the producer stream and rank on the calling thread, before forward.
    device = module.current_device()
    kwargs["start_event"] = engine._start_event(kwargs.get("start_event"))
    record = kwargs.pop("on_layer_done")
    timing = _timing_events_supported()

    def submit(publish):
        module.set_device(device)
        with torch.inference_mode():
            return engine._submit_on_stream(transfers, on_layer_done=publish, **kwargs)

    pending = PendingLayers(count)
    pending.start(engine._h2d_worker, submit, record)
    events.pending = pending
    # Both endpoints refer to the same job. Resolve the real NPU pair only
    # when metrics are collected, never while creating the cache ACK.
    return TransferCompletion(pending, pending, timing)


def schedule_rows(states, submit):
    """Start the mask wait before the independent Q projection is issued."""
    import torch

    pool = states[0].controller.mem_pool_host.anchor_entry.host_pool
    stage = pool._selective_staging
    for state in states:
        if state._group is not None:
            state._wait_for_group()

    def plan():
        module = stage.device_module
        module.set_device(stage.device.device)
        with torch.inference_mode(), module.stream(pool.selective_main_stream):
            # submit_group queues the copies on this same FIFO. Never wait for
            # those copies inside the worker.
            submit(background=True)

    job = stage._worker.submit(plan)
    for state in states:
        state._planning = job

    def finish():
        try:
            job.result()
        except RuntimeError:
            logging.getLogger(__name__).exception("Background sparse planning failed")
            # Host locks and fallback bookkeeping belong to the scheduler.
            for state in states:
                state.restore_full_main()
        finally:
            for state in states:
                state._planning = None

    return finish
