"""Weight-free Ascend 950 byte checks and four-layer transfer benchmarks."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import uuid

from benchmarks import ab


PAGES, PS, LAYERS = 791, 128, 4
ROWS = (6459, 13224)  # P50 and P95 of rank/group selected counts in the TP8 report
CAPS = (4096, 8192, 16384)


def measure(torch, rank, barrier, repeats):
    from benchmarks.layer_sdma import make_layer_loader, transfer_layer
    from sglang.srt.mem_cache.pool_host import mla_sdma
    from sglang.srt.mem_cache.pool_host.mla import TransferDirection
    from sglang.srt.mem_cache.selective_kv_staging import SelectiveKVStaging

    device = torch.device("npu:0")
    stream = torch.npu.Stream()
    compute = torch.npu.current_stream()
    generator = torch.Generator().manual_seed(950 + rank)
    total = PAGES * PS
    tokens = torch.arange(total)
    selected = torch.randperm(total, generator=generator)
    results, submissions = {}, {}

    def slab(dtype, cols):
        host = torch.empty((PAGES, LAYERS, PS, 1, cols), pin_memory=True, dtype=dtype)
        host.view(torch.uint8).random_(0, 256, generator=generator)
        dst = torch.empty((LAYERS, PAGES, PS, 1, cols), device=device, dtype=dtype)
        return host, dst

    h, d = slab(torch.float8_e4m3fn, 656)
    hi, di = slab(torch.bfloat16, 128)
    empty = torch.empty(0, dtype=torch.uint8)
    pool = SimpleNamespace(
        layout="page_first_kv_split",
        page_size=PS,
        pin_memory=True,
        _native_buffers=SimpleNamespace(
            k=d,
            v=empty.to(device),
            index_k=di,
            index_scales=None,
            index_layer_indices=tuple(range(LAYERS)),
        ),
        k_buffer=h,
        index_k_buffer=hi,
        v_buffer=empty,
        index_k_scale_buffer=None,
        _host_layer_by_controller=range(LAYERS),
        _npu_layer_bindings={
            i: dict(
                host_k=h[:, i : i + 1],
                device_k=d[i : i + 1],
                host_index_k=hi[:, i : i + 1],
                device_index_k=di[i : i + 1],
                device_index_k_scale=None,
            )
            for i in range(LAYERS)
        },
    )

    def full(legacy, index_only=False):
        load = None if legacy else make_layer_loader(pool, mla_sdma, index_only=index_only)
        events = []
        with torch.npu.stream(stream):
            for layer in range(LAYERS):
                if legacy:
                    transfer_layer(pool, tokens, tokens, layer, TransferDirection.H2D, mla_sdma)
                else:
                    load(None, tokens, tokens, layer, "kernel_ascend")
                events.append(stream.record_event())
        for ready in events:
            compute.wait_event(ready)

    def check(host, dst, rows):
        for layer in range(LAYERS):
            actual = dst[layer].view(torch.uint8).reshape(total, -1).cpu()
            expected = host[:, layer].view(torch.uint8).reshape(total, -1).clone()
            if rows is not None:
                outside = torch.ones(total, dtype=torch.bool)
                outside[rows] = False
                expected[outside] = 0
            if not torch.equal(actual, expected):
                raise RuntimeError(f"Byte mismatch on worker {rank}, layer {layer}")

    def sample(name, fn, rows=None, *, index_only=False):
        d.view(torch.uint8).zero_()
        di.view(torch.uint8).zero_()
        torch.npu.synchronize()
        fn()
        check(h, d, tokens[:0] if index_only else rows)
        if rows is None:
            check(hi, di, None)
        times, submit = [], []
        for _ in range(repeats):
            barrier.wait()
            start = time.perf_counter_ns()
            fn()
            submitted = time.perf_counter_ns()
            torch.npu.synchronize()
            times.append((time.perf_counter_ns() - start) / 1e6)
            submit.append((submitted - start) / 1e6)
        results[name] = times
        submissions[name] = submit

    sample("full.legacy", lambda: full(True))
    sample("full.paired_runs", lambda: full(False))
    sample("index.paired_runs", lambda: full(False, index_only=True), index_only=True)
    for count in ROWS:
        rows = selected[:count].sort().values
        for cap in CAPS:
            stage = SelectiveKVStaging(h, d, PS, LAYERS, chunk_size=cap)

            def sparse():
                group = stage.submit_group(rows, rows, range(LAYERS), stream, timing=False)
                for layer in range(LAYERS):
                    group.wait(layer)

            try:
                sample(f"sparse.rows{count}.chunk{cap}", sparse, rows)
            finally:
                stage.close()
    return results, submissions


def worker(rank, card, root, source, out, barrier, repeats):
    try:
        os.environ.update(
            ASCEND_RT_VISIBLE_DEVICES=card,
            AB_SOURCE=str(source),
            SGLANG_HICACHE_HOST_MEM_BACKEND="none",
            SGLANG_ENABLE_NPU_HICACHE_SELECTIVE_RESTORE="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        sys.path[:0] = [str(root), str(source / "python")]
        os.environ.pop("SGLANG_NPU_COMPACT_INDEX_K", None)
        os.environ.pop("SGLANG_NPU_DSA_INDEXER_KV_BF16", None)
        sys.argv = [str(root / "scripts/kv_bytes.py"), "950"]
        runpy.run_path(sys.argv[0], run_name="__main__")
        import torch

        torch.set_num_threads(1)
        barrier.wait()
        timings, submit = measure(torch, rank, barrier, repeats) if repeats else ({}, {})
        record = dict(
            card=card, checks="passed", ms=timings, submit_ms=submit, versions=ab.versions()
        )
        ab.write(out / f"device-{card}.json", record)
    except BaseException:
        barrier.abort()
        raise


def summarize(out, cards, field="ms"):
    runs = [json.loads((out / f"device-{c}.json").read_text())[field] for c in cards]
    return {
        key: round(median(max(row) for row in zip(*(r[key] for r in runs), strict=True)), 3)
        for key in runs[0]
    }


SOURCE_PATHS = ("python", "test/registered/npu/basic_function/HiCache")
DEV_URL = "https://github.com/bryce-sjtu/sglang.git"


def prepare_source(args, tmp):
    """Use the same committed runtime for the bundle and checkout workflows."""
    commit = ab.REVS["dev"]
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise SystemExit("Invalid dev revision in revisions.json")
    archive = (args.bundle or ab.ROOT) / "dev.tar.gz"
    if args.bundle or (not args.sglang and not args.fetch_dev and archive.exists()):
        sums = archive.parent / "SHA256SUMS"
        if not archive.is_file() or not sums.is_file():
            raise SystemExit("Expected dev.tar.gz and SHA256SUMS in the extracted bundle")
        if f"{ab.digest(archive)}  dev.tar.gz" not in sums.read_text().splitlines():
            raise SystemExit("dev.tar.gz checksum mismatch")
        with tarfile.open(archive) as src:
            if src.pax_headers.get("comment") != commit:
                raise SystemExit(f"Bundle must contain dev {commit}")
        subprocess.run(
            ["tar", "-xzf", str(archive), "-C", str(tmp), *("dev/" + p for p in SOURCE_PATHS)],
            check=True,
        )
    else:
        repo = args.sglang or ab.ROOT / "archives" / "quick950.git"
        if args.fetch_dev and not repo.exists():
            subprocess.run(["git", "init", "--bare", "-q", str(repo)], check=True)
        git = ["git", "-C", str(repo)]
        if (
            not repo.is_dir()
            or subprocess.run(
                [*git, "cat-file", "-e", commit + "^{commit}"], stderr=subprocess.DEVNULL
            ).returncode
        ):
            if not args.fetch_dev:
                raise SystemExit(f"Missing dev {commit}. Use --fetch-dev, --sglang or --bundle.")
            fetched = subprocess.run(
                [
                    *git,
                    "-c",
                    "http.version=HTTP/1.1",
                    "fetch",
                    "--no-tags",
                    "--depth=1",
                    DEV_URL,
                    f"{commit}:refs/heads/pinned-{commit}",
                ],
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                check=False,
            )
            if fetched.returncode:
                raise SystemExit("Download failed. Retry --fetch-dev or use --bundle / --sglang.")
        local = tmp / "source.tar"
        subprocess.run(
            [*git, "archive", "--prefix=dev/", "-o", str(local), commit, *SOURCE_PATHS], check=True
        )
        subprocess.run(["tar", "-xf", str(local), "-C", str(tmp)], check=True)
    source = tmp / "dev"
    for name in (
        "python/sglang/srt/mem_cache/selective_kv_staging.py",
        SOURCE_PATHS[1] + "/test_npu_selective_kv_restore_data.py",
    ):
        if not (source / name).is_file():
            raise SystemExit(f"Missing {name} in dev export")
    return source


def main(argv=None, output_dir=None):
    parser = argparse.ArgumentParser(description=__doc__)
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--bundle", type=Path, help="Existing extracted offline bundle")
    origin.add_argument("--sglang", type=Path, help="Local Git checkout containing pinned dev")
    origin.add_argument(
        "--fetch-dev", action="store_true", help="Cache the pinned public dev commit"
    )
    parser.add_argument(
        "--plan", action="store_true", help="Check source and plan without using NPUs"
    )
    parser.add_argument("--bench", action="store_true", help="Also time four-layer transfers")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)
    root = ab.ROOT
    version = root / "harness-revision.txt"
    revision = (
        version.read_text().strip()
        if version.exists()
        else subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    )
    cards = os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    if (
        len(cards) not in (1, 2, 4, 8)
        or any(not re.fullmatch("[0-9]+", c) for c in cards)
        or len(set(map(int, cards))) != len(cards)
    ):
        parser.error("Explicitly assign 1, 2, 4 or 8 distinct 950 devices")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    repeats = args.repeats if args.bench else 0
    spec = dict(
        harness=revision,
        revisions=ab.REVS,
        cards=cards,
        tp=False,
        weights=False,
        pages=PAGES,
        page_size=PS,
        layers=LAYERS,
        selected=ROWS,
        chunks=CAPS,
        repeats=repeats,
        host_backend="none",
    )
    print(json.dumps(spec), flush=True)
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="quick950-") as tmp:
        source = prepare_source(args, Path(tmp))
        if args.plan:
            print("Source verified. No NPU accessed.")
            return
        out = (output_dir or root / "results/950/quick") / uuid.uuid4().hex[:10]
        out.mkdir(parents=True)
        print("Output", out, flush=True)
        (out / "plan.json").write_text(json.dumps(spec, indent=2))
        ab.idle(out, {**ab.profile("950"), "tp": len(cards)})
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(len(cards), timeout=180)
        workers = []
        try:
            for rank, card in enumerate(cards):
                p = ctx.Process(
                    target=worker, args=(rank, card, root, source, out, barrier, repeats)
                )
                p.start()
                workers.append(p)
            for p in workers:
                p.join(timeout=600)
                if p.exitcode != 0:
                    raise SystemExit(f"Worker failed or timed out. See {out}")
        finally:
            for p in workers:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=10)
    report = dict(
        spec,
        checks="passed",
        median_slowest_ms=summarize(out, cards),
        median_slowest_submit_ms=summarize(out, cards, "submit_ms"),
    )
    ab.write(out / "summary.json", report)
    print("PASS. Separate full-copy and sparse-staging timings, not TTFT.")
    print(json.dumps(report["median_slowest_ms"], indent=2))


if __name__ == "__main__":
    main()
