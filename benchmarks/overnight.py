"""Run the Ascend 950 paired replay queue from a verified offline bundle."""

import argparse
import fcntl
import json
import math
import os
import re
import time
from pathlib import Path

from benchmarks import ab, quick950
from benchmarks.worker import pause_requested, write

PILOTS = {
    "glm53": ["cd-311", "cd-85", "lb-66ebd3ba5a08c7b9b35e0446"],
    "hy4": ["cd-311", "cd-341", "lb-66ebd3ba5a08c7b9b35e0446"],
}
CONCURRENCY = (1, 2, 4, 8)


def build_plan(models, preview, full_only):
    specs = {}
    for model in models:
        args = argparse.Namespace(
            mode="plan" if preview else "full",
            target="950",
            cases=None,
            order="main,dev",
            indexer="bf16",
            repeats=5,
            chunk_size=16384,
            host_gb=16,
            mem_fraction=None,
        )
        spec = ab.manifest(model, args)
        by_id = {c["case"]: c for c in spec["cases"]}
        pilot = [by_id.pop(k) for k in PILOTS[model]]
        spec["cases"] = pilot + list(by_id.values())
        specs[model + "-full"] = spec
    if not full_only:
        for label, chunk, order in [
            ("reverse", 16384, "dev,main"),
            ("chunk8192", 8192, "main,dev"),
            ("chunk4096", 4096, "main,dev"),
        ]:
            for model in models:
                spec = specs[model + "-full"]
                specs[f"{model}-{label}"] = dict(
                    spec, cases=spec["cases"][:3], chunk_size=chunk, order=order
                )
    return specs


def batches(specs):
    # Both models get an early paired sample. Reuse it as part of the full run.
    for name in specs:
        if name.endswith("-full"):
            yield name, 0, 3
    for name, spec in specs.items():
        count = len(spec["cases"])
        if name.endswith("-full"):
            size = math.ceil((count - 3) / 4)
            for start in range(3, count, size):
                yield name, start, min(start + size, count)
        else:
            yield name, 0, count


def show_status(out):
    if not (out / "night.json").exists():
        raise SystemExit(f"No overnight plan at {out}")
    state = out / "status.json"
    if state.exists():
        print(state.read_text())
    for name, spec in json.loads((out / "night.json").read_text()).items():
        folder = out / name / spec["model"]
        done = [
            {p.stem for p in (folder / "records" / arm).glob("*.json")} for arm in ("main", "dev")
        ]
        n = len(spec["cases"])
        print(
            f"{name:17} main {len(done[0])}/{n}  dev {len(done[1])}/{n}  paired {len(done[0] & done[1])}/{n}",
            end="",
        )
        path = folder / "summary.json"
        if path.exists():
            summary = json.loads(path.read_text())
            metrics = summary["groups"].get("all")
            if metrics:
                print(
                    f"  last summary n={summary['paired']}  median {metrics['speedup_median']:.3f}x  first token {metrics['token_agreement']:.2%}",
                    end="",
                )
        print()
    for path in sorted(out.glob("quick-*/*/summary.json")):
        print(path)


def device_check(out, mode, limits):
    """Limit synthetic checks to the first assigned card, then restore TP8."""
    devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    args = argparse.Namespace(mode=mode, target="950", indexer="bf16", out=out / mode)
    try:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = devices.split(",")[0]
        for arm in ab.REVS if mode == "hy4-moe" else ["dev"]:
            if pause_requested(limits):
                return
            ab.run_single_device(args, arm)
    finally:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = devices


def run_micro(out, count):
    root = out / f"quick-{count}"
    if any(root.glob("*/summary.json")):
        return
    devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"]
    try:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(devices.split(",")[:count])
        quick950.main(["--bench", "--repeats", "5"], output_dir=root)
    finally:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = devices


def model_error(exc):
    # Continue only for recognizable Python compatibility failures.
    if exc.status != 1:
        return False
    with exc.log.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 65536))
        tail = f.read().decode(errors="replace")
    if re.search(
        r"core dumped|segmentation fault|device reset|device lost|EZ9999|NPU error|ACL error|AICORE error",
        tail,
        re.I,
    ):
        return False
    return bool(re.search(r"\b(?:ModuleNotFound|Import|NotImplemented|Attribute|Type)Error:", tail))


def run_batch(base, spec, start, end, limits):
    folder = base / spec["model"]
    folder.mkdir(parents=True, exist_ok=True)
    summary_file = folder / "summary.json"
    if summary_file.exists() and json.loads(summary_file.read_text())["paired"] >= end:
        if all(
            (folder / "records" / arm / (case["case"] + ".json")).is_file()
            for arm in ab.REVS
            for case in spec["cases"][start:end]
        ):
            return
    write(base / "ab-run.json", {"kind": "sglang-950-ab", "revisions": ab.REVS})
    write(folder / "manifest.json", spec)
    job = dict(spec, cases=spec["cases"][start:end], **limits)
    try:
        for arm in spec["order"].split(","):
            if pause_requested(limits):
                return
            ab.launch(folder, job, arm)
    finally:
        complete = ab.summarize(folder)
        ab.report(base)
    if pause_requested(limits):
        return
    summary = json.loads(summary_file.read_text())
    if summary["paired"] < end or (end == len(spec["cases"]) and not complete):
        raise SystemExit(f"Missing records in {folder}")
    if summary["groups"]["all"]["token_agreement"] < 1:
        print(f"Check first-token differences in {folder}/paired.csv")


def run_queue(out, specs, limits):
    failures = {}
    current = "bytes"

    def mark(state, **extra):
        data = dict(
            state=state,
            stage=current,
            failures=failures,
            updated=time.strftime("%Y-%m-%d %H:%M:%S %z"),
            **extra,
        )
        write(out / "status.json", data)
        print(json.dumps(data), flush=True)

    try:
        if pause_requested(limits):
            mark("paused")
            return
        mark("running")
        ab.idle(out, ab.profile("950"))
        device_check(out, "bytes", limits)
        for name, start, end in batches(specs):
            spec = specs[name]
            model = spec["model"]
            if model in failures:
                continue
            if pause_requested(limits):
                mark("paused")
                return
            try:
                if name == "hy4-full" and start == 0:
                    current = "hy4-moe"
                    mark("running")
                    device_check(out, current, limits)
                current = f"{name} {start + 1}-{end}"
                mark("running")
                run_batch(out / name, spec, start, end, limits)
            except ab.WorkerFailed as exc:
                if not model_error(exc):
                    raise
                failures[model] = str(exc)
                print(f"Skipping remaining {model} stages after {exc}", flush=True)
        if any(name.endswith("-reverse") for name in specs):
            for count in CONCURRENCY:
                if pause_requested(limits):
                    break
                current = f"quick-{count}"
                mark("running")
                run_micro(out, count)
        if pause_requested(limits):
            mark("paused")
            return
    except BaseException as exc:
        mark("stopped", error=str(exc))
        raise
    mark("partial" if failures else "complete")
    if failures:
        raise SystemExit("One or more model stages failed. See status.json.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/950/night"))
    p.add_argument("--model", choices=["both", *ab.MODELS], default="both")
    p.add_argument(
        "--full-only", action="store_true", help="Skip sensitivity runs and microbenchmarks"
    )
    p.add_argument(
        "--hours", type=float, help="Soft budget for this invocation, checked between cases"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true", help="Verify inputs and preview without devices or weights"
    )
    mode.add_argument(
        "--status", action="store_true", help="Read live counts and last completed summaries"
    )
    args = p.parse_args()
    out = args.out.resolve()
    if args.status:
        show_status(out)
        return
    if args.hours is not None and not (math.isfinite(args.hours) and args.hours > 0):
        p.error("--hours must be positive")
    limits = dict(
        stop_at=time.time() + args.hours * 3600 if args.hours else None, stop_file=str(out / "STOP")
    )
    ab.verify()
    models = list(ab.MODELS) if args.model == "both" else [args.model]
    specs = build_plan(models, args.plan, args.full_only)
    if args.plan:
        print(
            "TP8, BF16 per-layer Indexer K, FP8 main KV, background L2 + sparse staging, 5 repeats per arm"
        )
        print("Single device: bytes")
        for name, start, end in batches(specs):
            if name == "hy4-full" and start == 0:
                print("Single device: hy4-moe (main and dev)")
            spec = specs[name]
            print(
                name,
                f"{start + 1}-{end}/{len(spec['cases'])}",
                spec["order"],
                "chunk",
                spec["chunk_size"],
            )
        if not args.full_only:
            print("Transfer microbenchmarks: 1, 2, 4, 8 processes x 5 repeats")
        return
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"Already running in {out}")
        marker = out / "night.json"
        if marker.exists():
            if json.loads(marker.read_text()) != specs:
                p.error("Plan, weights or environment changed. Use a fresh --out.")
        elif any(f.name != ".lock" for f in out.iterdir()):
            p.error("Use an empty --out or an existing overnight plan.")
        else:
            write(marker, specs)
        run_queue(out, specs, limits)
        show_status(out)


if __name__ == "__main__":
    main()
