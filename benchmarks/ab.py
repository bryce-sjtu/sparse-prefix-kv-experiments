"""Offline Ascend HiCache comparison. Only child processes import SGLang."""

import argparse
import hashlib
import importlib.metadata as packages
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

from analysis.summarize import summarize
from benchmarks.compat import adapt
from benchmarks.worker import write

ROOT = Path(__file__).resolve().parents[1]
REVS = json.loads((ROOT / "revisions.json").read_text())
MODELS = {"glm53": ("GLM53_MODEL", 163), "hy4": ("HY4_MODEL", 183)}


def profile(target):
    return json.loads((ROOT / "configs" / ("ascend_" + target) / "profile.json").read_text())


def digest(f):
    h = hashlib.sha256()
    with f.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory(model):
    return json.loads((ROOT / "inputs" / model / "cases.json").read_text())


def verify():
    if not (ROOT / "SHA256SUMS").is_file():
        raise SystemExit("Run this command inside an offline bundle from scripts/package.py.")
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = row.split("  ", 1)
        if digest(ROOT / name) != expected:
            raise SystemExit(f"Checksum failed: {name}")
    for arm, rev in REVS.items():
        with tarfile.open(ROOT / (arm + ".tar.gz"), "r:gz") as src:
            if src.pax_headers.get("comment") != rev:
                raise SystemExit(f"Wrong archive revision: {arm}")
    import numpy as np

    for m, (_, count) in MODELS.items():
        if not (ROOT / "inputs" / m).is_dir():
            continue
        cases = inventory(m)
        if len(cases) != count or len({c["case"] for c in cases}) != count:
            raise SystemExit(f"Case list mismatch for {m}")
        for c in cases:
            ids = np.load(ROOT / "inputs" / m / (c["case"] + ".npy"), allow_pickle=False)
            if (
                ids.shape != (c["history"] + c["suffix"],)
                or c["history"] % 128
                or len(ids) >= 135168
                or c["suffix"] >= 2048
                or hashlib.sha256(ids.tobytes()).hexdigest() != c["sha256"]
            ):
                raise SystemExit(f"Bad input: {m} {c['case']}")
        print(m, count, "original requests verified")
    print("Verified", REVS)


def idle(job, cfg):
    tp = cfg["tp"]
    chips = cfg["chips_per_card"]
    ids = os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    if (
        len(ids) != tp
        or any(not re.fullmatch(r"[0-9]+", i) for i in ids)
        or len(set(map(int, ids))) != tp
    ):
        raise SystemExit(f"Set ASCEND_RT_VISIBLE_DEVICES to {tp} distinct assigned NPU IDs")
    for i in ids:
        card, chip = divmod(int(i), chips)
        cmd = ["npu-smi", "info", "-t", "proc-mem", "-i", str(card)]
        if chips > 1:
            cmd.extend(["-c", str(chip)])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        text = proc.stdout + proc.stderr
        (job / f"device-{i}.txt").write_text(text)
        if (
            proc.returncode
            or "no process in device" not in text.lower()
            or re.search(r"Process\s+(id|pid)|failed|denied|invalid", text, re.I)
        ):
            raise SystemExit(f"NPU {i} busy or unknown. Stopped before launch.\n{text}")


def options(m, path, args):
    cfg = profile(args.target)
    argv = [
        "--model-path",
        str(path),
        "--trust-remote-code",
        "--device",
        "npu",
        "--tp-size",
        str(cfg["tp"]),
        "--attention-backend",
        "ascend",
        "--quantization",
        "modelslim",
        "--kv-cache-dtype",
        cfg["kv"],
        "--page-size",
        "128",
        "--context-length",
        "135168",
        "--max-total-tokens",
        "139264",
        "--chunked-prefill-size",
        "2048",
        "--max-prefill-tokens",
        "135168",
        "--max-running-requests",
        "1",
        "--mem-fraction-static",
        str(args.mem_fraction or cfg["mem_fraction"][m]),
        "--enable-hierarchical-cache",
        "--hicache-host-memory-mode",
        "cache",
        "--hicache-size",
        str(args.host_gb),
        "--hicache-write-policy",
        "write_through",
        "--hicache-io-backend",
        "kernel_ascend",
        "--hicache-mem-layout",
        "page_first_kv_split",
        "--disable-overlap-schedule",
        "--disable-prefill-cuda-graph",
        "--disable-decode-cuda-graph",
        "--enable-cache-report",
        "--watchdog-timeout",
        "1800",
        "--log-level",
        "info",
    ]
    argv.extend(cfg["extra_args"])
    if m == "glm53":
        argv += ["--moe-a2a-backend", "deepep", "--deepep-mode", "normal"]
    else:
        argv += ["--moe-a2a-backend", "none"]
    return argv


def environment(arm, src, job):
    env = os.environ.copy()
    env.pop("SGLANG_NPU_DSA_INDEXER_KV_BF16", None)
    env.pop("SGLANG_NPU_COMPACT_INDEX_K", None)
    env.pop("SGLANG_ENABLE_NPU_HICACHE_SELECTIVE_RESTORE", None)
    if arm == "dev":
        env["SGLANG_ENABLE_NPU_HICACHE_SELECTIVE_RESTORE"] = "1"
    env.update(
        AB_SOURCE=str(src),
        AB_ARM=arm,
        AB_JOB=str(job),
        PYTHONPATH=str(src / "python")
        + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        SGLANG_HICACHE_HOST_MEM_BACKEND="none",
    )
    return env


def versions():
    result = {"python": sys.version, "executable": sys.executable}
    for key in ("torch", "torch-npu", "sgl-kernel-npu", "transformers", "numpy", "sglang"):
        try:
            result[key] = packages.version(key)
        except packages.PackageNotFoundError:
            result[key] = None
    return result


def manifest(model, args):
    var, _ = MODELS[model]
    model_dir = os.environ.get(var)
    if not model_dir and args.mode != "plan":
        raise SystemExit(f"Set {var} to a trusted local checkpoint")
    path = Path(model_dir).expanduser().resolve() if model_dir else Path("$" + var)
    if args.mode != "plan" and not (path / "config.json").is_file():
        raise SystemExit(f"Missing {path}/config.json. Set {var} to trusted local weights")
    if not (ROOT / "inputs" / model / "cases.json").is_file():
        raise SystemExit(f"Bundle has no {model} inputs")
    cases = inventory(model)
    if args.mode in ("smoke", "imports"):
        cases = [c for c in cases if c["case"] == "cd-311"]
    if args.cases:
        requested = args.cases.split(",")
        lookup = {c["case"]: c for c in cases}
        if set(requested) - set(lookup) or len(set(requested)) != len(requested):
            raise SystemExit(f"Unknown or duplicate case for {model}: {args.cases}")
        cases = [lookup[c] for c in requested]
    if not cases:
        raise SystemExit("Empty selection")
    record_env = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "ASCEND_RT_VISIBLE_DEVICES",
            "HCCL_BUFFSIZE",
            "HCCL_OP_EXPANSION_MODE",
            "ASCEND_USE_FIA",
            "PYTORCH_NPU_ALLOC_CONF",
            "SGLANG_SET_CPU_AFFINITY",
            "SGLANG_ENABLE_OVERLAP_PLAN_STREAM",
            "ASCEND_HOME_PATH",
            "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK",
        )
    }
    return dict(
        model=model,
        target=args.target,
        profile=profile(args.target),
        harness=(ROOT / "harness-revision.txt").read_text().strip(),
        revisions=REVS,
        cases=cases,
        order=args.order,
        host_backends={arm: "none" for arm in REVS},
        page_transfer="transfer_kv_dim_exchange/aclrt",
        baseline=(
            "page-first per-layer SDMA (paired runs)"
            if args.indexer == "bf16"
            else "full-page SDMA (per layer)"
        ),
        main_h2d="memcpy2d_async" if args.indexer == "bf16" else "legacy",
        index_h2d="per_layer_2d" if args.indexer == "bf16" else "legacy",
        background_h2d=args.indexer == "bf16",
        chunk_size=args.chunk_size or (16384 if args.target == "950" else 4096),
        indexer=args.indexer,
        hy4_adapter=model == "hy4",
        mode=args.mode,
        repeats=args.repeats or (5 if args.mode in ("full", "plan") else 1),
        argv=options(model, path, args),
        environment=record_env,
        versions=versions(),
        config_sha256=digest(path / "config.json") if (path / "config.json").exists() else None,
        bundle=digest(ROOT / "SHA256SUMS"),
    )


class WorkerFailed(SystemExit):
    def __init__(self, status, log):
        self.status = status
        self.log = log
        super().__init__(f"Worker exited with {status}. See {log}")


def launch(folder, spec, arm):
    if spec["mode"] != "imports" and all(
        (folder / "records" / arm / (case["case"] + ".json")).exists() for case in spec["cases"]
    ):
        print(f"{folder.name} {arm} complete, skipping")
        return
    job = folder / "jobs" / (arm + "-" + uuid.uuid4().hex[:10])
    job.mkdir(parents=True)
    write(job / "plan.json", dict(spec, arm=arm, revision=REVS[arm]))
    with tempfile.TemporaryDirectory(prefix="export-", dir=folder) as temp:
        subprocess.run(["tar", "-xzf", str(ROOT / (arm + ".tar.gz")), "-C", temp], check=True)
        src = Path(temp) / arm
        changes = adapt(src, spec["model"], spec["indexer"], spec["chunk_size"])
        (job / "compat.diff").write_text(changes)
        command = [sys.executable, "-u", str(ROOT / "benchmarks" / "worker.py")]
        if spec["mode"] == "imports":
            command.append("--imports")
        idle(job, spec["profile"])
        print(
            f"Launching {spec['model']} {arm} at {REVS[arm][:10]}. Log: {job}/engine.log",
            flush=True,
        )
        with (job / "engine.log").open("w") as log:
            proc = subprocess.Popen(
                command,
                cwd=src,
                env=environment(arm, src, job),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                status = proc.wait()
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                raise
        (job / "exit_code").write_text(str(status) + "\n")
        if status:
            subprocess.run(["tail", "-n", "42", str(job / "engine.log")], check=False)
            raise WorkerFailed(status, job / "engine.log")
        print("Finished", job, flush=True)
        time.sleep(5)


def run_single_device(args, arm):
    os.umask(0o077)
    script = "hy4_moe.py" if args.mode == "hy4-moe" else "kv_bytes.py"
    out = (args.out or ROOT / "results" / args.target / args.mode).resolve()
    job = out / (arm + "-" + uuid.uuid4().hex[:10])
    job.mkdir(parents=True)
    print(args.mode, job, flush=True)
    write(
        job / "plan.json",
        dict(
            target=args.target,
            indexer="bf16" if args.mode == "hy4-moe" else args.indexer,
            revision=REVS[arm],
            harness=(ROOT / "harness-revision.txt").read_text().strip(),
            versions=versions(),
        ),
    )
    with tempfile.TemporaryDirectory(dir=job) as tmp:
        subprocess.run(["tar", "-xzf", str(ROOT / f"{arm}.tar.gz"), "-C", tmp], check=True)
        src = Path(tmp) / arm
        if args.mode == "hy4-moe" or args.indexer == "bf16":
            model = "hy4" if args.mode == "hy4-moe" else "glm53"
            (job / "compat.diff").write_text(adapt(src, model, "bf16"))
        idle(job, {**profile(args.target), "tp": 1})
        log_path = job / f"{args.mode}.log"
        with log_path.open("w") as log:
            run = subprocess.run(
                [sys.executable, "-u", str(ROOT / "scripts" / script), args.target, args.indexer],
                cwd=src,
                env=environment(arm, src, job),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        (job / "exit_code").write_text(str(run.returncode) + "\n")
        subprocess.run(["tail", "-n", "30", str(log_path)], check=False)
        if run.returncode:
            raise WorkerFailed(run.returncode, log_path)


def report(folder):
    archive = folder.parent / (folder.name + "-report.tar.gz")
    tmp = archive.with_suffix(".part")
    with tarfile.open(tmp, "w:gz") as tar:
        patterns = [
            "ab-run.json",
            "*/manifest.json",
            "*/summary.json",
            "*/paired.csv",
            "*/records/*/*.json",
            "*/jobs/*/engine.log",
            "*/jobs/*/exit_code",
            "*/jobs/*/compat.diff",
            "*/jobs/*/*.json",
            "*/jobs/*/device-*.txt",
        ]
        for pattern in patterns:
            for p in folder.glob(pattern):
                if p.is_file() and not p.is_symlink():
                    tar.add(p, arcname=str(p.relative_to(folder.parent)), recursive=False)
    tmp.replace(archive)
    print("Report:", archive, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=["verify", "plan", "bytes", "hy4-moe", "imports", "smoke", "full", "report"]
    )
    p.add_argument("--target", choices=["910", "950"])
    p.add_argument("--model", choices=["glm53", "hy4", "both"], default="glm53")
    p.add_argument("--indexer", choices=["native", "bf16"], default="native")
    p.add_argument("--order", choices=["main,dev", "dev,main"], default="main,dev")
    p.add_argument("--cases", help="Comma-separated case IDs, for plan/full")
    p.add_argument("--repeats", type=int)
    p.add_argument(
        "--chunk-size",
        type=int,
        choices=(4096, 8192, 16384),
        help="Maximum selected main-KV rows per dev staging chunk",
    )
    p.add_argument("--host-gb", type=int, default=16)
    p.add_argument("--mem-fraction", type=float)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.mode == "report":
        if not args.out or not args.out.is_dir():
            p.error("report requires --out pointing at an existing run")
        base = args.out.resolve()
        files = list(base.glob("*/manifest.json"))
        if not files:
            p.error("No experiment manifest found")
        for f in files:
            if json.loads(f.read_text())["mode"] != "imports":
                summarize(f.parent)
        report(base)
        return
    if args.mode != "verify":
        if not args.target:
            p.error("Select --target 910 or --target 950")
        if args.target == "910" and (args.model != "glm53" or args.indexer != "native"):
            p.error("The 910 profile supports GLM-5.3 with the native INT8 indexer only")
    verify()
    if args.mode == "verify":
        return
    if args.mode == "hy4-moe":
        if args.target != "950" or args.cases or args.chunk_size or args.repeats:
            p.error("Use hy4-moe --target 950 with optional --out")
        for arm in REVS:
            run_single_device(args, arm)
        return
    if args.mode == "bytes":
        if args.model != "glm53" or args.cases or args.chunk_size:
            p.error("bytes accepts --target and optional --indexer and --out")
        run_single_device(args, "dev")
        return
    if args.cases and args.mode not in ("plan", "full"):
        p.error("--cases is for plan/full")
    if args.repeats is not None and args.repeats < 1:
        p.error("--repeats must be positive")
    if args.mem_fraction is not None and not 0 < args.mem_fraction < 1:
        p.error("--mem-fraction must be in (0, 1)")
    if args.host_gb < 12:
        p.error("Use at least 12 GiB per rank for the full prefix")
    models = list(MODELS) if args.model == "both" else [args.model]
    specs = [manifest(m, args) for m in models]
    if args.mode == "plan":
        print(
            "Host backend: none (both arms). Main: per-layer SDMA. Dev: sparse rows, per-layer events."
        )
        for spec in specs:
            print(
                spec["model"],
                len(spec["cases"]),
                "cases x",
                spec["repeats"],
                "repeats per arm",
                spec["indexer"],
                "HY4 adapter:",
                spec["hy4_adapter"],
                "main H2D:",
                spec["main_h2d"],
                "Indexer K H2D:",
                spec["index_h2d"],
                "dev chunk:",
                spec["chunk_size"],
            )
            print(" ".join(spec["argv"]))
        return
    os.umask(0o077)
    base = (args.out or ROOT / "results" / args.target / (args.mode + "-" + args.indexer)).resolve()
    if base.exists() and any(base.iterdir()) and not (base / "ab-run.json").exists():
        p.error("Use an empty output directory or a matching run")
    base.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = base / "ab-run.json"
        if not marker.exists():
            write(marker, {"kind": f"sglang-{args.target}-ab", "revisions": REVS})
        if json.loads(marker.read_text()) != {
            "kind": f"sglang-{args.target}-ab",
            "revisions": REVS,
        }:
            raise SystemExit("Use a fresh --out directory for a different revision")
        try:
            for spec in specs:
                folder = base / spec["model"]
                folder.mkdir(exist_ok=True)
                dest = folder / "manifest.json"
                if dest.exists() and json.loads(dest.read_text()) != spec:
                    raise SystemExit(f"Plan or environment changed. Use a new --out: {dest}")
                write(dest, spec)
                try:
                    for arm in args.order.split(","):
                        launch(folder, spec, arm)
                finally:
                    if args.mode != "imports":
                        complete = summarize(folder)
                if args.mode != "imports" and not complete:
                    raise SystemExit("Missing records, see summary.json")
        finally:
            report(base)


if __name__ == "__main__":
    main()
