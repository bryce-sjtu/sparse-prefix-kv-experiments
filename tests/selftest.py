"""Offline harness tests only. Does not exercise any NPU or model."""

import argparse
import copy
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from analysis.summarize import summarize
from benchmarks import ab, worker
from benchmarks.compat import adapt


def example(arm, h):
    h = int(h)
    return [
        dict(
            rank=i,
            evicted=h,
            remaining=0,
            layers=78,
            main_shape=[1, 78, 128, 1, 656],
            index_shape=[1, 78, 128, 1, 128],
            index_dtype="torch.float8_e4m3fn",
            main_dtype="torch.float8_e4m3fn",
            index_scale_dtype="torch.uint8",
            queries=[] if arm == "main" else [[0, False, 99], [4, False, 99]],
            io="kernel_ascend",
            layout="page_first_kv_split",
            host_backend="none",
            sdma=["D2H", "H2D"],
            selective=arm == "dev",
            h2d=[[78, True, False]] if arm == "main" else [[1, False, False]],
            group_spans=[] if arm == "main" else [[0, 4], [4, 78]],
            layer_waits=[] if arm == "main" else list(range(78)),
            restores=[]
            if arm == "main"
            else [dict(history=h, groups=2, selected={"0": 12, "4": 9}, full=False)],
        )
        for i in range(8)
    ]


class HarnessTest(unittest.TestCase):
    def test_replay_pair_and_resume(self):
        for model in ab.MODELS:
            h = 2048
            ids = np.arange(h + 99, dtype=np.int32)
            case = dict(
                case="synthetic",
                history=h,
                suffix=99,
                sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
            )
            plan = dict(
                model=model,
                target="950",
                profile=ab.profile("950"),
                cases=[case],
                repeats=2,
                revisions=ab.REVS,
                indexer="native",
                order="main,dev",
            )

            def generate(input_ids, sampling_params, rid):
                self.assertEqual(sampling_params["max_new_tokens"], 1)
                if rid.startswith("warm-"):
                    self.assertEqual(len(input_ids), h + 1)
                else:
                    self.assertEqual(len(input_ids), h + case["suffix"])
                return dict(
                    output_ids=[17],
                    meta_info=dict(
                        id=rid, completion_tokens=1, cached_tokens_details=dict(host=h, device=0)
                    ),
                )

            with (
                tempfile.TemporaryDirectory() as temp,
                patch.object(worker, "__file__", str(Path(temp) / "benchmarks" / "worker.py")),
            ):
                inputs = Path(temp) / "inputs" / model
                inputs.mkdir(parents=True)
                np.save(inputs / "synthetic.npy", ids)
                base = Path(temp) / "results" / model
                base.mkdir(parents=True)
                worker.write(base / "manifest.json", plan)
                for arm in ("main", "dev"):
                    job = base / "jobs" / arm
                    job.mkdir(parents=True)
                    p = dict(plan, arm=arm, revision=ab.REVS[arm])
                    with patch.object(worker, "control", return_value=example(arm, h)) as control:
                        worker.run(SimpleNamespace(generate=generate), job, p)
                        self.assertEqual(control.call_count, 5)
                        worker.run(None, job, p)
                        self.assertEqual(control.call_count, 5)
                    self.assertEqual(summarize(base), arm == "dev")
                self.assertEqual(json.loads((base / "summary.json").read_text())["paired"], 1)
                self.assertTrue((base / "paired.csv").exists())
                ab.report(base)
                self.assertTrue((base.parent / (model + "-report.tar.gz")).exists())

    def test_invalid(self):
        h = 100000
        plan = dict(target="950", profile=ab.profile("950"), indexer="native")
        for arm in ("main", "dev"):
            ranks = example(arm, h)

            def check(rows):
                worker.check_path(
                    arm, {"history": h, "suffix": 99}, {"device": 0, "host": h}, rows, plan, h
                )

            check(ranks)
            with self.assertRaises(RuntimeError):
                check(ranks[:-1])
            for field, wrong in (
                ("remaining", 128),
                ("h2d", []),
                ("selective", arm != "dev"),
                ("host_backend", "acl"),
                ("sdma", []),
                ("sdma", ["H2D", "H2D"]),
            ):
                altered = copy.deepcopy(ranks)
                altered[1][field] = wrong
                with self.assertRaises(RuntimeError):
                    check(altered)
            if arm == "dev":
                for field, bad in (
                    ("group_spans", [[0, 1], [1, 4], [4, 78]]),
                    ("group_spans", [[0, 4], [0, 4], [4, 78]]),
                    ("layer_waits", [3, 77]),
                ):
                    altered = copy.deepcopy(ranks)
                    altered[3][field] = bad
                    with self.assertRaises(RuntimeError):
                        check(altered)
                ranks[3]["restores"][0]["full"] = True
                with self.assertRaises(RuntimeError):
                    check(ranks)
        for cache in (dict(device=128, host=h - 128), dict(device=0, host=h + 128), {}):
            with self.assertRaises(RuntimeError):
                worker.check_path(
                    "main", {"history": h, "suffix": 99}, cache, example("main", h), plan, h
                )

    def test_options(self):
        for model in ab.MODELS:
            argv = ab.options(
                model, "/weights", argparse.Namespace(target="950", mem_fraction=None, host_gb=16)
            )
            self.assertIn("--disable-overlap-schedule", argv)
            self.assertEqual("deepep" in argv, model == "glm53")
            self.assertIn("kernel_ascend", argv)

    @patch.dict(os.environ, SGLANG_HICACHE_HOST_MEM_BACKEND="acl")
    def test_sdma_only(self):
        with self.assertRaisesRegex(RuntimeError, "BACKEND=none"):
            worker.require_pinned_host()
        for arm in ab.REVS:
            env = ab.environment(arm, Path("."), Path("."))
            self.assertEqual(env["SGLANG_HICACHE_HOST_MEM_BACKEND"], "none")
            with patch.dict(os.environ, env):
                worker.require_pinned_host()
            self.assertEqual(
                env.get("SGLANG_ENABLE_NPU_HICACHE_SELECTIVE_RESTORE") == "1", arm == "dev"
            )

    def test_busy_stops(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),
        ):
            for message in ("Process ID : 92", "unrecognized output", "No process in device."):
                with patch(
                    "benchmarks.ab.subprocess.run",
                    return_value=SimpleNamespace(returncode=0, stdout=message, stderr=""),
                ) as call:
                    if "No process" in message:
                        ab.idle(Path(d), ab.profile("950"))
                        self.assertEqual(call.call_count, 8)
                    else:
                        with self.assertRaises(SystemExit):
                            ab.idle(Path(d), ab.profile("950"))

    def test_910_tp16(self):
        cfg = ab.profile("910")
        opts = ab.options(
            "glm53", "weights", argparse.Namespace(target="910", mem_fraction=None, host_gb=16)
        )
        for key, value in (
            ("--tp-size", "16"),
            ("--kv-cache-dtype", "int8"),
            ("--dtype", "bfloat16"),
        ):
            self.assertEqual(opts[opts.index(key) + 1], value)
        plan = dict(target="910", profile=cfg, indexer="native")
        h = 101248
        case = dict(history=h, suffix=99)

        def check(rows):
            worker.check_path("dev", case, dict(host=h, device=0), rows, plan, h)

        rows = example("dev", h) + example("dev", h)
        for i, rank in enumerate(rows):
            count = min(7, max(0, 99 - i * 7))
            rank.update(
                rank=i,
                main_dtype="torch.int8",
                index_dtype="torch.int8",
                index_scale_dtype="torch.float16",
                queries=[[0, True, count], [4, True, count]],
            )
        with self.assertRaises(RuntimeError):
            check(rows)
        empty = rows[-1]
        empty["restores"][0]["selected"] = {}
        empty.update(layer_waits=[], group_spans=[])
        check(rows)
        for field, wrong in [
            ("index_scale_dtype", "torch.float32"),
            ("queries", []),
            ("queries", [[0, False, 0], [4, False, 0]]),
            ("layer_waits", [1]),
        ]:
            modified = copy.deepcopy(rows)
            modified[-1][field] = wrong
            with self.assertRaises(RuntimeError):
                check(modified)
        with self.assertRaises(RuntimeError):
            check(rows[:-1])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, range(16)))),
            patch(
                "benchmarks.ab.subprocess.run",
                return_value=SimpleNamespace(
                    returncode=0, stdout="No process in device.", stderr=""
                ),
            ) as call,
        ):
            ab.idle(Path(tmp), cfg)
            self.assertEqual(call.call_count, 16)
            self.assertEqual(call.call_args.args[0][-4:], ["-i", "7", "-c", "1"])

    @unittest.skipUnless(
        (ab.ROOT / "dev.tar.gz").is_file(), "source archives are in the offline bundle"
    )
    def test_adapters(self):
        for arm in ab.REVS:
            for model, indexer in (("glm53", "native"), ("glm53", "bf16"), ("hy4", "bf16")):
                with (
                    self.subTest(arm=arm, model=model, indexer=indexer),
                    tempfile.TemporaryDirectory() as d,
                ):
                    self.check_export(arm, model, indexer, d)

    def check_export(self, arm, model, indexer, d):
        subprocess.run(
            ["tar", "-xzf", str(ab.ROOT / (arm + ".tar.gz")), "-C", d, arm + "/python"],
            check=True,
        )
        root = Path(d) / arm
        diff = adapt(root, model, indexer)
        self.assertEqual("bfloat16" in diff, indexer == "bf16")
        self.assertEqual("hy_gate" in diff, model == "hy4")
        self.assertEqual("mla_sdma.py" in diff, arm == "main")
        src = (root / "python/sglang/srt/mem_cache/pool_host/mla.py").read_text()
        helper = (root / "python/sglang/srt/mem_cache/pool_host/mla_sdma.py").read_text()
        self.assertIn('impl="aclrt"', helper)
        self.assertIn("TransferDirection.H2D", src)
        self.assertIn("TransferDirection.D2H", src)
        if arm == "dev":
            self.assertIn("def make_host_to_device_layer_loader", src)
            staging = (root / "python/sglang/srt/mem_cache/selective_kv_staging.py").read_text()
            self.assertIn("def submit_group(", staging)
            self.assertIn("class GroupTransfer:", staging)
        else:
            self.assertNotIn("MLAComponentSource", src)


if __name__ == "__main__":
    unittest.main()
