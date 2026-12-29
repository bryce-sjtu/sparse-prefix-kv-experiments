"""Offline harness tests only. Does not exercise any NPU or model."""

import argparse
import ast
import copy
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from analysis.summarize import median_lead_ms, slowest_submit_ms, summarize
from benchmarks import ab, overnight, quick950, worker
from benchmarks.background_h2d import PendingLayers
from benchmarks.compat import adapt
from benchmarks.layer_sdma import layer_indices, page_runs, transfer_layer


def example(arm, h):
    h = int(h)
    return [
        dict(
            rank=i,
            evicted=h,
            remaining=0,
            layers=78,
            main_shape=[1, 78, 128, 1, 656],
            index_shape=[1, 2, 128, 1, 128],
            index_layers=[0, 4],
            index_dtype="torch.float8_e4m3fn",
            main_dtype="torch.float8_e4m3fn",
            index_scale_dtype="torch.uint8",
            queries=[] if arm == "main" else [[0, False, 99], [4, False, 99]],
            io="kernel_ascend",
            layout="page_first_kv_split",
            host_backend="none",
            sdma=["D2H"] + ["H2D"] * (80 if arm == "main" else 1),
            layer_copies=[[j, 2 if j in (0, 4) else 1] for j in range(78)] if arm == "main" else [],
            selective=arm == "dev",
            h2d=[[78, True, False]] if arm == "main" else [[1, False, False]],
            group_spans=[] if arm == "main" else [[0, 4], [4, 78]],
            layer_waits=list(range(78)),
            restores=[]
            if arm == "main"
            else [dict(history=h, groups=2, selected={"0": 12, "4": 9}, full=False)],
        )
        for i in range(8)
    ]


class HarnessTest(unittest.TestCase):
    def test_background_first_layer_does_not_wait_for_tail(self):
        allow_tail, finished = Event(), Event()
        pending = PendingLayers(2)
        seen = []

        def submit(publish):
            publish(0)
            if not allow_tail.wait(5):
                raise TimeoutError("First layer stalled behind the tail")
            publish(1)
            return SimpleNamespace(finish_event=SimpleNamespace(query=finished.is_set))

        with ThreadPoolExecutor(max_workers=1) as pool:
            pending.start(pool, submit, seen.append)
            try:
                pending.wait_recorded(0)
                self.assertEqual(seen, [0])
                self.assertFalse(pending.query())
                self.assertNotEqual(pending.worker, pending.caller)
            finally:
                allow_tail.set()
            pending.wait_recorded(1)
            self.assertFalse(pending.query())
            finished.set()
            self.assertTrue(pending.query())

    def test_background_failure_wakes_consumers(self):
        def fail(publish):
            publish(0)
            raise RuntimeError("SDMA failed")

        pending = PendingLayers(3)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending.start(pool, fail, lambda layer: None)
            pending.wait_recorded(0)
            with self.assertRaisesRegex(RuntimeError, "SDMA failed"):
                pending.job.result(timeout=5)
            for gate in pending.recorded[1:]:
                with self.assertRaisesRegex(RuntimeError, "SDMA failed"):
                    gate.result(timeout=1)
            with self.assertRaisesRegex(RuntimeError, "SDMA failed"):
                pending.query()

    def test_overnight_pairing(self):
        def manifest(model, args):
            count = ab.MODELS[model][1]
            ids = [f"case-{i}" for i in range(count - 3)] + overnight.PILOTS[model]
            return dict(
                model=model,
                cases=[dict(case=k) for k in ids],
                order=args.order,
                chunk_size=args.chunk_size,
            )

        with patch.object(ab, "manifest", side_effect=manifest):
            specs = overnight.build_plan(list(ab.MODELS), True, False)
        batches = list(overnight.batches(specs))
        self.assertEqual([name for name, _, _ in batches[:2]], ["glm53-full", "hy4-full"])
        for model, (_, count) in ab.MODELS.items():
            name = model + "-full"
            cases = specs[name]["cases"]
            replayed = [
                c["case"]
                for stage, start, end in batches
                if stage == name
                for c in cases[start:end]
            ]
            self.assertEqual((len(replayed), len(set(replayed))), (count, count))
            self.assertEqual(replayed[:3], overnight.PILOTS[model])
            self.assertEqual(specs[model + "-reverse"]["cases"], cases[:3])
            self.assertEqual(specs[model + "-reverse"]["order"], "dev,main")

    def test_overnight_failure_isolation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ab, "idle"),
            patch.object(overnight, "device_check"),
            patch.object(overnight, "run_batch") as run,
            patch("builtins.print"),
        ):
            out = Path(tmp)
            log = out / "engine.log"
            log.write_text("NotImplementedError: unsupported activation")
            specs = {m + "-full": dict(model=m, cases=list(range(7))) for m in ab.MODELS}
            run.side_effect = [None, ab.WorkerFailed(1, log), None, None, None, None]
            with self.assertRaises(SystemExit):
                overnight.run_queue(out, specs, {})
            state = json.loads((out / "status.json").read_text())
            self.assertEqual(state["state"], "partial")
            self.assertEqual(list(state["failures"]), ["hy4"])
            self.assertEqual(run.call_args.args[1]["model"], "glm53")
            log.write_text("NPU error\nTypeError: failed cleanup")
            run.reset_mock()
            run.side_effect = ab.WorkerFailed(1, log)
            with self.assertRaises(ab.WorkerFailed):
                overnight.run_queue(out, specs, {})
            run.assert_called_once()
            self.assertEqual(json.loads((out / "status.json").read_text())["state"], "stopped")

    def test_quick950_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for card in range(4):
                worker.write(
                    out / f"device-{card}.json",
                    {"ms": {"copy": [card + 1, 7 - card, 9]}, "submit_ms": {"copy": [1, card, 2]}},
                )
            self.assertEqual(quick950.summarize(out, range(4)), {"copy": 7})
            self.assertEqual(quick950.summarize(out, range(4), "submit_ms"), {"copy": 2})

    def test_quick950_plan(self):
        with (
            patch("sys.argv", ["quick950", "--plan", "--bench"]),
            patch.object(quick950, "prepare_source") as prepare,
            patch.object(ab, "idle") as idle,
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),
            patch("os.umask"),
            patch("builtins.print"),
        ):
            quick950.main()
            prepare.assert_called_once()
            idle.assert_not_called()
            with patch("argparse.ArgumentParser.error", side_effect=SystemExit):
                for bad in ("", "2,2", "1,2,3", "0,1,2,3,4,5,6,6"):
                    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = bad
                    with self.assertRaises(SystemExit):
                        quick950.main()

    def test_paired_page_runs(self):
        def idx(values):
            return SimpleNamespace(numpy=lambda: np.array(values))

        src = idx([4, 5, 6, 7, 0, 1, 2, 3])
        dst = idx([0, 1, 2, 3, 4, 5, 8, 9])
        self.assertEqual(page_runs(src, dst, 2, 4, 5), ((2, 0, 2), (0, 2, 1), (1, 4, 1)))
        for bad in ([2, 3, 2, 3], [0, 1, 2, 1], [10, 11, 6, 7], [-2, -1, 0, 1]):
            with self.assertRaises(ValueError):
                page_runs(idx([0, 1, 2, 3]), idx(bad), 2, 4, 5)

    def test_async_layer_pitch(self):
        import ctypes

        try:
            import torch
        except ImportError:
            self.skipTest("Optional CPU tensor test requires torch")
        from tests.page_first_sdma import check_layer_loader

        def copy(dst, dpitch, src, spitch, width, height, direction, stream):
            self.assertEqual((dpitch, direction, stream), (width, 1, 73))
            self.assertEqual(spitch, width * (4 if width == 128 * 656 else 2))
            for i in range(height):
                ctypes.memmove(dst + i * dpitch, src + i * spitch, width)
            return 0

        npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(npu_stream=73))
        with (
            patch.object(torch, "npu", npu, create=True),
            patch("benchmarks.layer_sdma.memcpy2d_async", return_value=copy) as calls,
        ):
            check_layer_loader("cpu")
            self.assertEqual(calls.call_count, 6)
            calls.reset_mock()
            check_layer_loader("cpu", index_only=True)
            self.assertEqual(calls.call_count, 2)

    def test_physical_page_mapping(self):
        # Physical pages 2 and 0, logical layer 4 at compact index slot 1.
        tokens = np.array([8, 9, 10, 11, 0, 1, 2, 3], dtype=np.int64)
        np.testing.assert_array_equal(
            layer_indices(tokens, 4, 6, 4), [64, 65, 66, 67, 16, 17, 18, 19]
        )
        np.testing.assert_array_equal(layer_indices(tokens, 4, 2, 1), [20, 21, 22, 23, 4, 5, 6, 7])

    def test_layer_sdma_payloads(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional CPU tensor test requires torch")

        # Page-first source with a compact Indexer K at layers 0 and 2.
        def pages(layers, width):
            return torch.arange(3 * layers * 4 * width).view(3, layers, 4, 1, width)

        main, index, scales = pages(3, 8), pages(2, 3), pages(2, 4)
        dest, keys, factors = [
            torch.full_like(x.transpose(0, 1).contiguous(), -1) for x in (main, index, scales)
        ]
        empty = torch.empty(0)
        native = SimpleNamespace(v=empty, index_k=keys, index_layer_indices=(0, 2))
        pool = SimpleNamespace(
            _native_buffers=native,
            layout="page_first_kv_split",
            pin_memory=True,
            page_size=4,
            k_buffer=main,
            v_buffer=empty,
            index_k_buffer=index,
            index_k_scale_buffer=scales,
            _npu_layer_bindings={},
            _host_layer_by_controller=range(3),
        )
        for i, slot in enumerate((0, None, 1)):
            pool._npu_layer_bindings[i] = dict(
                device_k=dest[i : i + 1],
                device_index_k=None if slot is None else keys[slot : slot + 1],
                device_index_k_scale=None if slot is None else factors[slot : slot + 1],
            )

        def exchange(**kw):
            self.assertEqual((kw["direction"], kw["impl"]), ("H2D", "aclrt"))
            hp = kw["host_indices"][::4] // 4
            dp = kw["device_indices"][::4] // 4
            for field in ("k", "index_k_scale"):
                host, device = kw["host_" + field], kw["device_" + field]
                if host is not None:
                    self.assertTrue(host.is_contiguous())
                    self.assertEqual((host.shape[1], device.shape[0]), (1, 1))
                    device[0, dp] = host[hp, 0]

        sdma = SimpleNamespace(
            host_memory_backend=lambda: "none",
            _scale_view=lambda x: x,
            transfer_kv_dim_exchange=exchange,
        )
        for layer in range(3):
            transfer_layer(
                pool,
                torch.tensor([8, 9, 10, 11, 0, 1, 2, 3]),
                torch.arange(4, 12),
                layer,
                "H2D",
                sdma,
            )
            self.assertTrue(torch.equal(dest[layer, 1:], main[[2, 0], layer]))
            self.assertTrue((dest[layer + 1 :] == -1).all())
        for src, dst in ((index, keys), (scales, factors)):
            self.assertTrue(torch.equal(dst[:, 1:], src[[2, 0]].transpose(0, 1)))
            self.assertTrue((dst[:, 0] == -1).all())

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
                baseline="full-page SDMA (per layer)",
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
                        worker.run(None, job, dict(p, stop_at=1))
                        worker.run(None, job, dict(p, stop_file=str(base / "manifest.json")))
                        control.assert_not_called()
                        worker.run(SimpleNamespace(generate=generate), job, p)
                        self.assertEqual(control.call_count, 5)
                        worker.run(None, job, p)
                        self.assertEqual(control.call_count, 5)
                    self.assertEqual(summarize(base), arm == "dev")
                self.assertEqual(json.loads((base / "summary.json").read_text())["paired"], 1)
                self.assertTrue((base / "paired.csv").exists())
                ab.report(base)
                self.assertTrue((base.parent / (model + "-report.tar.gz")).exists())

    def test_950_run_and_chunk_evidence(self):
        h = 1024
        case = dict(history=h, suffix=99)
        plan = dict(
            target="950",
            profile=ab.profile("950"),
            indexer="bf16",
            main_h2d="memcpy2d_async",
            index_h2d="per_layer_2d",
            chunk_size=8192,
        )
        for arm in ("main", "dev"):
            ranks = example(arm, h)
            for rank in ranks:
                rank.update(index_dtype="torch.bfloat16", index_scale_dtype=None)
                rank["page_runs"] = dict(pages=8, segments=3, calls=240)
                if arm == "dev":
                    rank["page_runs"]["calls"] = 6
                    rank["h2d"] = [[78, True, False]]
                    rank["sdma"] = ["D2H", "H2D", "H2D"]
                    rank["layer_copies"] = [[i, int(i in (0, 4))] for i in range(78)]
                    rank["index_waits"] = list(range(78))
                rank["staging_groups"] = [[8192, 12, 4], [8192, 9, 74]]
            cache = dict(host=h, device=0)
            worker.check_path(arm, case, cache, ranks, plan, h)
            if arm == "main":
                ranks[0]["page_runs"]["calls"] -= 1
            else:
                for field, wrong in (
                    ("index_waits", [0]),
                    ("h2d", [[1, False, False]]),
                    ("layer_copies", [[0, 2]] + [[i, 0] for i in range(1, 78)]),
                ):
                    with self.subTest(field=field), self.assertRaises(RuntimeError):
                        worker.check_path(
                            arm,
                            case,
                            cache,
                            [dict(ranks[0], **{field: wrong}), *ranks[1:]],
                            plan,
                            h,
                        )
                ranks[0]["staging_groups"][0][0] = 4096
            with self.assertRaises(RuntimeError):
                worker.check_path(arm, case, cache, ranks, plan, h)

    def test_submit_time_uses_slowest_rank_of_each_repeat(self):
        runs = [
            {"ranks": [{"h2d_submit_us": a}, {"h2d_submit_us": b}]}
            for a, b in (([900, 600], [400]), ([600], [4000]), ([8000], [1200]))
        ]
        self.assertEqual(slowest_submit_ms(runs), 4.0)
        self.assertEqual(median_lead_ms(runs, "h2d_submit_us"), 0.9)
        self.assertIsNone(median_lead_ms(runs))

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
                ("layer_waits", [3, 77]),
            ):
                altered = copy.deepcopy(ranks)
                altered[1][field] = wrong
                with self.assertRaises(RuntimeError):
                    check(altered)
            if arm == "main":
                for field, bad in (
                    ("sdma", ["H2D"]),
                    ("layer_copies", [[0, 80]] + [[j, 0] for j in range(1, 78)]),
                    ("index_layers", [0, 5]),
                ):
                    altered = copy.deepcopy(ranks)
                    altered[0][field] = bad
                    with self.assertRaises(RuntimeError):
                        check(altered)
            else:
                for field, bad in (
                    ("group_spans", [[0, 1], [1, 4], [4, 78]]),
                    ("group_spans", [[0, 4], [0, 4], [4, 78]]),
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
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(bundle=ab.ROOT, sglang=None, fetch_dev=False)
            source = quick950.prepare_source(args, Path(tmp))
            self.assertTrue((source / "python/sglang/__init__.py").is_file())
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
        chunk_size = 8192 if model == "hy4" else 16384
        diff = adapt(root, model, indexer, chunk_size)
        self.assertEqual("def _submit_on_stream(" in diff, indexer == "bf16")
        self.assertEqual("return schedule_rows(" in diff, arm == "dev" and indexer == "bf16")
        self.assertEqual(
            "+                indexer_kv_dtype=torch.bfloat16," in diff, indexer == "bf16"
        )
        self.assertEqual("hy_gate" in diff, model == "hy4")
        self.assertEqual("layers/moe/moe_runner/ascend.py" in diff, model == "hy4")
        if model == "hy4":
            self.check_hy4_activation(root / "python/sglang/srt")
            model_path = root / "python/sglang/srt/models/hunyuan_v4.py"
            norms = [
                node
                for node in ast.walk(ast.parse(model_path.read_text()))
                if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "RMSNorm"
            ]
            self.assertEqual(len(norms), 4)
            for call in norms:
                self.assertEqual(len(call.args), 1)
                self.assertEqual([k.arg for k in call.keywords], ["eps"])
                self.assertEqual(ast.unparse(call.keywords[0].value), "config.rms_norm_eps")
        self.assertEqual("pool_host/mla_sdma.py" in diff, arm == "main")
        src = (root / "python/sglang/srt/mem_cache/pool_host/mla.py").read_text()
        helper = (root / "python/sglang/srt/mem_cache/pool_host/mla_sdma.py").read_text()
        self.assertIn('impl="aclrt"', helper)
        self.assertIn("TransferDirection.H2D", src)
        self.assertIn("TransferDirection.D2H", src)
        if arm == "dev":
            self.assertIn("def make_host_to_device_layer_loader", src)
            self.assertEqual("index_only=True" in src, indexer == "bf16")
            module = root / "python/sglang/srt/hardware_backend/npu"
            attention = (module / "modules/deepseek_v2_attention_mla_npu.py").read_text()
            if indexer == "bf16":
                self.assertLess(
                    attention.index("state.wait_for_index(m.layer_id)"),
                    attention.index(
                        "topk_indices = m.indexer(", attention.index("def forward_dsa_prepare_npu")
                    ),
                )
            else:
                self.assertIn("state.wait_for_index()", attention)
            staging = (root / "python/sglang/srt/mem_cache/selective_kv_staging.py").read_text()
            self.assertIn("def submit_group(", staging)
            self.assertIn("class GroupTransfer:", staging)
            self.assertIn(f"DEFAULT_CHUNK_SIZE = {chunk_size}", staging)
        else:
            self.assertNotIn("MLAComponentSource", src)
            self.assertEqual("return make_layer_loader(self, mla_sdma)" in src, indexer == "bf16")
            self.assertIn("transfer_layer(self, host_indices, device_indices, layer_id,", src)
            self.assertNotIn(
                "transfer_pages(self, host_indices, device_indices, TransferDirection.H2D)", src
            )
            self.assertIn(
                "transfer_pages(self, host_indices, device_indices, TransferDirection.D2H)", src
            )

    def check_hy4_activation(self, root):
        # Exercise the exported activation without importing the NPU-only stack.
        try:
            import torch
        except ImportError:
            return
        activation = (root / "hardware_backend/npu/moe/activation.py").read_text()
        runner = (root / "layers/moe/moe_runner/ascend.py").read_text()
        self.assertNotIn("NPUW4A4MXFP4MoEMethod does not support swiglu_limit", runner)
        self.assertIn("self.activation = _HY4ClippedSwiGLU(config.swiglu_limit)", runner)
        scope = {"torch": torch, "BaseActivation": object}
        for src, name in ((activation, "NPUSwigluWithLimit"), (runner, "_HY4ClippedSwiGLU")):
            cls = next(
                n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == name
            )
            exec(compile(ast.Module([cls], []), name, "exec"), scope)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.tensor([[20, -15, 2, 0, 12, 1, -15, 7]], dtype=dtype)
            got, scale = scope["_HY4ClippedSwiGLU"](10.0)._apply_activation(x)
            gate = torch.tensor([[10.0, -15.0, 2.0, 0.0]])
            ref = gate * gate.sigmoid() * torch.tensor([[10.0, 1.0, -10.0, 7.0]])
            self.assertIsNone(scale)
            torch.testing.assert_close(got, ref.to(dtype), rtol=1e-6, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
