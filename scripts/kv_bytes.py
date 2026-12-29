"""Check the sparse path and the 950 page-first baseline on one assigned chip."""

import os
import runpy
import sys
import unittest
from pathlib import Path

import torch
import torch_npu  # noqa: F401

if __name__ == "__main__":
    if torch.npu.device_count() != 1:
        raise SystemExit("Exactly one assigned NPU must be visible")
    torch.npu.set_device(0)
    import sglang
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22, is_npu_arch35

    src = Path(os.environ["AB_SOURCE"])
    if Path(sglang.__file__).resolve() != src / "python/sglang/__init__.py":
        raise SystemExit("Incorrect SGLang import path")
    target = sys.argv[1]
    if not {"910": is_npu_arch22, "950": is_npu_arch35}[target]():
        raise SystemExit(f"Device architecture does not match {target}")
    print(torch.npu.get_device_name(), flush=True)
    if target == "950" and sys.argv[2:] == ["bf16"]:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from tests.page_first_sdma import check_layer_loader

        check_layer_loader("npu", through_l2=True)
        check_layer_loader("npu", index_only=True, through_l2=True)
        print("PASS: background full, Indexer K and sparse main KV, host released")
        sys.exit(0)
    path = src / "test/registered/npu/basic_function/HiCache/test_npu_selective_kv_restore_data.py"
    case = runpy.run_path(str(path))["TestSelectiveKVDataNPU"]
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(case)
    results = unittest.TextTestRunner(verbosity=2).run(suite)
    if results.testsRun != 2 or results.skipped or not results.wasSuccessful():
        raise SystemExit("Both KV tests must run and pass")
    if target == "950":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from tests.page_first_sdma import check_layer_loader

        check_layer_loader("npu")
        check_layer_loader("npu", index_only=True)
        print("PASS: page-first asynchronous 2D SDMA, layer events and untouched pages")
