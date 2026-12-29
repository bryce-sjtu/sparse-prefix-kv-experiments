"""One-chip HY4 W4A4 check using packed synthetic experts and no checkpoint."""

import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401


@torch.inference_mode()
def main():
    if torch.npu.device_count() != 1:
        raise SystemExit("Assign one 950 NPU")
    torch.npu.set_device(0)
    import sglang
    import sglang.srt.layers.quantization.unquant  # noqa: F401
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.layers.moe.moe_runner import ascend
    from sglang.srt.layers.quantization.modelslim.schemes.modelslim_w4a4_mxfp4_moe import (
        ModelSlimW4A4MXFP4MoE,
    )

    source = Path(os.environ["AB_SOURCE"])
    if (
        Path(sglang.__file__).resolve() != source / "python/sglang/__init__.py"
        or not is_npu_arch35()
    ):
        raise RuntimeError("Expected the adapted SGLang export on Arch35")

    layer = torch.nn.Module()
    width = 256
    for prefix, rows in (("w13", 2 * width), ("w2", width)):
        kernel = ModelSlimW4A4MXFP4MoE({}, prefix).kernel
        setattr(layer, prefix + "_kernel", kernel)
        # Two FP4 +1 values per byte. Expert 1 has a negative up projection.
        weight = torch.full((2, rows, width // 2), 0x22, dtype=torch.uint8)
        if prefix == "w13":
            weight[1, width:] = 0xAA
        scale = torch.full((2, rows, width // 32), 127, dtype=torch.uint8)  # E8M0 +1
        for suffix, value in (("_weight", weight), ("_weight_scale", scale)):
            layer.register_parameter(prefix + suffix, torch.nn.Parameter(value.npu(), False))

    config = ascend.MoeRunnerConfig(layer=layer, swiglu_limit=10.0)
    runner = ascend.AscendRunnerCore(config)
    print("HY4 activation:", type(runner.activation).__name__, flush=True)
    for prefix in ("w13", "w2"):
        getattr(layer, prefix + "_kernel").process_weights_after_loading(layer, prefix)
    info = ascend.AscendQuantInfo(**dict(layer.named_parameters()))
    x = torch.full((32, width), 0.125, dtype=torch.bfloat16, device="npu")
    counts = torch.tensor([16, 16], dtype=torch.int64, device=x.device)
    batch = ascend.AscendRunnerInput(x, None, counts, 1)
    actual = runner.run(batch, info, {}).hidden_states.cpu()

    # Reuse the same projections, but evaluate the activation independently on CPU.
    projected = layer.w13_kernel.apply(info, x, counts, None, x.dtype, "w13", 1)
    gate, up = projected.cpu().float().chunk(2, dim=-1)
    if not (gate.min() > 10 and up.min() < -10 and up.max() > 10):
        raise AssertionError("Synthetic experts did not reach the clamp boundaries")
    clipped = gate.clamp_max(10)
    ref = (clipped * clipped.sigmoid() * up.clamp(-10, 10)).to(x.dtype)
    expected = layer.w2_kernel.apply(info, ref.to(x.device), counts, None, x.dtype, "w2", 1)
    torch.testing.assert_close(actual, expected.cpu(), rtol=0, atol=0)
    if not (torch.isfinite(actual).all() and actual[:16].min() > 0 and actual[16:].max() < 0):
        raise AssertionError("Expected finite opposite-signed outputs from the two experts")
    print("PASS", os.environ["AB_ARM"], "HY4 W4A4 GMM1 -> clipped SwiGLU -> MXFP4 GMM2")


if __name__ == "__main__":
    main()
