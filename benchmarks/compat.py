"""Per-layer SDMA baseline and symmetric model adaptations for ephemeral exports."""

import difflib
import tarfile
from pathlib import Path


def adapt(source, model, indexer, chunk_size=16384):
    root = source / "python/sglang/srt"
    changes = []

    def edit(path, *pairs, expected=1):
        f = root / path
        old = new = f.read_text()
        for before, after in pairs:
            if new.count(before) != expected:
                raise RuntimeError(f"Unexpected source revision at {path}: {before[:70]}")
            new = new.replace(before, after)
        compile(new, str(f), "exec")
        changes.extend(
            difflib.unified_diff(
                old.splitlines(True), new.splitlines(True), "a/" + path, "b/" + path
            )
        )
        f.write_text(new)

    def install(helper, code):
        compile(code, helper, "exec")
        with (root / helper).open("x") as f:
            f.write(code)
        changes.extend(difflib.unified_diff([], code.splitlines(True), "/dev/null", "b/" + helper))

    if source.name == "main" or indexer == "bf16":
        layer = Path(__file__).with_name("layer_sdma.py")
        install("mem_cache/pool_host/layer_sdma.py", layer.read_text())

    # Share the writeback operator with dev.
    if source.name == "main":
        common = "mem_cache/pool_host/mla_sdma.py"
        with tarfile.open(Path(__file__).resolve().parents[1] / "dev.tar.gz") as archive:
            shared = archive.extractfile("dev/python/sglang/srt/" + common).read().decode()
        install(common, shared)
        edit(
            "mem_cache/pool_host/mla.py",
            (
                "    from sgl_kernel_npu.operators.mem_cache import (",
                """    from sgl_kernel_npu.operators.data_move import TransferDirection
    from sglang.srt.mem_cache.pool_host import mla_sdma
    from sglang.srt.mem_cache.pool_host.layer_sdma import transfer_layer
    from sglang.srt.mem_cache.pool_host.mla_sdma import transfer_pages
    from sgl_kernel_npu.operators.mem_cache import (""",
            ),
            (
                """            if self.layout == "page_first_kv_split":
                transfer = transfer_kv_per_layer_kv_split_pf_lf""",
                """            if self.layout == "page_first_kv_split":
                transfer_layer(self, host_indices, device_indices, layer_id, TransferDirection.H2D, mla_sdma)
                return""",
            ),
            (
                """        elif io_backend == "kernel_ascend":
            if self.layout == "page_first_kv_split":
                transfer = transfer_kv_all_layer_kv_split_lf_pf""",
                """        elif io_backend == "kernel_ascend":
            if self.layout == "page_first_kv_split":
                transfer_pages(self, host_indices, device_indices, TransferDirection.D2H)
                return""",
            ),
        )

        if indexer == "bf16":
            edit(
                "mem_cache/pool_host/mla.py",
                (
                    "    def load_to_device_per_layer(",
                    """    def make_host_to_device_layer_loader(self):
        from sglang.srt.mem_cache.pool_host.layer_sdma import make_layer_loader

        return make_layer_loader(self, mla_sdma)

    def load_to_device_per_layer(""",
                ),
            )
    elif chunk_size != 16384:
        edit(
            "mem_cache/selective_kv_staging.py",
            ("DEFAULT_CHUNK_SIZE = 16384", f"DEFAULT_CHUNK_SIZE = {chunk_size}"),
        )
    if source.name == "dev" and indexer == "bf16":
        adapt_selective_index(edit)
    if indexer == "bf16":
        install(
            "mem_cache/background_h2d.py", Path(__file__).with_name("background_h2d.py").read_text()
        )
        adapt_background_h2d(edit)
        # Archived 32-head software stack. Preserve the packed FP8 main.
        edit(
            "hardware_backend/npu/kv_capability.py",
            (
                """                indexer_quant=True,
                indexer_kv_dtype=kv_cache_dtype,
                indexer_scale_dtype=torch.float32,""",
                """                indexer_quant=False,
                indexer_kv_dtype=torch.bfloat16,
                indexer_scale_dtype=None,""",
            ),
        )
        edit(
            "mem_cache/kv_cache_dtype.py",
            (
                """    if indexer_kv_cache_dtype is None:
        if main_kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            return QUANT_MODE_TOKEN_FP8 if kpool_compressed else QUANT_MODE_MXFP8
        return None""",
                """    if indexer_kv_cache_dtype is None:
        return None""",
            ),
        )
        edit(
            "hardware_backend/npu/memory_pool_npu.py",
            (
                """                    self.dsa_kv_cache_store_fp8
                    or self._requested_indexer_quant_mode""",
                """                    (self.dsa_kv_cache_store_fp8 and self.indexer_quant)
                    or self._requested_indexer_quant_mode""",
            ),
        )
        edit(
            "model_executor/pool_configurator.py",
            (
                """            if dtype != torch.float8_e4m3fn:
                indexer_quant_mode = resolve_indexer_quant_mode(""",
                """            if dtype == torch.float8_e4m3fn:
                indexer_size_per_token = index_head_dim
                element_size = 2
            else:
                indexer_quant_mode = resolve_indexer_quant_mode(""",
            ),
        )

    if model == "hy4":
        # ModelSlim may store gate and up as one tensor. Let the normal
        # unsharded dispatch pass it to the parameter's own TP loader.
        edit(
            "models/deepseek_common/deepseek_weight_loader.py",
            (
                """                    name = name.replace(weight_name, param_name)
                    # Skip loading extra bias for GPTQ models.""",
                """                    if f".{param_name}." in name and name in params_dict:
                        continue
                    name = name.replace(weight_name, param_name)
                    # Skip loading extra bias for GPTQ models.""",
            ),
        )
        # Offline W4A4 already supports standalone GMMs. Return floating
        # activations without scales so W2 performs its native MXFP4 quant.
        edit(
            "layers/moe/moe_runner/ascend.py",
            (
                "def _uses_fused_gmm1(kernel, config: MoeRunnerConfig) -> bool:",
                """class _HY4ClippedSwiGLU(NPUSwigluWithLimit):
    def _apply_activation(self, hidden_states):
        gate, up = hidden_states.float().chunk(2, dim=-1)
        gate = torch.nn.functional.silu(gate.clamp(max=self.limit))
        out = gate * up.clamp(min=-self.limit, max=self.limit)
        return out.to(hidden_states.dtype), None


def _uses_fused_gmm1(kernel, config: MoeRunnerConfig) -> bool:""",
            ),
            (
                """        if isinstance(kernel, NPUW4A4MXFP4MoEMethod):
            raise NotImplementedError(
                "NPUW4A4MXFP4MoEMethod does not support swiglu_limit."
            )
        return False  # Keep main's separate MXFP8/W4A8 clamped activation.""",
                """        if isinstance(kernel, NPUW4A4MXFP4MoEMethod) and not isinstance(
            config.layer.w2_kernel,
            (NPUW4A4MXFP4MoEMethod, NPUW4A8MXFP4MoEMethod, NPUMXFP8MoEMethod),
        ):
            raise NotImplementedError("Unsupported HY4 W4A4 down projection")
        return False  # Preserve the clamp before W2 quantization.""",
            ),
            (
                "        elif (\n            isinstance(kernel, (NPUW4A8MXFP4MoEMethod, NPUMXFP8MoEMethod))",
                """        elif (
            isinstance(kernel, NPUW4A4MXFP4MoEMethod)
            and config.swiglu_limit is not None
            and config.swiglu_limit > 0
        ):
            if config.activation != "silu" or not config.is_gated or config.use_tp_all_gather_activation:
                raise NotImplementedError("Expected HY4 gated SiLU with local MXFP4 activation")
            self.activation = _HY4ClippedSwiGLU(config.swiglu_limit)
        elif (
            isinstance(kernel, (NPUW4A8MXFP4MoEMethod, NPUMXFP8MoEMethod))""",
            ),
        )
        # ModelSlim's norm-bias wrapper accepts only hidden_size positionally.
        # Include the optional post-projection norm as well as the three fixed ones.
        edit(
            "models/hunyuan_v4.py",
            (
                "RMSNorm(config.hidden_size, config.rms_norm_eps)",
                "RMSNorm(config.hidden_size, eps=config.rms_norm_eps)",
            ),
            expected=4,
        )
        # The generic HY4 forward demands MLA. Ascend dispatches DSA_NPU.
        # Route the same sigmoid gate and per-head attention sink through that path.
        edit(
            "models/hunyuan_v4.py",
            (
                """        if method != AttnForwardMethod.MLA:
            raise RuntimeError("HYV4 requires the sparse MLA attention path")""",
                """        if method != AttnForwardMethod.DSA_NPU:
            raise RuntimeError("HY4 replay requires Ascend DSA_NPU")""",
            ),
            (
                """        self.learnable_sink_param.weight_loader = self._sink_weight_loader""",
                """        self.register_buffer("_ab_full_sink", torch.empty(
            config.num_attention_heads, dtype=torch.float32), persistent=False)
        def load_sinks(param, loaded_weight):
            self._sink_weight_loader(param, loaded_weight)
            self._ab_full_sink.copy_(loaded_weight.float().reshape(-1))
        self.learnable_sink_param.weight_loader = load_sinks""",
            ),
            (
                """    def prepare_attention_output_gate(self, hidden_states):""",
                """    def _apply_gated(self, attn_out, gate):
        return self.apply_attention_output_gate(attn_out, gate)

    def prepare_attention_output_gate(self, hidden_states):""",
            ),
        )
        edit(
            "hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py",
            (
                """    # Resolved here so the core can read the cached plan back.""",
                """    if input_on_attn_tp_slices:
        raise RuntimeError("HY4 output gate requires TP-gathered inputs")
    hy_gate = m.prepare_attention_output_gate(hidden_states)
    # Use a TP-local sink with sharded heads, all sinks with token sharding.
    m.attn_mqa._ab_sink = m.learnable_sink_param.detach()
    if m.attn_mqa_for_dsa_token_shard is not None:
        m.attn_mqa_for_dsa_token_shard._ab_sink = m._ab_full_sink
    # Resolved here so the core can read the cached plan back.""",
            ),
            (
                """        positions,
        mla_preprocess_used,
    )


def prepare_dcp_extend_metadata_npu""",
                """        positions,
        mla_preprocess_used,
        hy_gate,
    )


def prepare_dcp_extend_metadata_npu""",
            ),
        )
        backend = "hardware_backend/npu/attention/ascend_backend.py"
        src = (root / backend).read_text()
        start = src.index(
            "        if self.qk_rope_head_dim == 0 and (", src.index("    def _forward_fp8_sparse(")
        )
        end = src.index("    def do_cp_attn_fia(", start)
        edit(
            backend,
            (
                src[start:end],
                """        # Same packed FP8 SFA interface and max/sum layout as dsa_dcp.py.
        # Include the zero-value sink by multiplying the normalized result
        # by exp(LSE) / (exp(LSE) + exp(sink)).
        from sgl_kernel_npu.operators.attention import kv_quant_sparse_flash_attention
        sink = layer._ab_sink
        if sink.numel() != q_nope.shape[1]:
            raise RuntimeError("HY4 sink head count differs from the local query")
        out, mx, sm = kv_quant_sparse_flash_attention(
            query=q_nope, query_rope=q_pe, packed_kv=packed_kv.view(torch.uint8),
            sparse_indices=topk_indices, block_table=block_table,
            actual_seq_lengths_query=actual_seq_qlen.to(q_nope.device, torch.int32),
            actual_seq_lengths_kv=actual_seq_lengths_kv.to(q_nope.device, torch.int32),
            scale_value=layer.scaling, return_softmax_lse=True,
        )
        lse = (mx.float() + sm.float().log()).permute(1, 0, 2).reshape(out.shape[:2])
        return (out.float() * torch.sigmoid(lse - sink).unsqueeze(-1)).to(out.dtype)

""",
            ),
        )
    return "".join(changes)


def adapt_background_h2d(edit):
    edit(
        "mem_cache/l2_transfer.py",
        (
            "    def submit_host_to_device(",
            """    def submit_host_to_device(self, transfers, *, layer_events=None, **kwargs):
        if layer_events is None:
            return self._submit_on_stream(transfers, **kwargs)
        from sglang.srt.mem_cache.background_h2d import submit_background

        return submit_background(self, device_module, transfers, layer_events, kwargs)

    def _submit_on_stream(""",
        ),
    )
    edit(
        "managers/cache_controller.py",
        (
            "        self._num_layers = num_layers",
            """        self._num_layers = num_layers
        self.pending = None""",
        ),
        (
            "        device_module.current_stream().wait_event(self.load_events[layer_index])",
            """        if self.pending is not None:
            self.pending.wait_recorded(layer_index)
        device_module.current_stream().wait_event(self.load_events[layer_index])""",
        ),
        (
            "        return self.load_events[-1]",
            "        return self.pending or self.load_events[-1]",
        ),
        (
            "            on_layer_done=producer_event.complete,",
            """            on_layer_done=producer_event.complete,
            layer_events=producer_event,""",
        ),
    )


def adapt_selective_index(edit):
    """Give private restores the same SDMA loader and per-layer fences as main."""
    edit(
        "mem_cache/pool_host/mla.py",
        (
            "        return self.load_to_device_per_layer_physical",
            """        if self.component == "index":
            from sglang.srt.mem_cache.pool_host import mla_sdma
            from sglang.srt.mem_cache.pool_host.layer_sdma import make_layer_loader

            return make_layer_loader(self.pool, mla_sdma, index_only=True)
        return self.load_to_device_per_layer_physical""",
        ),
        (
            "        self._selective_staging = SelectiveKVStaging(",
            """        # Do not queue the first sparse group behind the last Indexer K copy.
        self.selective_main_stream = torch.get_device_module(native.k.device).Stream()
        self._selective_staging = SelectiveKVStaging(""",
        ),
    )
    edit(
        "hardware_backend/npu/attention/selective_kv_restore.py",
        (
            "        self._group_bytes_per_layer = 0",
            """        self._group_bytes_per_layer = 0
        self._planning = None""",
        ),
        (
            "        return partial(_submit_rows, layer_id, pending, cpu_mask, ready)",
            """        from sglang.srt.mem_cache.background_h2d import schedule_rows

        return schedule_rows(pending, partial(_submit_rows, layer_id, pending, cpu_mask, ready))""",
        ),
        (
            "def _submit_rows(layer_id, pending, cpu_mask, ready):",
            "def _submit_rows(layer_id, pending, cpu_mask, ready, *, background=False):",
        ),
        (
            """    except RuntimeError:
        logger.exception(
            "Sparse KV group submission failed; restoring the full main KV"
        )""",
            """    except RuntimeError:
        if background:
            raise
        logger.exception("Sparse KV group submission failed")""",
        ),
        (
            "    def _wait_for_copies(self):",
            """    def _wait_for_copies(self):
        if self._planning is not None:
            # Forward aborted before the Q projection joined the planning job.
            self._planning.exception()
            self._planning = None""",
        ),
        (
            "        self._index_ready.wait()\n        try:",
            """        if self._planning is not None:
            self._planning.result()
            self._planning = None
        self._index_ready.wait()
        try:""",
        ),
        (
            """        completion = self.controller.l2_transfer_engine.submit_host_to_device(
            [transfer], transfer_layer_id_max=1
        )""",
            """        count, on_layer_done = 1, None
        if component == "index":
            from sglang.srt.managers.cache_controller import LayerLoadingEvent

            count = pool.layer_num
            self._index_layers = LayerLoadingEvent(count)
            on_layer_done = self._index_layers.complete
        # Keep the transfer's tail event for release, fallback and materialization.
        completion = self.controller.l2_transfer_engine.submit_host_to_device(
            [transfer], transfer_layer_id_max=count, on_layer_done=on_layer_done,
            layer_events=self._index_layers if component == "index" else None,
        )""",
        ),
        (
            """    def wait_for_index(self):
        self._index_ready.wait()""",
            """    def wait_for_index(self, layer_id):
        self._index_layers.wait(layer_id)""",
        ),
        (
            "        stream = first.controller.l2_transfer_engine.host_to_device_stream",
            "        stream = pool.selective_main_stream",
        ),
    )
    edit(
        "hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py",
        (
            """    if not m.skip_topk or (m.is_nextn and prev_topk_indices is None):
        # The first indexer is the first reader of restored index-K.
        if restores is not None and m.layer_id == 0:
            for state in restores:
                if state is not None:
                    state.wait_for_index()""",
            """    # Match the baseline fence even on layers reusing an earlier top-k.
    if restores is not None:
        for state in restores:
            if state is not None:
                state.wait_for_index(m.layer_id)
    if not m.skip_topk or (m.is_nextn and prev_topk_indices is None):""",
        ),
    )
