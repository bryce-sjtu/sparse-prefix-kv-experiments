#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-640}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export SGLANG_SET_CPU_AFFINITY=${SGLANG_SET_CPU_AFFINITY:-1}
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export INF_NAN_MODE_FORCE_DISABLE=1 SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0 ASCEND_USE_FIA=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$here"
if [[ "${1:-}" == overnight950 ]]; then
    shift
    exec "${PYTHON_BIN:-python3}" -m benchmarks.overnight "$@"
fi
if [[ "${1:-}" == quick950 ]]; then
    shift
    exec "${PYTHON_BIN:-python3}" -m benchmarks.quick950 "$@"
fi
if [[ "${1:-}" == selftest ]]; then
    exec "${PYTHON_BIN:-python3}" -m unittest -v tests.selftest
fi
exec "${PYTHON_BIN:-python3}" -m benchmarks.ab "$@"
