# Optional. Source in Bash after activating an A3 environment.
setup_ascend_910() {
    local script="${CANN_ENV_SCRIPT:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
    [[ -r "$script" ]] || { echo "Missing $script" >&2; return 1; }
    source "$script" || return 1
    export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
    export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
}
setup_ascend_910
