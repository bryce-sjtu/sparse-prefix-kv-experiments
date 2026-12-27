# Optional. Source in Bash after activating the Python environment.
setup_ascend_950() {
    local script
    for script in "${CANN_ENV_SCRIPT:-/usr/local/Ascend/ascend-toolkit/set_env.sh}" \
                  "${ATB_ENV_SCRIPT:-/usr/local/Ascend/nnal/atb/set_env.sh}"; do
        [[ -r "$script" ]] || { echo "Missing $script" >&2; return 1; }
        source "$script" || return 1
    done
    if [[ -n "${AB_VENDOR_DIR:-}" ]]; then
        for script in "$AB_VENDOR_DIR"/{customize,custom_transformer}/bin/set_env.bash; do
            [[ -r "$script" ]] || { echo "Missing $script" >&2; return 1; }
            source "$script" || return 1
        done
    fi
    export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
}
setup_ascend_950
