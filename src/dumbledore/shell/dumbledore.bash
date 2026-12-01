# Add to ~/.bashrc: eval "$(dumbledore hook print bash)"

_dumbledore_preexec() {
    _DUMBLEDORE_LAST_CMD="$BASH_COMMAND"
}

_dumbledore_precmd() {
    local exit_code=$?
    if [ -n "${_DUMBLEDORE_LAST_CMD:-}" ]; then
        dumbledore hook record --cmd "$_DUMBLEDORE_LAST_CMD" --exit "$exit_code" --cwd "$PWD" >/dev/null 2>&1 || true
        _DUMBLEDORE_LAST_CMD=""
    fi
}

if [[ "${PROMPT_COMMAND:-}" != *"_dumbledore_precmd"* ]]; then
    trap '_dumbledore_preexec' DEBUG
    PROMPT_COMMAND="_dumbledore_precmd${PROMPT_COMMAND:+;$PROMPT_COMMAND}"
fi

dw() {
    if [ "$#" -eq 0 ]; then
        echo "usage: dw <command...>" >&2
        return 2
    fi
    local tmpfile
    tmpfile="$(mktemp)"
    "$@" 2>&1 | tee "$tmpfile"
    local exit_code=${PIPESTATUS[0]}
    dumbledore hook record --cmd "$*" --exit "$exit_code" --cwd "$PWD" --output-file "$tmpfile" >/dev/null 2>&1 || true
    rm -f "$tmpfile"
    return "$exit_code"
}
