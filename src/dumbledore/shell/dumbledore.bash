# Add to ~/.bashrc: eval "$(dumbledore hook print bash)"

_dumbledore_should_skip() {
    local cmd="$1"
    case "$cmd" in
        dw|"dw "*|"dumbledore hook"*|"dumbledore fix"*) return 0 ;;
        *) return 1 ;;
    esac
}

_dumbledore_precmd() {
    local exit_code=$?
    local hist_line hist_num cmd
    hist_line="$(HISTTIMEFORMAT= history 1)"
    if [[ "$hist_line" =~ ^[[:space:]]*([0-9]+)[[:space:]]+(.*)$ ]]; then
        hist_num="${BASH_REMATCH[1]}"
        cmd="${BASH_REMATCH[2]}"
    else
        return
    fi

    if [[ "$hist_num" == "${_DUMBLEDORE_LAST_HIST_NUM:-}" ]]; then
        return
    fi
    _DUMBLEDORE_LAST_HIST_NUM="$hist_num"

    if [ -z "$cmd" ] || _dumbledore_should_skip "$cmd"; then
        return
    fi

    local ts
    ts="${EPOCHSECONDS:-$(date +%s)}"
    (dumbledore hook record --cmd "$cmd" --exit "$exit_code" --cwd "$PWD" --ts "$ts" >/dev/null 2>&1 &)
}

if [[ "$(declare -p PROMPT_COMMAND 2>/dev/null)" == "declare -a"* ]]; then
    if [[ " ${PROMPT_COMMAND[*]} " != *" _dumbledore_precmd "* ]]; then
        PROMPT_COMMAND=("_dumbledore_precmd" "${PROMPT_COMMAND[@]}")
    fi
elif [[ "${PROMPT_COMMAND:-}" != *"_dumbledore_precmd"* ]]; then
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
    local ts="${EPOCHSECONDS:-$(date +%s)}"
    (dumbledore hook record --cmd "$*" --exit "$exit_code" --cwd "$PWD" --ts "$ts" --output-file "$tmpfile" >/dev/null 2>&1; rm -f "$tmpfile") &
    disown 2>/dev/null || true
    return "$exit_code"
}
