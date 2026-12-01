# Add to ~/.zshrc: eval "$(dumbledore hook print zsh)"

_dumbledore_should_skip() {
    local cmd="$1"
    case "$cmd" in
        dw|"dw "*|"dumbledore hook"*|"dumbledore fix"*) return 0 ;;
        *) return 1 ;;
    esac
}

_dumbledore_preexec() {
    _DUMBLEDORE_LAST_CMD="$1"
}

_dumbledore_precmd() {
    local exit_code=$?
    local cmd="${_DUMBLEDORE_LAST_CMD:-}"
    _DUMBLEDORE_LAST_CMD=""
    if [[ -n "$cmd" ]] && ! _dumbledore_should_skip "$cmd"; then
        local ts="${EPOCHSECONDS:-$(date +%s)}"
        dumbledore hook record --cmd "$cmd" --exit "$exit_code" --cwd "$PWD" --ts "$ts" >/dev/null 2>&1 &!
    fi
}

autoload -Uz add-zsh-hook
add-zsh-hook preexec _dumbledore_preexec
add-zsh-hook precmd _dumbledore_precmd

dw() {
    if [[ $# -eq 0 ]]; then
        echo "usage: dw <command...>" >&2
        return 2
    fi
    local tmpfile
    tmpfile="$(mktemp)"
    "$@" 2>&1 | tee "$tmpfile"
    local exit_code=${pipestatus[1]}
    (dumbledore hook record --cmd "$*" --exit "$exit_code" --cwd "$PWD" --output-file "$tmpfile" >/dev/null 2>&1; rm -f "$tmpfile") &!
    return "$exit_code"
}
