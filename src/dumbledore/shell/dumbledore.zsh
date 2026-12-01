# Add to ~/.zshrc: eval "$(dumbledore hook print zsh)"

_dumbledore_preexec() {
    _DUMBLEDORE_LAST_CMD="$1"
}

_dumbledore_precmd() {
    local exit_code=$?
    if [[ -n "${_DUMBLEDORE_LAST_CMD:-}" ]]; then
        dumbledore hook record --cmd "$_DUMBLEDORE_LAST_CMD" --exit "$exit_code" --cwd "$PWD" >/dev/null 2>&1 || true
        _DUMBLEDORE_LAST_CMD=""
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
    dumbledore hook record --cmd "$*" --exit "$exit_code" --cwd "$PWD" --output-file "$tmpfile" >/dev/null 2>&1 || true
    rm -f "$tmpfile"
    return "$exit_code"
}
