# Add to ~/.config/fish/config.fish: dumbledore hook print fish | source

function _dumbledore_should_skip
    set -l cmd $argv[1]
    string match -qr '^(dw($| )|dumbledore hook|dumbledore fix)' -- "$cmd"
end

function _dumbledore_postexec --on-event fish_postexec
    set -l exit_code $status
    set -l cmd $argv[1]
    if test -n "$cmd"; and not _dumbledore_should_skip "$cmd"
        set -l ts (date +%s)
        dumbledore hook record --cmd "$cmd" --exit "$exit_code" --cwd "$PWD" --ts "$ts" >/dev/null 2>&1 &
        disown 2>/dev/null; or true
    end
end

function dw
    if test (count $argv) -eq 0
        echo "usage: dw <command...>" >&2
        return 2
    end
    set -l tmpfile (mktemp)
    $argv 2>&1 | tee $tmpfile
    set -l exit_code $pipestatus[1]
    sh -c 'dumbledore hook record --cmd "$1" --exit "$2" --cwd "$3" --output-file "$4" >/dev/null 2>&1; rm -f "$4"' _ "$argv" "$exit_code" "$PWD" "$tmpfile" &
    disown 2>/dev/null; or true
    return $exit_code
end
