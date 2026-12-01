# Add to ~/.config/fish/config.fish: dumbledore hook print fish | source

function _dumbledore_postexec --on-event fish_postexec
    set -l exit_code $status
    set -l cmd $argv[1]
    if test -n "$cmd"
        dumbledore hook record --cmd "$cmd" --exit "$exit_code" --cwd "$PWD" >/dev/null 2>&1; or true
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
    dumbledore hook record --cmd "$argv" --exit "$exit_code" --cwd "$PWD" --output-file "$tmpfile" >/dev/null 2>&1; or true
    rm -f $tmpfile
    return $exit_code
end
