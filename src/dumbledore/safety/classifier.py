from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from dumbledore.tools.paths import expand_user, is_sensitive_path


class SafetyLevel(str, Enum):
    SAFE = "safe"
    ASK = "ask"
    BLOCK = "block"


_LEVEL_RANK = {
    SafetyLevel.SAFE: 0,
    SafetyLevel.ASK: 1,
    SafetyLevel.BLOCK: 2,
}


class Verdict(BaseModel):
    level: SafetyLevel
    reasons: list[str] = Field(default_factory=list)
    segments: list[str] = Field(default_factory=list)


_FORK_BOMB_RE = re.compile(
    r":\s*\(\s*\)\s*\{.*:\s*\|\s*:.*\}|(\w+)\s*\(\s*\)\s*\{.*\1\s*\|\s*\1",
    re.DOTALL,
)
_CMD_SUB_RE = re.compile(r"\$\(([^()]+)\)|`([^`]+)`")
_PROC_SUB_RE = re.compile(r"[<>]\(([^()]+)\)")
_BLOCK_DEVICE_RE = re.compile(
    r"^/dev/(sd[a-z]+\d*|nvme\d+n\d+(?:p\d+)?|mmcblk\d+(?:p\d+)?|vd[a-z]+\d*|hd[a-z]+\d*|loop\d+)$"
)

_SHELL_INTERPRETERS = {"sh", "bash", "zsh", "dash", "ksh", "python", "python3"}
_NETWORK_FETCHERS = {"curl", "wget"}
_EXFIL_TOOLS = {"curl", "wget", "nc", "ncat", "netcat", "scp", "rsync", "socat"}
_PRIV_ESCALATION = {"sudo", "doas", "su"}
# Commands that print or copy a file's contents. Aimed at a secret file they would
# hand its contents to the model, which the file tools already refuse to do.
_SECRET_READERS = {
    "cat", "tac", "head", "tail", "less", "more", "bat", "nl", "paste",
    "grep", "egrep", "fgrep", "rg", "ag", "sed", "awk", "cut", "sort", "uniq",
    "xxd", "od", "strings", "base64", "cp", "tar", "zip", "gzip", "bzip2", "xz",
}  # fmt: skip

_TOP_LEVEL_SYSTEM_DIRS = {
    "/home",
    "/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/var",
    "/boot",
    "/root",
    "/opt",
    "/srv",
    "/sys",
    "/proc",
    "/dev",
}

_PKG_MANAGERS = {
    "apt",
    "apt-get",
    "pacman",
    "yay",
    "paru",
    "dnf",
    "yum",
    "zypper",
    "pip",
    "pip3",
    "npm",
    "yarn",
    "pnpm",
    "cargo",
    "brew",
    "snap",
    "flatpak",
}
_PKG_MUTATE_SUBCMDS = {
    "install",
    "remove",
    "uninstall",
    "upgrade",
    "update",
    "purge",
    "autoremove",
    "add",
    "del",
}
_SYSTEMCTL_MUTATE = {
    "start",
    "stop",
    "restart",
    "reload",
    "enable",
    "disable",
    "mask",
    "unmask",
}

# Explicit per-command safe flag allowlists (short single-letter flags or exact long flags).
_SIMPLE_SAFE_FLAGS: dict[str, tuple[set[str], set[str]]] = {
    "ls": (set("laAhSrRt1F"), {"--all", "--almost-all", "--human-readable"}),
    "pwd": (set("LP"), set()),
    "whoami": (set(), set()),
    "uname": (set("asnrvmpio"), {"--all"}),
    "id": (set("ugnG"), set()),
    "which": (set("a"), set()),
    "df": (set("hHTi"), {"--human-readable"}),
    "du": (set("shc"), {"--human-readable", "--summarize"}),
    "wc": (set("lwc"), {"--lines", "--words", "--bytes", "--chars"}),
    "stat": (set("c"), set()),
    "file": (set("biL"), {"--brief", "--mime-type"}),
    "head": (set("nc"), {"--lines", "--bytes"}),
    "tail": (set("ncf"), {"--lines", "--bytes", "--follow"}),
    "cat": (set("nEb"), {"--number"}),
}

_SAFE_PS_ARGS = {"aux", "-ef", "-e", "-f", "-el", "ax", "-aux"}
_GREP_SHORT_FLAGS = set("inrRlcvwFEHhABC")
_GREP_LONG_FLAGS = {"--include", "--exclude", "--color", "--line-number", "--recursive"}
_SORT_SHORT_FLAGS = set("rnukthVfb")
_UNIQ_SHORT_FLAGS = set("cdui")
_FIND_SAFE_FLAGS = {
    "-name",
    "-iname",
    "-path",
    "-type",
    "-maxdepth",
    "-mindepth",
    "-size",
    "-mtime",
    "-mmin",
    "-empty",
    "-print",
    "-print0",
    "-not",
    "-and",
    "-or",
}
_GIT_SAFE_FLAGS = {
    "--oneline",
    "--stat",
    "--shortstat",
    "--name-only",
    "--name-status",
    "--cached",
    "--staged",
    "--graph",
    "--decorate",
    "--abbrev-commit",
    "--no-pager",
    "--short",
    "-s",
    "-p",
    "-n",
}
_GIT_BRANCH_SAFE_FLAGS = {
    "--list",
    "-l",
    "-a",
    "--all",
    "-r",
    "--remotes",
    "-v",
    "-vv",
    "--show-current",
}


class _RawScan(BaseModel):
    has_expansion: bool = False
    has_proc_sub: bool = False
    has_unquoted_glob: bool = False
    has_brace_expansion: bool = False
    has_redirect: bool = False
    block_device_redirect: str | None = None


def _worst_level(a: SafetyLevel, b: SafetyLevel) -> SafetyLevel:
    return a if _LEVEL_RANK[a] >= _LEVEL_RANK[b] else b


def _scan_raw_constructs(segment: str) -> _RawScan:
    scan = _RawScan()
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(segment)

    while i < n:
        ch = segment[i]
        if escaped:
            escaped = False
            i += 1
            continue

        if ch == "\\" and not in_single:
            escaped = True
            i += 1
            continue

        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue

        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue

        if not in_single and ch in ("$", "`"):
            scan.has_expansion = True

        if not in_single and not in_double:
            if segment.startswith("<(", i) or segment.startswith(">(", i):
                scan.has_proc_sub = True
                i += 2
                continue

            if ch == ">":
                scan.has_redirect = True
                j = i + 2 if segment.startswith(">>", i) else i + 1
                while j < n and segment[j].isspace():
                    j += 1
                k = j
                while (
                    k < n
                    and not segment[k].isspace()
                    and segment[k] not in (";", "|", "&")
                ):
                    k += 1
                target = segment[j:k].strip("'\"")
                if _BLOCK_DEVICE_RE.match(target):
                    scan.block_device_redirect = target
                i = max(i + 1, k)
                continue

            if ch in ("*", "?", "[", "]"):
                scan.has_unquoted_glob = True

            if ch == "{":
                close = segment.find("}", i + 1)
                if close != -1:
                    inner = segment[i + 1 : close]
                    if "," in inner or ".." in inner:
                        scan.has_brace_expansion = True

        i += 1

    return scan


def _split_segments(command: str) -> list[tuple[str, str]]:
    """Split a shell command into (segment, trailing_operator) pairs."""
    segments: list[tuple[str, str]] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    in_backtick = False
    paren_depth = 0
    escaped = False
    i = 0
    n = len(command)

    while i < n:
        ch = command[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue

        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue

        if ch == "'" and not in_double and not in_backtick:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue

        if ch == '"' and not in_single and not in_backtick:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue

        if ch == "`" and not in_single:
            in_backtick = not in_backtick
            buf.append(ch)
            i += 1
            continue

        if not in_single and not in_backtick:
            if command.startswith(("$(", "<(", ">("), i):
                paren_depth += 1
                buf.append(command[i : i + 2])
                i += 2
                continue
            if ch == ")" and paren_depth > 0:
                paren_depth -= 1
                buf.append(ch)
                i += 1
                continue

        if not in_single and not in_double and not in_backtick and paren_depth == 0:
            if command.startswith("&&", i) or command.startswith("||", i):
                seg = "".join(buf).strip()
                if seg:
                    segments.append((seg, command[i : i + 2]))
                buf.clear()
                i += 2
                continue
            if ch in (";", "|", "&", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append((seg, ch))
                buf.clear()
                i += 1
                continue

        buf.append(ch)
        i += 1

    tail = "".join(buf).strip()
    if tail:
        segments.append((tail, ""))
    return segments


def _base_cmd(token: str) -> str:
    return Path(token).name


def _is_critical_root_target(token: str) -> bool:
    raw = token.strip()
    if raw in (
        "/",
        "/*",
        "~",
        "~/",
        "~/*",
        "$HOME",
        "$HOME/",
        "$HOME/*",
        "${HOME}",
        "${HOME}/",
        "${HOME}/*",
    ):
        return True
    if raw.startswith(("${HOME}/", "$HOME/", "~/")):
        # Treat empty/globbed home targets as critical; specific subpaths like ~/x are not.
        suffix = raw.split("/", 1)[1]
        if suffix in ("", "*"):
            return True
    cleaned = raw.rstrip("/") or "/"
    return cleaned in _TOP_LEVEL_SYSTEM_DIRS or cleaned in (
        "/",
        "~",
        "$HOME",
        "${HOME}",
    )


def _has_recursive_flag(tokens: list[str]) -> bool:
    for tok in tokens:
        if tok == "--recursive":
            return True
        if (
            tok.startswith("-")
            and not tok.startswith("--")
            and ("r" in tok or "R" in tok)
        ):
            return True
    return False


def _has_force_flag(tokens: list[str]) -> bool:
    for tok in tokens:
        if tok == "--force":
            return True
        if tok.startswith("-") and not tok.startswith("--") and "f" in tok:
            return True
    return False


def _extract_embedded_commands(segment: str) -> list[str]:
    found: list[str] = []
    for regex in (_CMD_SUB_RE, _PROC_SUB_RE):
        for match in regex.finditer(segment):
            inner = match.group(1) or (
                match.group(2) if match.lastindex and match.lastindex >= 2 else None
            )
            if inner and inner.strip():
                found.append(inner.strip())
    return found


def _unwrap_iteratively(tokens: list[str]) -> tuple[list[str], str | None, list[str]]:
    """Unwrap wrappers iteratively until the command stops changing."""
    wrapper_reasons: list[str] = []
    current = list(tokens)

    for _ in range(16):
        if not current:
            return current, None, wrapper_reasons

        cmd = _base_cmd(current[0])
        rest = current[1:]

        if cmd in _PRIV_ESCALATION:
            wrapper_reasons.append(f"Privilege escalation via '{cmd}'")
            if cmd == "su" and "-c" in rest:
                idx = rest.index("-c")
                if idx + 1 < len(rest):
                    return [], rest[idx + 1], wrapper_reasons
            while rest and rest[0].startswith("-"):
                if rest[0] in ("-u", "-g", "-p", "-h", "-C") and len(rest) > 1:
                    rest = rest[2:]
                else:
                    rest = rest[1:]
            current = rest
            continue

        if cmd in ("command", "exec", "builtin", "nohup", "setsid"):
            while rest and rest[0].startswith("-"):
                if rest[0] == "-a" and len(rest) > 1:
                    rest = rest[2:]
                else:
                    rest = rest[1:]
            current = rest
            continue

        if cmd == "nice":
            while rest and rest[0].startswith("-"):
                if rest[0] in ("-n", "--adjustment") and len(rest) > 1:
                    rest = rest[2:]
                else:
                    rest = rest[1:]
            current = rest
            continue

        if cmd == "timeout":
            while rest and rest[0].startswith("-"):
                if (
                    rest[0] in ("-s", "-k", "--signal", "--kill-after")
                    and len(rest) > 1
                ):
                    rest = rest[2:]
                else:
                    rest = rest[1:]
            if rest:
                rest = rest[1:]  # duration argument
            current = rest
            continue

        if cmd == "stdbuf":
            while rest and rest[0].startswith("-"):
                if rest[0] in ("-i", "-o", "-e") and len(rest) > 1:
                    rest = rest[2:]
                else:
                    rest = rest[1:]
            current = rest
            continue

        if cmd == "env":
            while rest and (rest[0].startswith("-") or "=" in rest[0]):
                if rest[0] in ("-u", "-C", "--unset", "--chdir") and len(rest) > 1:
                    rest = rest[2:]
                else:
                    rest = rest[1:]
            current = rest
            continue

        if cmd == "xargs":
            while rest and rest[0].startswith("-"):
                if rest[0] in ("-I", "-n", "-P", "-d", "-L") and len(rest) > 1:
                    rest = rest[2:]
                else:
                    rest = rest[1:]
            current = rest
            continue

        if cmd in ("sh", "bash", "zsh", "dash", "ksh") and "-c" in rest:
            idx = rest.index("-c")
            if idx + 1 < len(rest):
                return [], rest[idx + 1], wrapper_reasons

        if cmd == "eval" and rest:
            return [], " ".join(rest), wrapper_reasons

        break

    return current, None, wrapper_reasons


def _is_system_secret_or_pseudo_path(raw: str) -> bool:
    expanded = expand_user(raw)
    try:
        resolved = expanded.resolve()
    except OSError:
        resolved = expanded

    for candidate in (expanded, resolved):
        s = str(candidate)
        if s == "/dev/null":
            continue
        if s == "/proc" or s.startswith("/proc/"):
            return True
        if s == "/sys" or s.startswith("/sys/"):
            return True
        if s == "/dev" or s.startswith("/dev/"):
            return True
        if s in ("/etc/shadow", "/etc/gshadow", "/etc/sudoers") or s.startswith(
            "/etc/sudoers.d/"
        ):
            return True
    return False


def _looks_like_path(token: str) -> bool:
    if not token or token.startswith("-"):
        return False
    return "/" in token or token.startswith(("~", "."))


def _outside_allowed_roots(
    raw: str, allowed_roots: Sequence[Path], cwd: Path | None = None
) -> bool:
    if not allowed_roots:
        return True
    try:
        candidate = expand_user(raw)
        if cwd is not None and not candidate.is_absolute():
            candidate = (
                cwd / candidate
            )  # relative paths mean "relative to where it runs"
        resolved = candidate.resolve()
    except OSError:
        return True
    resolved_roots = [expand_user(r).resolve() for r in allowed_roots]
    return not any(resolved.is_relative_to(root) for root in resolved_roots)


def _exists_here(token: str, cwd: Path | None) -> bool:
    try:
        return (cwd / token if cwd is not None else Path(token)).exists()
    except (OSError, ValueError):
        return False


def _tokens_touch_sensitive_path(tokens: list[str]) -> str | None:
    for tok in tokens:
        if tok.startswith("-"):
            if "@" in tok:
                candidate = tok.split("@", 1)[1]
                if candidate and is_sensitive_path(candidate):
                    return candidate
            continue
        candidate = tok.lstrip("@")
        if is_sensitive_path(candidate):
            return candidate
    return None


def _flags_in_allowlist(
    args: list[str],
    short_allowed: set[str],
    long_allowed: set[str],
) -> bool:
    for arg in args:
        if arg == "--" or not arg.startswith("-") or arg == "-":
            continue
        if arg.startswith("--"):
            flag = arg.split("=", 1)[0]
            if flag not in long_allowed:
                return False
        else:
            chars = arg[1:]
            if not chars:
                continue
            # Allow -n20 or -c10 style numeric suffixes when n/c is allowed.
            if chars[0] in short_allowed and chars[1:].isdigit():
                continue
            if not all(ch in short_allowed for ch in chars):
                return False
    return True


def _is_safe_command(cmd: str, args: list[str]) -> bool:
    if cmd in _SIMPLE_SAFE_FLAGS:
        short_ok, long_ok = _SIMPLE_SAFE_FLAGS[cmd]
        return _flags_in_allowlist(args, short_ok, long_ok)

    if cmd == "ps":
        return not args or all(a in _SAFE_PS_ARGS for a in args)

    if cmd in ("grep", "rg"):
        return _flags_in_allowlist(args, _GREP_SHORT_FLAGS, _GREP_LONG_FLAGS)

    if cmd == "sort":
        return _flags_in_allowlist(args, _SORT_SHORT_FLAGS, set())

    if cmd == "uniq":
        if not _flags_in_allowlist(args, _UNIQ_SHORT_FLAGS, set()):
            return False
        positional = [a for a in args if not a.startswith("-")]
        return len(positional) <= 1

    if cmd == "date":
        for a in args:
            if a in ("-u", "--utc", "--iso-8601") or a.startswith("+"):
                continue
            return False
        return True

    if cmd == "find":
        for a in args:
            if a.startswith("-") and a not in _FIND_SAFE_FLAGS:
                return False
        return True

    if cmd == "git":
        if not args or args[0].startswith("-"):
            return False
        sub = args[0]
        rest = args[1:]
        if sub == "branch":
            return all(a in _GIT_BRANCH_SAFE_FLAGS for a in rest)
        if sub in ("status", "log", "diff", "show"):
            filtered = [a for a in rest if not (a.startswith("-") and a[1:].isdigit())]
            return _flags_in_allowlist(filtered, set("spn"), _GIT_SAFE_FLAGS)
        return False

    return cmd == "echo"


def _classify_segment(
    segment: str,
    *,
    depth: int = 0,
) -> tuple[SafetyLevel, list[str], bool, str]:
    """Classify one segment; returns (level, reasons, touched_sensitive, unwrapped_cmd)."""
    if depth > 4:
        return SafetyLevel.ASK, ["Command nesting too deep to verify"], False, ""

    if _FORK_BOMB_RE.search(segment):
        return SafetyLevel.BLOCK, ["Fork bomb pattern detected"], False, ""

    scan = _scan_raw_constructs(segment)
    if scan.block_device_redirect is not None:
        return (
            SafetyLevel.BLOCK,
            [f"Redirecting output to block device '{scan.block_device_redirect}'"],
            False,
            "",
        )

    level = SafetyLevel.SAFE
    reasons: list[str] = []
    touched_sensitive = False

    embedded_cmds = _extract_embedded_commands(segment)
    for embedded in embedded_cmds:
        sub_verdict = _classify_command_internal(embedded, depth=depth + 1)
        level = _worst_level(level, sub_verdict.level)
        reasons.extend(sub_verdict.reasons)

    try:
        tokens = shlex.split(segment, posix=True)
    except ValueError:
        return SafetyLevel.ASK, ["Could not parse shell syntax"], False, ""

    if not tokens:
        return level, reasons, False, ""

    unwrapped, nested_cmd, wrapper_reasons = _unwrap_iteratively(tokens)
    if wrapper_reasons:
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.extend(wrapper_reasons)

    if nested_cmd is not None:
        for embedded in _extract_embedded_commands(nested_cmd):
            emb_tokens = shlex.split(embedded, posix=True) if embedded else []
            if emb_tokens and _base_cmd(emb_tokens[0]) in _NETWORK_FETCHERS:
                return (
                    SafetyLevel.BLOCK,
                    ["Executing downloaded script in subshell"],
                    False,
                    "",
                )
        sub_verdict = _classify_command_internal(nested_cmd, depth=depth + 1)
        level = _worst_level(level, sub_verdict.level)
        reasons.extend(sub_verdict.reasons)
        return level, reasons, False, ""

    tokens = unwrapped
    if not tokens:
        return level, reasons, False, ""

    cmd = _base_cmd(tokens[0])
    args = tokens[1:]

    # Block interpreter executing a curl/wget subshell or process substitution.
    if cmd in (_SHELL_INTERPRETERS | {"source", "."}) and embedded_cmds:
        for embedded in embedded_cmds:
            emb_tokens = shlex.split(embedded, posix=True) if embedded else []
            if emb_tokens and _base_cmd(emb_tokens[0]) in _NETWORK_FETCHERS:
                return (
                    SafetyLevel.BLOCK,
                    [f"Executing downloaded script via '{cmd}'"],
                    False,
                    cmd,
                )

    for tok in tokens:
        if _BLOCK_DEVICE_RE.match(tok):
            return SafetyLevel.BLOCK, [f"Targets block device '{tok}'"], False, cmd

    sensitive_hit = _tokens_touch_sensitive_path(args)
    if sensitive_hit is not None:
        touched_sensitive = True
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"Touches sensitive path: {sensitive_hit}")

    # Direct BLOCK rules
    if cmd == "rm" and _has_recursive_flag(args):
        for arg in args:
            if not arg.startswith("-") and _is_critical_root_target(arg):
                return (
                    SafetyLevel.BLOCK,
                    [f"Recursive rm on critical path '{arg}'"],
                    touched_sensitive,
                    cmd,
                )

    if cmd.startswith("mkfs"):
        return (
            SafetyLevel.BLOCK,
            [f"Filesystem format command '{cmd}'"],
            touched_sensitive,
            cmd,
        )

    if cmd == "dd":
        for arg in args:
            if arg.startswith("of=") and _BLOCK_DEVICE_RE.match(arg[3:]):
                return (
                    SafetyLevel.BLOCK,
                    [f"dd writing to block device '{arg[3:]}'"],
                    touched_sensitive,
                    cmd,
                )

    if cmd in ("chmod", "chown") and _has_recursive_flag(args):
        for arg in args:
            if not arg.startswith("-") and _is_critical_root_target(arg):
                return (
                    SafetyLevel.BLOCK,
                    [f"Recursive {cmd} on critical path '{arg}'"],
                    touched_sensitive,
                    cmd,
                )

    if cmd == "find" and "-delete" in args:
        for arg in args:
            if not arg.startswith("-") and _is_critical_root_target(arg):
                return (
                    SafetyLevel.BLOCK,
                    [f"find -delete on critical path '{arg}'"],
                    touched_sensitive,
                    cmd,
                )

    if cmd in _SECRET_READERS and sensitive_hit is not None:
        return (
            SafetyLevel.BLOCK,
            [
                (
                    f"'{cmd}' on sensitive path '{sensitive_hit}' would show a secret "
                    "to the model; open it yourself instead"
                )
            ],
            True,
            cmd,
        )

    if cmd in _EXFIL_TOOLS and sensitive_hit is not None:
        return (
            SafetyLevel.BLOCK,
            [f"Network tool '{cmd}' with sensitive path '{sensitive_hit}'"],
            True,
            cmd,
        )

    # Raw shell expansion / redirect checks block SAFE classification.
    if (
        scan.has_expansion
        or scan.has_proc_sub
        or scan.has_unquoted_glob
        or scan.has_brace_expansion
        or scan.has_redirect
    ):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append("Shell expansion or redirection cannot be verified as safe")
        return level, reasons, touched_sensitive, cmd

    # Explicit ASK reasons for common mutating commands
    if cmd == "rm":
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append("File removal requires approval")
        return level, reasons, touched_sensitive, cmd

    if cmd in ("mv", "cp", "tee"):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"'{cmd}' may write or overwrite files")
        return level, reasons, touched_sensitive, cmd

    if cmd in _PKG_MANAGERS and any(a in _PKG_MUTATE_SUBCMDS for a in args):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"Package manager state change via '{cmd}'")
        return level, reasons, touched_sensitive, cmd

    if cmd in ("kill", "pkill", "killall"):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"Process termination via '{cmd}'")
        return level, reasons, touched_sensitive, cmd

    if cmd == "systemctl" and any(a in _SYSTEMCTL_MUTATE for a in args):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append("Systemd service state change")
        return level, reasons, touched_sensitive, cmd

    if _is_safe_command(cmd, args):
        for arg in args:
            if _looks_like_path(arg) and _is_system_secret_or_pseudo_path(arg):
                return (
                    SafetyLevel.ASK,
                    reasons + [f"Touches restricted system path: {arg}"],
                    touched_sensitive,
                    cmd,
                )
        return level, reasons, touched_sensitive, cmd

    level = _worst_level(level, SafetyLevel.ASK)
    reasons.append(f"Command '{cmd}' is not in the safe allowlist")
    return level, reasons, touched_sensitive, cmd


def _classify_command_internal(
    command: str,
    *,
    depth: int = 0,
    allowed_roots: Sequence[Path] | None = None,
    cwd: Path | None = None,
) -> Verdict:
    stripped = command.strip()
    if not stripped:
        return Verdict(level=SafetyLevel.ASK, reasons=["Empty command"], segments=[])

    if _FORK_BOMB_RE.search(stripped):
        return Verdict(
            level=SafetyLevel.BLOCK,
            reasons=["Fork bomb pattern detected"],
            segments=[stripped],
        )

    pairs = _split_segments(stripped)
    if not pairs:
        return Verdict(
            level=SafetyLevel.ASK,
            reasons=["Could not parse command segments"],
            segments=[],
        )

    overall = SafetyLevel.SAFE
    reasons: list[str] = []
    segment_texts: list[str] = []

    pipe_fetcher = False
    pipe_sensitive = False

    for seg, op in pairs:
        segment_texts.append(seg)
        seg_level, seg_reasons, seg_sensitive, cmd = _classify_segment(seg, depth=depth)
        overall = _worst_level(overall, seg_level)
        reasons.extend(seg_reasons)

        if pipe_fetcher and cmd in _SHELL_INTERPRETERS:
            overall = SafetyLevel.BLOCK
            reasons.append(f"Piping network download into '{cmd}'")

        if pipe_sensitive and cmd in _EXFIL_TOOLS:
            overall = SafetyLevel.BLOCK
            reasons.append(f"Piping sensitive file into '{cmd}'")

        if op == "|":
            pipe_fetcher = pipe_fetcher or (cmd in _NETWORK_FETCHERS)
            pipe_sensitive = pipe_sensitive or seg_sensitive
        else:
            pipe_fetcher = False
            pipe_sensitive = False

        if allowed_roots is not None and overall == SafetyLevel.SAFE:
            try:
                seg_tokens = shlex.split(seg, posix=True)
            except ValueError:
                seg_tokens = []
            for tok in seg_tokens[1:]:
                if tok.startswith("-") and "=" not in tok:
                    continue
                # A bare name such as "link" can be a symlink that leads out of the
                # project, so existing files are checked as well as path-looking words.
                is_path = _looks_like_path(tok) or _exists_here(tok, cwd)
                if is_path and _outside_allowed_roots(tok, allowed_roots, cwd):
                    overall = SafetyLevel.ASK
                    reasons.append(f"Path outside allowed folders: {tok}")
                    break

    deduped = list(dict.fromkeys(reasons))
    return Verdict(level=overall, reasons=deduped, segments=segment_texts)


def classify(
    command: str,
    allowed_roots: Sequence[Path] | None = None,
    cwd: Path | None = None,
) -> Verdict:
    try:
        return _classify_command_internal(
            command, depth=0, allowed_roots=allowed_roots, cwd=cwd
        )
    except (RuntimeError, ValueError, OSError, RecursionError) as exc:
        # If the checker itself fails, the command is not verified: ask the user.
        return Verdict(
            level=SafetyLevel.ASK,
            reasons=[f"Could not verify this command ({type(exc).__name__})"],
        )
