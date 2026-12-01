from __future__ import annotations

import re
import shlex
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from dumbledore.tools.paths import is_sensitive_path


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
_REDIRECT_RE = re.compile(r"(?:>>?|\d+>>?)")
_BLOCK_DEVICE_RE = re.compile(r"^/dev/(sd[a-z]+\d*|nvme\d+n\d+(?:p\d+)?|mmcblk\d+(?:p\d+)?|vd[a-z]+\d*|hd[a-z]+\d*|loop\d+)$")

_SHELL_INTERPRETERS = {"sh", "bash", "zsh", "dash", "ksh", "python", "python3"}
_NETWORK_FETCHERS = {"curl", "wget"}
_EXFIL_TOOLS = {"curl", "wget", "nc", "ncat", "netcat", "scp", "rsync", "socat"}
_PRIV_ESCALATION = {"sudo", "doas", "su"}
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
_SAFE_READONLY_CMDS = {
    "ls",
    "cat",
    "head",
    "tail",
    "grep",
    "rg",
    "du",
    "df",
    "ps",
    "pwd",
    "whoami",
    "uname",
    "wc",
    "sort",
    "uniq",
    "which",
    "id",
    "date",
    "printenv",
    "stat",
    "file",
}
_SAFE_GIT_SUBCMDS = {"status", "log", "diff", "show", "branch"}
_FIND_DANGEROUS_FLAGS = {"-delete", "-exec", "-execdir", "-ok", "-okdir"}


def _worst_level(a: SafetyLevel, b: SafetyLevel) -> SafetyLevel:
    return a if _LEVEL_RANK[a] >= _LEVEL_RANK[b] else b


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
            if command.startswith("$(", i):
                paren_depth += 1
                buf.append("$(")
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
    cleaned = token.strip().rstrip("/") or "/"
    if token.strip() in ("/", "/*", "~", "~/", "$HOME", "${HOME}", "$HOME/", "${HOME}/"):
        return True
    return cleaned in ("/", "~", "$HOME", "${HOME}")


def _has_recursive_flag(tokens: list[str]) -> bool:
    for tok in tokens:
        if tok == "--recursive":
            return True
        if tok.startswith("-") and not tok.startswith("--") and ("r" in tok or "R" in tok):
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
    for match in _CMD_SUB_RE.finditer(segment):
        inner = match.group(1) or match.group(2)
        if inner and inner.strip():
            found.append(inner.strip())
    return found


def _unwrap_tokens(tokens: list[str]) -> tuple[list[str], str | None]:
    """Unwrap env/nohup/timeout/nice/xargs or sh -c / eval wrappers."""
    if not tokens:
        return tokens, None

    cmd = _base_cmd(tokens[0])
    if cmd in ("nohup", "nice"):
        rest = tokens[1:]
        while rest and rest[0].startswith("-"):
            if rest[0] in ("-n", "--adjustment") and len(rest) > 1:
                rest = rest[2:]
            else:
                rest = rest[1:]
        return rest, None

    if cmd == "timeout" and len(tokens) > 1:
        rest = tokens[1:]
        while rest and rest[0].startswith("-"):
            rest = rest[1:]
        if rest:
            rest = rest[1:]  # duration argument
        return rest, None

    if cmd == "env":
        rest = tokens[1:]
        while rest and (rest[0].startswith("-") or "=" in rest[0]):
            rest = rest[1:]
        return rest, None

    if cmd == "xargs":
        rest = tokens[1:]
        while rest and rest[0].startswith("-"):
            if rest[0] in ("-I", "-n", "-P", "-d", "-L") and len(rest) > 1:
                rest = rest[2:]
            else:
                rest = rest[1:]
        return rest, None

    if cmd in ("sh", "bash", "zsh") and len(tokens) >= 3 and "-c" in tokens[1:]:
        idx = tokens.index("-c")
        if idx + 1 < len(tokens):
            return [], tokens[idx + 1]

    if cmd == "eval" and len(tokens) > 1:
        return [], " ".join(tokens[1:])

    return tokens, None


def _tokens_touch_sensitive_path(tokens: list[str]) -> str | None:
    for tok in tokens:
        if tok.startswith("-"):
            # Check -d @/path or --data=@/path
            if "@" in tok:
                candidate = tok.split("@", 1)[1]
                if candidate and is_sensitive_path(candidate):
                    return candidate
            continue
        candidate = tok.lstrip("@")
        if is_sensitive_path(candidate):
            return candidate
    return None


def _classify_segment(
    segment: str,
    *,
    depth: int = 0,
) -> tuple[SafetyLevel, list[str], bool]:
    """Classify one command segment; returns (level, reasons, touched_sensitive)."""
    if depth > 4:
        return SafetyLevel.ASK, ["Command nesting too deep to verify"], False

    if _FORK_BOMB_RE.search(segment):
        return SafetyLevel.BLOCK, ["Fork bomb pattern detected"], False

    level = SafetyLevel.SAFE
    reasons: list[str] = []
    touched_sensitive = False

    # Recurse into $(...) and backtick substitutions first.
    for embedded in _extract_embedded_commands(segment):
        sub_verdict = _classify_command_internal(embedded, depth=depth + 1)
        level = _worst_level(level, sub_verdict.level)
        reasons.extend(sub_verdict.reasons)

    try:
        tokens = shlex.split(segment, posix=True)
    except ValueError:
        return SafetyLevel.ASK, ["Could not parse shell syntax"], False

    if not tokens:
        return level, reasons, False

    # Unwrap wrappers like env, nohup, timeout, nice, xargs, bash -c, eval.
    unwrapped, nested_cmd = _unwrap_tokens(tokens)
    if nested_cmd is not None:
        sub_verdict = _classify_command_internal(nested_cmd, depth=depth + 1)
        level = _worst_level(level, sub_verdict.level)
        reasons.extend(sub_verdict.reasons)
        return level, reasons, False

    tokens = unwrapped
    if not tokens:
        return level, reasons, False

    cmd = _base_cmd(tokens[0])
    args = tokens[1:]

    # Check redirects in the raw segment.
    has_redirect = bool(_REDIRECT_RE.search(segment))
    for tok in tokens:
        if _BLOCK_DEVICE_RE.match(tok):
            return SafetyLevel.BLOCK, [f"Targets block device {tok}"], False

    sensitive_hit = _tokens_touch_sensitive_path(args)
    if sensitive_hit is not None:
        touched_sensitive = True
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"Touches sensitive path: {sensitive_hit}")

    # Direct block rules
    if cmd == "rm" and _has_recursive_flag(args):
        for arg in args:
            if not arg.startswith("-") and _is_critical_root_target(arg):
                return (
                    SafetyLevel.BLOCK,
                    [f"Recursive rm on critical path '{arg}'"],
                    touched_sensitive,
                )

    if cmd.startswith("mkfs"):
        return SafetyLevel.BLOCK, [f"Filesystem format command '{cmd}'"], touched_sensitive

    if cmd == "dd":
        for arg in args:
            if arg.startswith("of=") and _BLOCK_DEVICE_RE.match(arg[3:]):
                return (
                    SafetyLevel.BLOCK,
                    [f"dd writing to block device '{arg[3:]}'"],
                    touched_sensitive,
                )

    if cmd in ("chmod", "chown") and _has_recursive_flag(args):
        for arg in args:
            if not arg.startswith("-") and _is_critical_root_target(arg):
                return (
                    SafetyLevel.BLOCK,
                    [f"Recursive {cmd} on critical path '{arg}'"],
                    touched_sensitive,
                )

    if cmd in _EXFIL_TOOLS and sensitive_hit is not None:
        return (
            SafetyLevel.BLOCK,
            [f"Network tool '{cmd}' with sensitive path '{sensitive_hit}'"],
            True,
        )

    # Ask rules
    if cmd in _PRIV_ESCALATION:
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"Privilege escalation via '{cmd}'")
        inner = [a for a in args if not a.startswith("-")]
        if inner:
            sub_verdict = _classify_command_internal(shlex.join(args), depth=depth + 1)
            level = _worst_level(level, sub_verdict.level)
            reasons.extend(sub_verdict.reasons)
        return level, reasons, touched_sensitive

    if cmd == "rm":
        if _has_recursive_flag(args) or _has_force_flag(args):
            level = _worst_level(level, SafetyLevel.ASK)
            reasons.append("Recursive or forced file removal")
        else:
            level = _worst_level(level, SafetyLevel.ASK)
            reasons.append("File removal requires approval")
        return level, reasons, touched_sensitive

    if cmd in ("mv", "cp"):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"'{cmd}' may overwrite files")
        return level, reasons, touched_sensitive

    if cmd == "tee" or has_redirect:
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append("Output redirection may write or overwrite files")
        return level, reasons, touched_sensitive

    if cmd in _PKG_MANAGERS and any(a in _PKG_MUTATE_SUBCMDS for a in args):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"Package manager state change via '{cmd}'")
        return level, reasons, touched_sensitive

    if cmd in ("kill", "pkill", "killall"):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"Process termination via '{cmd}'")
        return level, reasons, touched_sensitive

    if cmd == "systemctl" and any(a in _SYSTEMCTL_MUTATE for a in args):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append("Systemd service state change")
        return level, reasons, touched_sensitive

    if cmd in ("chmod", "chown"):
        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"Permission/ownership change via '{cmd}'")
        return level, reasons, touched_sensitive

    if cmd == "git" and args:
        sub = args[0]
        rest_args = args[1:]
        if sub == "push" and ("--force" in rest_args or "-f" in rest_args):
            level = _worst_level(level, SafetyLevel.ASK)
            reasons.append("Force git push")
            return level, reasons, touched_sensitive
        if sub == "reset" and "--hard" in rest_args:
            level = _worst_level(level, SafetyLevel.ASK)
            reasons.append("Destructive git reset --hard")
            return level, reasons, touched_sensitive
        if sub == "clean" and _has_force_flag(rest_args):
            level = _worst_level(level, SafetyLevel.ASK)
            reasons.append("Destructive git clean")
            return level, reasons, touched_sensitive
        if sub in _SAFE_GIT_SUBCMDS and not (
            sub == "branch" and any(f in rest_args for f in ("-D", "-d", "-m", "-M"))
        ):
            return level, reasons, touched_sensitive

        level = _worst_level(level, SafetyLevel.ASK)
        reasons.append(f"Git subcommand '{sub}' requires approval")
        return level, reasons, touched_sensitive

    if cmd == "find":
        if any(a in _FIND_DANGEROUS_FLAGS for a in args):
            level = _worst_level(level, SafetyLevel.ASK)
            reasons.append("find with -delete/-exec/-ok")
            return level, reasons, touched_sensitive
        return level, reasons, touched_sensitive

    if cmd == "echo":
        return level, reasons, touched_sensitive

    if cmd in _SAFE_READONLY_CMDS:
        return level, reasons, touched_sensitive

    level = _worst_level(level, SafetyLevel.ASK)
    reasons.append(f"Unrecognized or non-readonly command '{cmd}'")
    return level, reasons, touched_sensitive


def _classify_command_internal(command: str, *, depth: int = 0) -> Verdict:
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

    # Track pipeline state for curl|sh and sensitive-read|exfil patterns.
    pipe_fetcher = False
    pipe_sensitive = False

    for seg, op in pairs:
        segment_texts.append(seg)
        seg_level, seg_reasons, seg_sensitive = _classify_segment(seg, depth=depth)
        overall = _worst_level(overall, seg_level)
        reasons.extend(seg_reasons)

        try:
            tokens = shlex.split(seg, posix=True)
        except ValueError:
            tokens = []
        cmd = _base_cmd(tokens[0]) if tokens else ""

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

    # Deduplicate reasons while preserving order.
    deduped = list(dict.fromkeys(reasons))
    return Verdict(level=overall, reasons=deduped, segments=segment_texts)


def classify(command: str) -> Verdict:
    return _classify_command_internal(command, depth=0)
