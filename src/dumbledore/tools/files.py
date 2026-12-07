from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from dumbledore.store.action_log import ActionLog, ActionRecord
from dumbledore.tools.base import Risk, Tool, ToolResult
from dumbledore.tools.paths import PathAccessError, validate_path
from dumbledore.tools.syntax import broken_note

MAX_WRITE_BYTES = 1_000_000
_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")


class UndoError(Exception):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_target(
    raw: str,
    allowed_roots: Sequence[Path],
    data_dir: Path | None,
    label: str,
) -> Path:
    expanded = Path(raw).expanduser()
    try:
        is_link = expanded.is_symlink()
    except OSError as exc:  # for example a parent folder we may not look into
        raise PathAccessError(
            f"{label} cannot be checked: {expanded} ({exc.strerror})"
        ) from exc
    if is_link:
        raise PathAccessError(f"{label} is a symlink, refusing: {expanded}")
    target = validate_path(raw, allowed_roots)
    # Never let a tool touch our own log or backups.
    if data_dir is not None and target.is_relative_to(data_dir.expanduser().resolve()):
        raise PathAccessError(f"{label} is inside Dumbledore's data folder: {target}")
    return target


def _backup_original(path: Path, backup_dir: Path) -> tuple[str, str]:
    token = uuid.uuid4().hex
    folder = backup_dir / token
    folder.mkdir(parents=True, mode=0o700)
    saved = folder / "original"
    shutil.copy2(path, saved)
    os.chmod(saved, 0o600)
    return token, sha256_file(saved)


def _place_new(tmp: Path, dst: Path) -> None:
    # link() fails if dst appears in the meantime, unlike rename().
    os.link(tmp, dst)
    tmp.unlink()


def _write_temp(parent: Path, data: bytes, mode: int) -> Path:
    fd, name = tempfile.mkstemp(dir=parent, prefix=".dumbledore-")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def _copy_temp(src: Path, parent: Path) -> Path:
    fd, name = tempfile.mkstemp(dir=parent, prefix=".dumbledore-")
    os.close(fd)
    tmp = Path(name)
    try:
        shutil.copy2(src, tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def _move_file(src: Path, dst: Path, *, overwrite: bool) -> None:
    try:
        if overwrite:
            os.replace(src, dst)
        else:
            os.link(src, dst)
            src.unlink()
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    # Different filesystem: copy next to the destination, then swap in.
    tmp = _copy_temp(src, dst.parent)
    try:
        if overwrite:
            os.replace(tmp, dst)
        else:
            _place_new(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    src.unlink()


class WriteFileArgs(BaseModel):
    path: str = Field(..., min_length=1)
    content: str
    overwrite: bool = False


class WriteFileTool(Tool[WriteFileArgs]):
    name = "write_file"
    description = (
        "Create a text file, or replace one when overwrite is true. "
        "The original is backed up so the change can be undone."
    )
    args_model = WriteFileArgs
    risk = Risk.WRITE

    def __init__(self, allowed_roots: Sequence[Path], data_dir: Path) -> None:
        self._allowed_roots = list(allowed_roots)
        self._data_dir = Path(data_dir)

    async def run(self, args: WriteFileArgs) -> ToolResult:
        data = args.content.encode("utf-8")
        if len(data) > MAX_WRITE_BYTES:
            return ToolResult(ok=False, error="Content is larger than 1 MB, refusing")
        try:
            target = _check_target(
                args.path, self._allowed_roots, self._data_dir, "Path"
            )
        except PathAccessError as exc:
            return ToolResult(ok=False, error=str(exc))

        if not target.parent.is_dir():
            return ToolResult(
                ok=False, error=f"Parent folder does not exist: {target.parent}"
            )
        if target.is_dir():
            return ToolResult(ok=False, error=f"Path is a directory: {target}")
        existed = target.exists()
        if existed and not args.overwrite:
            return ToolResult(
                ok=False,
                error=f"{target} already exists; set overwrite to replace it",
            )

        try:
            token = backup_sha = None
            mode = 0o644
            if existed:
                token, backup_sha = _backup_original(target, self._data_dir / "backups")
                mode = target.stat().st_mode & 0o7777
            tmp = _write_temp(target.parent, data, mode)
            try:
                if existed:
                    os.replace(tmp, target)
                else:
                    _place_new(tmp, target)
            except FileExistsError:
                tmp.unlink(missing_ok=True)
                return ToolResult(ok=False, error=f"{target} appeared meanwhile")
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        except OSError as exc:
            return ToolResult(ok=False, error=f"Failed to write {target}: {exc}")

        undo = {
            "kind": "write",
            "path": str(target),
            "existed": existed,
            "backup": token,
            "backup_sha": backup_sha,
            "after_sha": hashlib.sha256(data).hexdigest(),
        }
        verb = "Replaced" if existed else "Created"
        return ToolResult(
            ok=True,
            output=f"{verb} {target} ({len(data)} bytes)"
            + broken_note(target, args.content),
            undo=undo,
        )


class MoveFileArgs(BaseModel):
    src: str = Field(..., min_length=1)
    dst: str = Field(..., min_length=1)
    overwrite: bool = False


class MoveFileTool(Tool[MoveFileArgs]):
    name = "move_file"
    description = "Move or rename a single file. Can be undone."
    args_model = MoveFileArgs
    risk = Risk.WRITE

    def __init__(self, allowed_roots: Sequence[Path], data_dir: Path) -> None:
        self._allowed_roots = list(allowed_roots)
        self._data_dir = Path(data_dir)

    async def run(self, args: MoveFileArgs) -> ToolResult:
        try:
            src = _check_target(args.src, self._allowed_roots, self._data_dir, "Source")
            dst = _check_target(
                args.dst, self._allowed_roots, self._data_dir, "Destination"
            )
        except PathAccessError as exc:
            return ToolResult(ok=False, error=str(exc))

        if not src.is_file():
            return ToolResult(ok=False, error=f"Source is not a regular file: {src}")
        if src == dst:
            return ToolResult(ok=False, error="Source and destination are the same")
        if dst.is_dir():
            return ToolResult(
                ok=False, error=f"Destination is a directory, give a file path: {dst}"
            )
        if not dst.parent.is_dir():
            return ToolResult(
                ok=False, error=f"Destination folder does not exist: {dst.parent}"
            )
        dst_exists = dst.exists()
        if dst_exists and not args.overwrite:
            return ToolResult(
                ok=False, error=f"{dst} already exists; set overwrite to replace it"
            )

        try:
            token = backup_sha = None
            if dst_exists:
                token, backup_sha = _backup_original(dst, self._data_dir / "backups")
            moved_sha = sha256_file(src)
            _move_file(src, dst, overwrite=dst_exists)
        except FileExistsError:
            return ToolResult(ok=False, error=f"{dst} appeared meanwhile")
        except OSError as exc:
            return ToolResult(ok=False, error=f"Failed to move {src}: {exc}")

        undo = {
            "kind": "move",
            "src": str(src),
            "dst": str(dst),
            "after_sha": moved_sha,
            "backup": token,
            "backup_sha": backup_sha,
        }
        return ToolResult(ok=True, output=f"Moved {src} -> {dst}", undo=undo)


def _backup_file(backup_dir: Path, token: object, expected_sha: object) -> Path:
    if not isinstance(token, str) or not _TOKEN_RE.match(token):
        raise UndoError("Backup reference in the log is invalid")
    saved = backup_dir / token / "original"
    if not saved.is_file():
        raise UndoError("The backup file is missing, cannot restore")
    if sha256_file(saved) != expected_sha:
        raise UndoError("The backup file was modified, refusing to restore it")
    return saved


def _validated(raw: object, allowed_roots: Sequence[Path], data_dir: Path) -> Path:
    if not isinstance(raw, str):
        raise UndoError("Undo data in the log is invalid")
    try:
        return _check_target(raw, allowed_roots, data_dir, "Path")
    except PathAccessError as exc:
        raise UndoError(str(exc)) from exc


def _restore_over(saved: Path, target: Path) -> None:
    tmp = _copy_temp(saved, target.parent)
    try:
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def undo_action(
    log: ActionLog,
    action_id: int,
    allowed_roots: Sequence[Path],
) -> str:
    record: ActionRecord | None = log.get(action_id)
    if record is None:
        raise UndoError(f"No action with id {action_id}")
    if record.undone_at is not None:
        raise UndoError(f"Action {action_id} was already undone")
    if not record.undo_json:
        raise UndoError(f"Action {action_id} ({record.tool}) cannot be undone")
    try:
        undo = json.loads(record.undo_json)
    except ValueError as exc:
        raise UndoError("Undo data in the log is corrupt") from exc

    data_dir = log.data_dir
    backups = log.backup_dir
    kind = undo.get("kind")
    try:
        if kind == "write":
            message = _undo_write(undo, allowed_roots, data_dir, backups)
        elif kind == "move":
            message = _undo_move(undo, allowed_roots, data_dir, backups)
        else:
            raise UndoError("Unknown undo type in the log")
    except OSError as exc:
        raise UndoError(f"Undo failed: {exc}") from exc

    if not log.mark_undone(action_id):
        raise UndoError(f"Action {action_id} was already undone")
    log.record(
        tool="undo",
        args={"id": action_id},
        risk=Risk.WRITE.value,
        decision="ask",
        approved=True,
        ok=True,
        summary=message,
    )
    return message


def _undo_write(
    undo: dict[str, object], roots: Sequence[Path], data_dir: Path, backups: Path
) -> str:
    target = _validated(undo.get("path"), roots, data_dir)
    if not target.is_file():
        raise UndoError(f"{target} is missing or changed since, refusing to undo")
    if sha256_file(target) != undo.get("after_sha"):
        raise UndoError(f"{target} changed since the action, refusing to undo")
    if undo.get("existed"):
        saved = _backup_file(backups, undo.get("backup"), undo.get("backup_sha"))
        _restore_over(saved, target)
        return f"Restored the previous contents of {target}"
    target.unlink()
    return f"Removed {target} (it was created by the action)"


def _undo_move(
    undo: dict[str, object], roots: Sequence[Path], data_dir: Path, backups: Path
) -> str:
    src = _validated(undo.get("src"), roots, data_dir)
    dst = _validated(undo.get("dst"), roots, data_dir)
    if not dst.is_file():
        raise UndoError(f"{dst} is missing, refusing to undo")
    if sha256_file(dst) != undo.get("after_sha"):
        raise UndoError(f"{dst} changed since the move, refusing to undo")
    if src.exists():
        raise UndoError(f"{src} already exists, refusing to overwrite it")
    if not src.parent.is_dir():
        raise UndoError(f"Folder no longer exists: {src.parent}")
    saved = None
    if undo.get("backup"):
        saved = _backup_file(backups, undo.get("backup"), undo.get("backup_sha"))
    _move_file(dst, src, overwrite=False)
    if saved is not None:
        tmp = _copy_temp(saved, dst.parent)
        try:
            _place_new(tmp, dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return f"Moved {dst} back to {src}"
