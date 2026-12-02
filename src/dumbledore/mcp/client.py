from __future__ import annotations

import asyncio
import atexit
import itertools
import json
import os
import signal
import time
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

from dumbledore import __version__

PROTOCOL_VERSION = "2024-11-05"
MAX_LINE = 4_000_000
INIT_TIMEOUT = 20.0
CALL_TIMEOUT = 60.0
MAX_PAGES = 5

_LIVE: set[int] = set()


class McpError(Exception):
    pass


def _reap(pid: int) -> None:
    """Collect a finished server so it does not linger as a zombie (the event loop that
    started it may already be gone, so asyncio cannot do this for us)."""
    for _ in range(20):
        try:
            done, _status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return  # already collected
        if done:
            return
        time.sleep(0.05)


_CONNECTIONS: weakref.WeakSet[McpConnection] = weakref.WeakSet()


async def shutdown_all() -> None:
    """Stop every server started in this event loop. Called when an agent run ends,
    so no helper program outlives the request that needed it."""
    for connection in list(_CONNECTIONS):
        await connection.close()


def _kill_all() -> None:
    for pid in list(_LIVE):
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    _LIVE.clear()


atexit.register(_kill_all)


def clean_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """A small environment for a server: no inherited tokens, only what was granted."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER"}
    }
    env.update(extra or {})
    return env


class McpConnection:
    """One MCP server over stdio: newline-delimited JSON-RPC 2.0."""

    def __init__(
        self,
        argv: Sequence[str],
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
    ) -> None:
        self.argv = list(argv)
        self._env = clean_env(env)
        self._cwd = cwd
        self._proc: asyncio.subprocess.Process | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ids = itertools.count(1)
        self._lock = asyncio.Lock()
        self.server_info: dict[str, Any] = {}
        _CONNECTIONS.add(self)

    @property
    def running(self) -> bool:
        return (
            self._proc is not None
            and self._proc.returncode is None
            and self._loop is asyncio.get_running_loop()
        )

    async def start(self) -> None:
        if self.running:
            return
        await self.close()  # a process left over from another event loop
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self.argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=self._env,
                cwd=self._cwd,
                start_new_session=True,
                limit=MAX_LINE,
            )
        except OSError as exc:
            raise McpError(f"Could not start {self.argv[0]}: {exc}") from exc
        self._loop = asyncio.get_running_loop()
        _LIVE.add(self._proc.pid)
        self._lock = asyncio.Lock()
        try:
            result = await self._request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "dumbledore", "version": __version__},
                },
                INIT_TIMEOUT,
            )
            self.server_info = (
                result.get("serverInfo", {}) if isinstance(result, dict) else {}
            )
            await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        _LIVE.discard(proc.pid)
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                await asyncio.wait_for(proc.wait(), 2.0)
            except (TimeoutError, RuntimeError):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        _reap(proc.pid)

    async def _send(self, message: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            await self._proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise McpError("The server closed the connection") from exc

    async def _request(
        self, method: str, params: dict[str, Any] | None, timeout: float
    ) -> Any:
        assert self._proc is not None and self._proc.stdout is not None
        request_id = next(self._ids)
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        await self._send(message)
        try:
            return await asyncio.wait_for(self._read_response(request_id), timeout)
        except TimeoutError:
            raise McpError(
                f"The server did not answer {method} within {timeout:g}s"
            ) from None

    async def _read_response(self, request_id: int) -> Any:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            try:
                line = await self._proc.stdout.readline()
            except (ValueError, asyncio.LimitOverrunError) as exc:
                raise McpError("The server sent a message that is too large") from exc
            if not line:
                raise McpError("The server stopped before answering")
            try:
                message = json.loads(line)
            except ValueError:
                continue  # servers sometimes print stray text; ignore it
            if not isinstance(message, dict):
                continue
            if message.get("id") == request_id and (
                "result" in message or "error" in message
            ):
                if "error" in message:
                    error = message["error"]
                    text = (
                        error.get("message", "error")
                        if isinstance(error, dict)
                        else str(error)
                    )
                    raise McpError(f"The server reported an error: {str(text)[:300]}")
                return message.get("result")
            if "method" in message and "id" in message:
                # The server is asking us for something (sampling, roots, ...). We offer none.
                if message["method"] == "ping":
                    await self._send(
                        {"jsonrpc": "2.0", "id": message["id"], "result": {}}
                    )
                else:
                    await self._send(
                        {
                            "jsonrpc": "2.0",
                            "id": message["id"],
                            "error": {"code": -32601, "message": "Not supported"},
                        }
                    )

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = CALL_TIMEOUT,
    ) -> Any:
        async with self._lock:
            await self.start()
            return await self._request(method, params, timeout)

    async def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(MAX_PAGES):
            result = await self.request(
                "tools/list", {"cursor": cursor} if cursor else {}, INIT_TIMEOUT
            )
            if not isinstance(result, dict):
                raise McpError("The server gave a malformed tool list")
            tools.extend(t for t in result.get("tools", []) if isinstance(t, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    async def call_tool(
        self, name: str, arguments: dict[str, Any], timeout: float = CALL_TIMEOUT
    ) -> dict[str, Any]:
        result = await self.request(
            "tools/call", {"name": name, "arguments": arguments}, timeout
        )
        if not isinstance(result, dict):
            raise McpError("The server gave a malformed result")
        return result
