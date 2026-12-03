"""Open a website in the user's browser: "open youtube", "search youtube for lofi".

Sites the user trusts open straight away, so a spoken request needs no keyboard. Anything else
asks first, and anything that is not an ordinary https link is refused. The tool only hands a
link to the desktop's own opener (no shell), and it never reads or types into a page.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import webbrowser
from collections.abc import Callable, Mapping, Sequence
from urllib.parse import quote_plus, urlparse

from pydantic import BaseModel, Field

from dumbledore.safety.classifier import SafetyLevel, Verdict
from dumbledore.tools.base import Risk, Tool, ToolResult

DEFAULT_SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "calendar": "https://calendar.google.com",
    "maps": "https://www.google.com/maps",
    "wikipedia": "https://www.wikipedia.org",
    "stackoverflow": "https://stackoverflow.com",
    "reddit": "https://www.reddit.com",
}
# Where a spoken search goes. {q} is filled with the URL-encoded words.
SEARCH_URLS: dict[str, str] = {
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "google": "https://www.google.com/search?q={q}",
    "github": "https://github.com/search?q={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "stackoverflow": "https://stackoverflow.com/search?q={q}",
    "maps": "https://www.google.com/maps/search/{q}",
}
MAX_QUERY = 200
_HOST_RE = re.compile(
    r"^[a-z0-9]([a-z0-9\-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9\-]{0,61}[a-z0-9])?)+$"
)
_CONTROL_RE = re.compile(r"[\x00-\x20\x7f-\x9f]")


def known_sites(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Built-in shortcuts plus the user's own, names in lower case."""
    sites = dict(DEFAULT_SITES)
    for name, url in (extra or {}).items():
        sites[name.strip().lower()] = url
    return sites


def _domain(host: str) -> str:
    return host.removeprefix("www.")


def trusted_domains(sites: Mapping[str, str], extra: Sequence[str] = ()) -> set[str]:
    """Domains that open without a question: the shortcuts' own, and any the user adds."""
    domains = set()
    for url in sites.values():
        host = (urlparse(url).hostname or "").lower()
        if host:
            domains.add(_domain(host))
    domains.update(_domain(d.strip().lower()) for d in extra if d.strip())
    return domains


def host_is_trusted(host: str, domains: set[str]) -> bool:
    host = _domain(host.lower())
    return any(host == d or host.endswith("." + d) for d in domains)


def _open_in_browser(url: str) -> bool:
    opener = shutil.which("xdg-open")
    if opener:
        try:
            subprocess.Popen(
                [opener, url],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            return False
        return True
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return bool(webbrowser.open(url))
    return False


class OpenSiteArgs(BaseModel):
    site: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="A site name such as 'youtube' or 'github', or an https link",
    )
    search: str | None = Field(
        default=None,
        max_length=MAX_QUERY,
        description="Words to search for on that site",
    )


class _Target(BaseModel):
    url: str | None = None
    host: str = ""
    error: str | None = None
    refuse: bool = (
        False  # not an ordinary https link: never opened, whatever the user says
    )


class OpenSiteTool(Tool[OpenSiteArgs]):
    name = "open_site"
    description = (
        "Open a website in the user's browser, optionally searching it "
        "(for example site='youtube', search='lofi music')."
    )
    args_model = OpenSiteArgs
    # Trusted sites are allowed outright; anything else is turned into a question by assess().
    risk = Risk.DRAFT

    def __init__(
        self,
        sites: Mapping[str, str] | None = None,
        trusted: Sequence[str] = (),
        opener: Callable[[str], bool] | None = None,
    ) -> None:
        self._sites = known_sites(sites)
        self._domains = trusted_domains(self._sites, trusted)
        self._open = opener or _open_in_browser

    def _target(self, args: OpenSiteArgs) -> _Target:
        site = args.site.strip()
        name = site.lower()
        query = (args.search or "").strip()
        if _CONTROL_RE.search(query):
            query = " ".join(query.split())
        if re.match(r"^[a-z][a-z0-9+.\-]*:", name) and not name.startswith(
            ("http://", "https://")
        ):
            return _Target(error="I only open https links.", refuse=True)
        if name in self._sites:
            if not query:
                return self._checked(self._sites[name])
            template = SEARCH_URLS.get(name)
            if template is None:
                return _Target(
                    error=f"I do not know how to search {name}; I can only open it."
                )
            return self._checked(template.format(q=quote_plus(query)))
        if query:
            return _Target(error="Searching works for the sites I know by name.")
        if not site.lower().startswith(("http://", "https://")) and "." in site:
            site = "https://" + site
        if not site.lower().startswith(("http://", "https://")):
            known = ", ".join(sorted(self._sites))
            return _Target(
                error=f"I do not know a site called {args.site!r}. I know: {known}."
            )
        return self._checked(site)

    def _checked(self, url: str) -> _Target:
        if _CONTROL_RE.search(url):
            return _Target(
                error="That link has characters I will not open.", refuse=True
            )
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https":
            return _Target(error="I only open https links.", refuse=True)
        if parsed.username or parsed.password:
            return _Target(
                error="I will not open a link that carries a login.", refuse=True
            )
        if not host or not host.isascii() or not _HOST_RE.match(host):
            return _Target(
                error="That does not look like a normal web address.", refuse=True
            )
        try:
            port = parsed.port
        except ValueError:
            return _Target(error="That link has a bad port.", refuse=True)
        return _Target(url=url, host=host if port in (None, 443) else f"{host}:{port}")

    def assess(self, args: OpenSiteArgs) -> Verdict | None:
        target = self._target(args)
        if target.refuse:
            return Verdict(level=SafetyLevel.BLOCK, reasons=[target.error or "refused"])
        if target.url is None:
            return None  # nothing to open: run() reports the problem
        if ":" in target.host or not host_is_trusted(target.host, self._domains):
            return Verdict(
                level=SafetyLevel.ASK,
                reasons=[f"{target.host} is not a site you have marked as trusted"],
            )
        return None

    def warning(self, args: OpenSiteArgs) -> str | None:
        target = self._target(args)
        return f"This will open {target.url} in your browser." if target.url else None

    async def run(self, args: OpenSiteArgs) -> ToolResult:
        target = self._target(args)
        if target.url is None:
            return ToolResult(ok=False, error=target.error or "Nothing to open.")
        if not self._open(target.url):
            return ToolResult(
                ok=False,
                error="I could not start your browser (is there a desktop session?).",
            )
        return ToolResult(ok=True, output=f"Opened {target.url} in your browser.")
