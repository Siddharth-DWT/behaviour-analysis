"""
The video sites whose links NEXUS can use, and which link means which video.

Every link is rebuilt from the video's own id, so nothing else in it is passed
on, and anything that isn't a single video is refused. The same file is in
backend/shared/utils and mcp_server/nexus_mcp, which are installed separately;
a test keeps them identical.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import ParseResult, parse_qs, urlparse


class LinkError(ValueError):
    """The link can't be used; the message is for the person who gave it."""


@dataclass(frozen=True)
class Site:
    key: str
    label: str
    hosts: frozenset[str]
    extractors: str                                     # what yt-dlp may use for it; never its "any page" mode
    canonical: Callable[[ParseResult], Optional[str]]   # the plain address of one video, if the link has it
    short: re.Pattern                                   # host + path of share links that redirect to the video


def _hosts(*domains: str) -> frozenset[str]:
    return frozenset(prefix + d for d in domains for prefix in ("", "www.", "m."))


def _query(url: ParseResult, name: str) -> str:
    return (parse_qs(url.query).get(name) or [""])[0]


def _match(pattern: str, text: str) -> Optional[re.Match]:
    return re.fullmatch(pattern, text, re.ASCII)


def _youtube(url: ParseResult) -> Optional[str]:
    if url.hostname in ("youtu.be", "www.youtu.be"):
        found = _match(r"/([\w-]{11})/?", url.path)
    elif _match(r"/watch/?", url.path):
        found = _match(r"([\w-]{11})", _query(url, "v"))
    else:
        found = _match(r"/(?:shorts|live|embed)/([\w-]{11})/?", url.path)
    return f"https://www.youtube.com/watch?v={found[1]}" if found else None


def _facebook(url: ParseResult) -> Optional[str]:
    if _match(r"/(?:watch(?:/live)?|video\.php)/?", url.path) and (found := _match(r"(\d+)", _query(url, "v"))):
        return f"https://www.facebook.com/watch/?v={found[1]}"
    if found := _match(r"/reel/(\d+)/?", url.path):
        return f"https://www.facebook.com/reel/{found[1]}"
    if found := _match(r"/[\w.%-]+/videos/(?:[^/]+/)?(\d+)/?", url.path):
        return f"https://www.facebook.com/watch/?v={found[1]}"
    if found := _match(r"/([\w.-]+)/posts/(?:[^/]+/)?(pfbid\w+|\d+)/?", url.path):
        return f"https://www.facebook.com/{found[1]}/posts/{found[2]}"
    return None


def _instagram(url: ParseResult) -> Optional[str]:
    found = _match(r"/(?:(?!share/)[\w.]+/)?(p|tv|reels?)/([\w-]+)/?", url.path)
    return f"https://www.instagram.com/{found[1].replace('reels', 'reel')}/{found[2]}/" if found else None


def _x(url: ParseResult) -> Optional[str]:
    found = _match(r"/(?:i/web|\w+)/status/(\d+)(?:/.*)?", url.path)
    return f"https://x.com/i/status/{found[1]}" if found else None


_NEVER = re.compile(r"(?!)")
SITES: dict[str, Site] = {site.key: site for site in (
    Site("youtube", "YouTube", _hosts("youtube.com", "youtu.be", "youtube-nocookie.com") | {"music.youtube.com"},
         "youtube", _youtube, _NEVER),
    Site("facebook", "Facebook", _hosts("facebook.com", "fb.watch") | {"web.facebook.com", "mbasic.facebook.com"},
         "facebook,facebook:reel", _facebook,
         re.compile(r"(?:fb\.watch/[\w-]+|(?:\w+\.)?facebook\.com/share/(?:[vrp]/)?[\w-]+)/?", re.ASCII)),
    Site("instagram", "Instagram", _hosts("instagram.com"), "Instagram", _instagram,
         re.compile(r"(?:www\.)?instagram\.com/share/(?:(?:p|reel)/)?[\w-]+/?", re.ASCII)),
    Site("x", "X", _hosts("x.com", "twitter.com") | {"mobile.twitter.com"}, "twitter", _x, _NEVER),
)}


def site_of(link: str) -> Optional[Site]:
    """The site a link belongs to, or None for any other address."""
    host = (urlparse(link.strip()).hostname or "").lower()
    return next((site for site in SITES.values() if host in site.hosts), None)


def video_address(link: str) -> Optional[str]:
    """The plain address of the video, or None for a share link that has to be opened to find out."""
    site, url = site_of(link), urlparse(link.strip())
    if site is None or url.scheme not in ("http", "https"):
        raise LinkError("That isn't a link to a supported video site.")
    if address := site.canonical(url):
        return address
    if site.short.fullmatch(f"{url.hostname}{url.path}"):
        return None
    raise LinkError(
        f"That isn't a link to a single {site.label} video. Open the video and copy its link with the Share button."
    )


def labels(keys) -> str:
    """"YouTube, Facebook and X" for a set of site keys."""
    names = [site.label for key, site in SITES.items() if key in keys]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}" if names else ""
