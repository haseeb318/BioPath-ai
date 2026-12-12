import ipaddress
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from app.schemas.resources import VerificationStatus

MAX_REDIRECTS = 5
MAX_PAGE_BYTES = 512 * 1024
MAX_PAGE_TEXT_CHARS = 15_000
REQUEST_TIMEOUT = httpx.Timeout(10.0, connect=4.0)
REDIRECT_CODES = {301, 302, 303, 307, 308}
TRACKING_PARAMETERS = {"fbclid", "gclid", "mc_cid", "mc_eid"}


@dataclass(frozen=True)
class VerifiedPage:
    original_url: str
    final_url: str | None
    domain: str
    status: VerificationStatus
    page_html: str = ""
    note: str | None = None


class HostResolutionError(Exception):
    pass


class _PageTextParser(HTMLParser):
    _ignored_tags = {
        "script", "style", "noscript", "svg", "nav", "header", "footer",
        "form", "button", "iframe", "template",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ignored_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._ignored_tags:
            self.ignored_depth += 1
        if tag in {"p", "br", "li", "h1", "h2", "h3", "h4"} and self.ignored_depth == 0:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._ignored_tags and self.ignored_depth:
            self.ignored_depth -= 1
        if tag in {"p", "li", "h1", "h2", "h3", "h4"} and self.ignored_depth == 0:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.ignored_depth == 0:
            text = " ".join(data.split())
            if text:
                self.parts.append(text)


def normalize_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip() or len(url) > 2_048:
        raise ValueError("URL is empty or too long.")
    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only HTTP and HTTPS URLs with a hostname are allowed.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are not allowed.")
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("URL port is invalid.") from error

    host = parsed.hostname.encode("idna").decode("ascii").lower().rstrip(".")
    if not host or any(character in host for character in "\r\n\t "):
        raise ValueError("URL hostname is invalid.")

    netloc = f"[{host}]" if ":" in host else host
    if port and not (parsed.scheme.lower() == "http" and port == 80) and not (
        parsed.scheme.lower() == "https" and port == 443
    ):
        netloc = f"{netloc}:{port}"

    query = urlencode(
        [
            (key, value)
            for key, value in parse_qsl(parsed.query, keep_blank_values=True)
            if not key.lower().startswith("utm_") and key.lower() not in TRACKING_PARAMETERS
        ]
    )
    path = parsed.path or "/"
    return urlunsplit((parsed.scheme.lower(), netloc, path, query, ""))


def _assert_public_host(hostname: str) -> None:
    if hostname.lower() == "localhost" or hostname.lower().endswith(".localhost"):
        raise ValueError("Local hostnames are not allowed.")

    try:
        addresses = {ipaddress.ip_address(hostname)}
    except ValueError:
        try:
            addresses = {
                ipaddress.ip_address(result[4][0])
                for result in socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
            }
        except OSError as error:
            raise HostResolutionError("The resource hostname could not be resolved.") from error
    if not addresses or any(
        not address.is_global
        or address.is_multicast
        or address.is_unspecified
        or address.is_reserved
        for address in addresses
    ):
        raise ValueError("Private and non-public network addresses are not allowed.")


def extract_page_text(page_html: str) -> str:
    if not page_html.strip():
        return ""
    parser = _PageTextParser()
    try:
        parser.feed(page_html)
    except (ValueError, AssertionError):
        return ""
    return " ".join(" ".join(parser.parts).split())[:MAX_PAGE_TEXT_CHARS]


def verify_resource_url(url: str, client: httpx.Client | None = None) -> VerifiedPage:
    try:
        original_url = normalize_url(url)
    except ValueError as error:
        return VerifiedPage(
            original_url=url,
            final_url=None,
            domain="",
            status=VerificationStatus.INVALID_URL,
            note=str(error),
        )

    own_client = client is None
    http_client = client or httpx.Client(follow_redirects=False, timeout=REQUEST_TIMEOUT)
    current_url = original_url
    visited: set[str] = set()
    redirected = False

    try:
        for _ in range(MAX_REDIRECTS + 1):
            if current_url in visited:
                return VerifiedPage(
                    original_url, current_url, urlsplit(current_url).hostname or "",
                    VerificationStatus.BLOCKED, note="Redirect loop detected.",
                )
            visited.add(current_url)
            parsed = urlsplit(current_url)
            try:
                _assert_public_host(parsed.hostname or "")
            except HostResolutionError as error:
                return VerifiedPage(
                    original_url, None, parsed.hostname or "",
                    VerificationStatus.NOT_CHECKED, note=str(error),
                )
            except ValueError as error:
                return VerifiedPage(
                    original_url, None, parsed.hostname or "",
                    VerificationStatus.INVALID_URL, note=str(error),
                )

            try:
                with http_client.stream(
                    "GET",
                    current_url,
                    headers={"User-Agent": "BioPathEducationalResourceChecker/1.0"},
                    follow_redirects=False,
                ) as response:
                    if response.status_code in REDIRECT_CODES:
                        location = response.headers.get("location")
                        if not location:
                            return VerifiedPage(
                                original_url, current_url, parsed.hostname or "",
                                VerificationStatus.BLOCKED, note="Redirect has no destination.",
                            )
                        current_url = normalize_url(urljoin(current_url, location))
                        redirected = True
                        continue

                    status = response.status_code
                    domain = parsed.hostname or ""
                    if status in {401, 403, 429}:
                        return VerifiedPage(
                            original_url, current_url, domain, VerificationStatus.BLOCKED,
                            note=f"The site blocked automated access (HTTP {status}).",
                        )
                    if status == 404 or status == 410:
                        return VerifiedPage(
                            original_url, current_url, domain, VerificationStatus.NOT_FOUND,
                            note=f"The page was not found (HTTP {status}).",
                        )
                    if status >= 500:
                        return VerifiedPage(
                            original_url, current_url, domain, VerificationStatus.SERVER_ERROR,
                            note=f"The site returned HTTP {status}; accessibility is inconclusive.",
                        )
                    if status >= 400:
                        return VerifiedPage(
                            original_url, current_url, domain, VerificationStatus.BLOCKED,
                            note=f"The site rejected automated access (HTTP {status}).",
                        )

                    content_type = response.headers.get("content-type", "")
                    if "text/html" not in content_type.lower():
                        return VerifiedPage(
                            original_url,
                            current_url,
                            urlsplit(current_url).hostname or "",
                            VerificationStatus.REDIRECTED if redirected else VerificationStatus.VERIFIED_ACCESSIBLE,
                            note="The accessible resource is not an HTML page; content was not downloaded.",
                        )

                    content = bytearray()
                    for chunk in response.iter_bytes():
                        remaining = MAX_PAGE_BYTES - len(content)
                        if remaining <= 0:
                            break
                        content.extend(chunk[:remaining])
                        if len(chunk) > remaining:
                            break
                    page_html = bytes(content).decode("utf-8", errors="replace")
                    return VerifiedPage(
                        original_url,
                        current_url,
                        urlsplit(current_url).hostname or "",
                        VerificationStatus.REDIRECTED if redirected else VerificationStatus.VERIFIED_ACCESSIBLE,
                        page_html,
                        None if page_html else "Accessible response did not contain an HTML page.",
                    )
            except httpx.TimeoutException:
                return VerifiedPage(
                    original_url, current_url, parsed.hostname or "",
                    VerificationStatus.TIMEOUT, note="The site request timed out.",
                )
            except httpx.RequestError:
                return VerifiedPage(
                    original_url, current_url, parsed.hostname or "",
                    VerificationStatus.NOT_CHECKED,
                    note="The site could not be checked automatically; accessibility is inconclusive.",
                )
            except ValueError as error:
                return VerifiedPage(
                    original_url, None, parsed.hostname or "",
                    VerificationStatus.INVALID_URL, note=str(error),
                )

        return VerifiedPage(
            original_url,
            current_url,
            urlsplit(current_url).hostname or "",
            VerificationStatus.BLOCKED,
            note="Too many redirects.",
        )
    finally:
        if own_client:
            http_client.close()
