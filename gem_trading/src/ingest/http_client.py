from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol


class HttpFetcher(Protocol):
    def get_bytes(self, url: str, headers: dict[str, str] | None = None, prime_url: str | None = None) -> bytes: ...


class CurlCffiFetcher:
    """Chrome TLS-impersonating fetcher so NSE Akamai edges do not hang requests."""

    def __init__(self, timeout_sec: float = 20.0, delay_sec: float = 1.2) -> None:
        from curl_cffi import requests as cf_requests  # lazy import keeps unit tests zero-dep

        self._session = cf_requests.Session(impersonate="chrome124")
        self.timeout_sec = timeout_sec
        self.delay_sec = delay_sec
        self._primed_hosts: set[str] = set()

    def get_bytes(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        prime_url: str | None = None,
    ) -> bytes:
        base_headers = {
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": prime_url or "https://www.nseindia.com/",
        }
        if headers:
            base_headers.update(headers)

        if prime_url and prime_url not in self._primed_hosts:
            self._session.get(prime_url, headers=base_headers, timeout=self.timeout_sec)
            self._primed_hosts.add(prime_url)
            time.sleep(self.delay_sec)

        resp = self._session.get(url, headers=base_headers, timeout=self.timeout_sec)
        resp.raise_for_status()
        time.sleep(self.delay_sec)
        return resp.content


def fetch_or_load_raw(
    fetcher: HttpFetcher,
    url: str,
    raw_path: Path,
    prime_url: str | None = None,
    force_refresh: bool = False,
) -> bytes:
    """Immutable raw landing zone: never re-hit APIs when raw archive exists."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists() and not force_refresh:
        return raw_path.read_bytes()
    payload = fetcher.get_bytes(url, prime_url=prime_url)
    tmp_path = raw_path.with_suffix(raw_path.suffix + ".tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(raw_path)
    return payload