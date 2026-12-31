"""Hyperliquid and public-API helpers: cached pulls, pagination, notebooks loaders.

Every raw response is written under data/raw/<pull_id>/ with the UTC pull time.
Notebooks read the pull named in data/raw/LATEST and do not call the network.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

HL_INFO = "https://api.hyperliquid.xyz/info"
HLP_PARENT = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"
HLP_CHILDREN = [
    "0x010461c14e146ac35fe42271bdc1134ee31c703a",
    "0x2e3d94f0562703b25c83308a05046ddaf9a8dd14",
    "0x2ed5c4484ea3ff8b57d5f2fb152a40d9f2b68308",
    "0x31ca8395cf837de08b24da3f660e77761dfb974b",
    "0x469f690213c467c39a23efacfd2816896009d7d8",
    "0x5e177e5e39c0f4e421f5865a6d8beed8d921cb70",
    "0xb0a55f13d22f66e6d495ac98113841b2326e9540",
]

# Documented info-endpoint weights. Extra per-item weight is applied after the
# response, using a conservative +1 per 20 rows where the docs say "additional".
WEIGHT_2 = {
    "l2Book",
    "allMids",
    "clearinghouseState",
    "orderStatus",
    "spotClearinghouseState",
    "exchangeStatus",
}
WEIGHT_60 = {"userRole"}
ITEM_WEIGHT_TYPES = {
    "recentTrades",
    "historicalOrders",
    "userFills",
    "userFillsByTime",
    "fundingHistory",
    "userFunding",
    "nonUserFundingUpdates",
    "userNonFundingLedgerUpdates",
    "twapHistory",
    "userTwapSliceFills",
    "userTwapSliceFillsByTime",
    "delegatorHistory",
    "delegatorRewards",
    "validatorStats",
}

FILLS_PAGE = 2000
FILLS_HISTORY_CAP = 10000
FUNDING_PAGE = 500
LEDGER_PAGE = 2000


def repo_root() -> Path:
    here = Path(__file__).resolve()
    return here.parent.parent


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_stamp(dt: datetime | None = None) -> str:
    dt = dt or utc_now()
    return dt.strftime("%Y%m%dT%H%M%SZ")


def ms_to_utc(ms: int | float) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


def iso_utc(ms: int | float | None) -> str | None:
    if ms is None:
        return None
    return ms_to_utc(ms).strftime("%Y-%m-%d %H:%M:%S UTC")


class RateLimiter:
    """Stay inside Hyperliquid's 1,200 weight per minute IP budget."""

    def __init__(self, budget_per_min: float = 900.0):
        self.budget = budget_per_min
        self.used = 0.0
        self.window_start = time.monotonic()

    def wait(self, weight: float) -> None:
        now = time.monotonic()
        elapsed = now - self.window_start
        if elapsed >= 60:
            self.used = 0.0
            self.window_start = now
        if self.used + weight > self.budget:
            sleep_for = max(0.05, 60 - elapsed + 0.25)
            time.sleep(sleep_for)
            self.used = 0.0
            self.window_start = time.monotonic()
        self.used += weight


_LIMITER = RateLimiter()
_SESSION = requests.Session()
_SESSION.headers.update({"Content-Type": "application/json", "User-Agent": "hlp-research/1.0"})


def info_weight(body: dict, n_items: int = 0) -> float:
    kind = body.get("type", "")
    if kind in WEIGHT_2:
        base = 2.0
    elif kind in WEIGHT_60:
        base = 60.0
    else:
        base = 20.0
    if kind in ITEM_WEIGHT_TYPES and n_items:
        base += n_items / 20.0
    if kind == "candleSnapshot" and n_items:
        base += n_items / 60.0
    return base


def request_json(
    method: str,
    url: str,
    *,
    body: dict | None = None,
    weight: float = 20.0,
    timeout: int = 90,
    max_retries: int = 8,
) -> Any:
    """HTTP with exponential backoff on 429, 5xx and connection errors."""
    delay = 1.0
    last_err: Exception | None = None
    for attempt in range(max_retries):
        _LIMITER.wait(weight)
        try:
            if method == "POST":
                resp = _SESSION.post(url, json=body, timeout=timeout)
            else:
                resp = _SESSION.get(url, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = RuntimeError(f"HTTP {resp.status_code} for {url}")
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"Failed {method} {url} after {max_retries} tries: {last_err}")


def hl_info(body: dict) -> Any:
    data = request_json("POST", HL_INFO, body=body, weight=info_weight(body))
    n = len(data) if isinstance(data, list) else 0
    extra = info_weight(body, n) - info_weight(body, 0)
    if extra > 0:
        _LIMITER.wait(extra)
    return data


def cache_write(pull_dir: Path, name: str, request: Any, response: Any, source: str) -> Path:
    pull_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "pulled_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "request": request,
        "response": response,
    }
    path = pull_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def page_by_time(
    fetch_page: Callable[[int, int], list],
    start_ms: int,
    end_ms: int,
    max_rows: int,
    *,
    hard_cap: int | None = None,
    row_time: Callable[[dict], int] | None = None,
    row_key: Callable[[dict], Any] | None = None,
) -> tuple[list, dict]:
    """Paginate an inclusive time-range endpoint without dropping tied timestamps."""
    row_time = row_time or (lambda r: int(r["time"]))
    seen: set[Any] = set()
    rows: list = []
    cursor = start_ms
    pages = 0
    stalled = False
    hit_cap = False

    while cursor <= end_ms:
        page = fetch_page(cursor, end_ms) or []
        pages += 1
        if not page:
            break
        new_rows = []
        for row in page:
            key = row_key(row) if row_key else json.dumps(row, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            new_rows.append(row)
        rows.extend(new_rows)
        last_t = row_time(page[-1])
        if hard_cap is not None and len(rows) >= hard_cap:
            rows = rows[:hard_cap]
            hit_cap = True
            break
        if len(page) < max_rows:
            break
        if last_t <= cursor and not new_rows:
            stalled = True
            break
        if last_t < cursor:
            stalled = True
            break
        # Inclusive restart: the next page repeats the last timestamp group.
        if last_t == cursor and len(page) >= max_rows:
            stalled = True
            break
        cursor = last_t
        if pages > 5000:
            stalled = True
            break

    meta = {
        "pages": pages,
        "n_rows": len(rows),
        "start_ms": start_ms,
        "end_ms": end_ms,
        "first_time": row_time(rows[0]) if rows else None,
        "last_time": row_time(rows[-1]) if rows else None,
        "hit_hard_cap": hit_cap,
        "stalled": stalled,
        "page_size": max_rows,
    }
    return rows, meta


def fill_key(row: dict) -> Any:
    return row.get("tid", (row.get("time"), row.get("hash"), row.get("oid"), row.get("coin"), row.get("sz"), row.get("px")))


def funding_key(row: dict) -> Any:
    delta = row.get("delta") or {}
    return (row.get("time"), delta.get("coin"), delta.get("usdc"), delta.get("szi"), delta.get("fundingRate"))


def ledger_key(row: dict) -> Any:
    return (row.get("time"), row.get("hash"), json.dumps(row.get("delta"), sort_keys=True))


def pull_user_fills(user: str, start_ms: int, end_ms: int) -> tuple[list, dict]:
    def fetch(cursor: int, end: int) -> list:
        return hl_info(
            {
                "type": "userFillsByTime",
                "user": user,
                "startTime": cursor,
                "endTime": end,
            }
        )

    rows, meta = page_by_time(
        fetch,
        start_ms,
        end_ms,
        FILLS_PAGE,
        hard_cap=None,
        row_key=fill_key,
    )
    meta["api_note"] = (
        "userFillsByTime returns at most 2000 fills per response and only the "
        "10000 most recent fills are available."
    )
    return rows, meta


def pull_user_funding(user: str, start_ms: int, end_ms: int) -> tuple[list, dict]:
    def fetch(cursor: int, end: int) -> list:
        return hl_info(
            {
                "type": "userFunding",
                "user": user,
                "startTime": cursor,
                "endTime": end,
            }
        )

    return page_by_time(fetch, start_ms, end_ms, FUNDING_PAGE, row_key=funding_key)


def pull_ledger(user: str, start_ms: int, end_ms: int) -> tuple[list, dict]:
    def fetch(cursor: int, end: int) -> list:
        return hl_info(
            {
                "type": "userNonFundingLedgerUpdates",
                "user": user,
                "startTime": cursor,
                "endTime": end,
            }
        )

    return page_by_time(fetch, start_ms, end_ms, LEDGER_PAGE, row_key=ledger_key)


def pull_funding_history(coin: str, start_ms: int, end_ms: int) -> tuple[list, dict]:
    def fetch(cursor: int, end: int) -> list:
        return hl_info(
            {
                "type": "fundingHistory",
                "coin": coin,
                "startTime": cursor,
                "endTime": end,
            }
        )

    return page_by_time(
        fetch,
        start_ms,
        end_ms,
        FUNDING_PAGE,
        row_time=lambda r: int(r["time"]),
        row_key=lambda r: (r.get("time"), r.get("coin"), r.get("fundingRate")),
    )


def latest_pull_dir(root: Path | None = None) -> Path:
    root = root or repo_root()
    marker = root / "data" / "raw" / "LATEST"
    if not marker.exists():
        raise FileNotFoundError("No cached pull. Run: python scripts/pull_data.py")
    pull_id = marker.read_text().strip()
    path = root / "data" / "raw" / pull_id
    if not path.exists():
        raise FileNotFoundError(f"LATEST points to missing pull {pull_id}")
    return path


def load_cached(name: str, root: Path | None = None) -> dict:
    path = latest_pull_dir(root) / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def load_response(name: str, root: Path | None = None) -> Any:
    return load_cached(name, root)["response"]


def load_manifest(root: Path | None = None) -> dict:
    return json.loads((latest_pull_dir(root) / "manifest.json").read_text())


def depositors_root(root: Path | None = None) -> Path:
    """Depositor pulls live apart from the main pull so data/raw/LATEST is untouched."""
    return (root or repo_root()) / "data" / "raw" / "depositors"


def latest_depositors_dir(root: Path | None = None) -> Path:
    base = depositors_root(root)
    marker = base / "LATEST"
    if not marker.exists():
        raise FileNotFoundError("No cached depositor pull. Run: python scripts/pull_depositors.py")
    path = base / marker.read_text().strip()
    if not path.exists():
        raise FileNotFoundError(f"depositors/LATEST points to missing pull {path.name}")
    return path


def load_from(pull_dir: Path, name: str) -> Any:
    """Response of one cached file in an explicit pull folder."""
    return json.loads((Path(pull_dir) / f"{name}.json").read_text())["response"]


def pull_ledger_capped(user: str, start_ms: int, end_ms: int, max_rows: int) -> tuple[list, dict]:
    """Ledger pull that stops after `max_rows` and keeps paging on short pages of 500+.

    The docs describe 500 rows per time-range response, while this endpoint has
    returned 2,000. Treating 500 as a full page covers both.
    """
    def fetch(cursor: int, end: int) -> list:
        return hl_info({"type": "userNonFundingLedgerUpdates", "user": user, "startTime": cursor, "endTime": end})

    return page_by_time(fetch, start_ms, end_ms, 500, hard_cap=max_rows, row_key=ledger_key)


def portfolio_map(vault_details: dict) -> dict:
    return {period: series for period, series in vault_details.get("portfolio") or []}


def child_addresses(parent_details: dict) -> list[str]:
    rel = parent_details.get("relationship") or {}
    data = rel.get("data") or {}
    return list(data.get("childAddresses") or [])


def short_addr(addr: str) -> str:
    return addr[:6] + "…" + addr[-4:]
