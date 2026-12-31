#!/usr/bin/env python3
"""Re-pull child fills for the last 45 days into the current cache.

The first pull paged from time 0 and stopped too early, which kept old fills
and dropped the latest ones. This replaces only the fill files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.hl_lib import (  # noqa: E402
    HLP_CHILDREN,
    cache_write,
    latest_pull_dir,
    load_manifest,
    pull_user_fills,
)

# Quoting vaults print tens of thousands of fills a day. Three days is enough
# to rebuild their delta. Liquidators trade in bursts, so they get the longer window.
LOOKBACK_DAYS = {
    "0x010461c14e146ac35fe42271bdc1134ee31c703a": 3,
    "0x31ca8395cf837de08b24da3f660e77761dfb974b": 3,
}
DEFAULT_LOOKBACK_DAYS = 45


def main() -> None:
    manifest = load_manifest(ROOT)
    pull_dir = latest_pull_dir(ROOT)
    end_ms = int(manifest["end_ms"])
    for addr in HLP_CHILDREN:
        lookback = LOOKBACK_DAYS.get(addr, DEFAULT_LOOKBACK_DAYS)
        start_ms = end_ms - lookback * 86_400_000
        print(f"fills {addr} lookback {lookback}d", flush=True)
        rows, meta = pull_user_fills(addr, start_ms, end_ms)
        cache_write(
            pull_dir,
            f"fills_{addr}",
            {
                "type": "userFillsByTime",
                "user": addr,
                "startTime": start_ms,
                "endTime": end_ms,
                "note": f"Re-pulled from a {lookback}-day lookback so the cache keeps the latest fills.",
            },
            {"rows": rows, "meta": meta},
            "https://api.hyperliquid.xyz/info",
        )
        print(
            f"  {meta['n_rows']} fills, {meta['first_time']} -> {meta['last_time']}, pages {meta['pages']}",
            flush=True,
        )
    manifest.setdefault("notes", []).append(
        "Fill files were re-pulled after the first pass kept older fills. Strategy A and B use a 3-day lookback; the other children use 45 days."
    )
    (pull_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Updated", pull_dir)


if __name__ == "__main__":
    main()
