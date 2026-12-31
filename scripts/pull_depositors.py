#!/usr/bin/env python3
"""Pull per-wallet data on HLP depositors for notebook 05.

Usage, from the repo root:
    python scripts/pull_depositors.py            # new pull
    python scripts/pull_depositors.py --resume   # finish the latest unfinished pull

Output goes to data/raw/depositors/<pull_id>/. The main pull named in
data/raw/LATEST is only read, for its 90-day parent ledger.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.hl_lib import (  # noqa: E402
    HL_INFO,
    HLP_PARENT,
    cache_write,
    depositors_root,
    hl_info,
    latest_pull_dir,
    load_from,
    pull_ledger_capped,
    request_json,
    utc_now,
    utc_stamp,
)

TOP_PROFILED = 20
TOP_WITHDRAWERS = 15
FOCUS_WITHDRAWER = "0x835024b41ab27f62ece30148a0a7cfb2a62f2855"
LEDGER_MAX_ROWS = 10_000
RECENT_LEDGER_DAYS = 180

PROFILE_CALLS = [
    ("userRole", "userRole"),
    ("subAccounts", "subAccounts"),
    ("clearinghouseState", "clearinghouse"),
    ("spotClearinghouseState", "spot"),
    ("borrowLendUserState", "borrowLendUser"),
    ("delegatorSummary", "delegatorSummary"),
    ("userAbstraction", "userAbstraction"),
    ("portfolio", "portfolio"),
]
RPCS = {
    "hyperevm": "https://rpc.hyperliquid.xyz/evm",
    "arbitrum": "https://arb1.arbitrum.io/rpc",
    "ethereum": "https://ethereum-rpc.publicnode.com",
}
LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
VAULTS_URL = "https://stats-data.hyperliquid.xyz/Mainnet/vaults"
HYPURRSCAN_URL = "https://api.hypurrscan.io/globalAliases"
BLOCKSCOUT_URL = "https://metadata.services.blockscout.com/api/v1/metadata"
BLOCKSCOUT_CHAINS = {"ethereum": 1, "arbitrum": 42161, "hyperevm": 999}


def largest_withdrawers(rows: list, n: int) -> list[str]:
    totals: dict[str, float] = defaultdict(float)
    for row in rows:
        d = row.get("delta") or {}
        if d.get("type") == "vaultWithdraw" and (d.get("vault") or "").lower() == HLP_PARENT:
            totals[d["user"].lower()] += float(d.get("netWithdrawnUsd") or 0)
    return sorted(totals, key=totals.get, reverse=True)[:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="reuse files in the latest unfinished pull")
    args = parser.parse_args()

    base = depositors_root(ROOT)
    unfinished = sorted(p for p in base.glob("2*") if p.is_dir() and (p / "manifest.json").exists()
                        and not json.loads((p / "manifest.json").read_text()).get("complete"))
    if args.resume and unfinished:
        pull_dir = unfinished[-1]
        manifest = json.loads((pull_dir / "manifest.json").read_text())
    else:
        pulled = utc_now()
        pull_dir = base / utc_stamp(pulled)
        pull_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "pull_id": pull_dir.name,
            "pulled_at_utc": pulled.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_ms": int(pulled.timestamp() * 1000),
            "base_pull_id": latest_pull_dir(ROOT).name,
            "complete": False,
            "files": [],
            "notes": [],
        }
    end_ms = manifest["end_ms"]

    def flush() -> None:
        (pull_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def cached(name: str, request, fetch, source: str = HL_INFO, optional: bool = False):
        path = pull_dir / f"{name}.json"
        if path.exists():
            return load_from(pull_dir, name)
        try:
            response = fetch()
        except RuntimeError as exc:
            if not optional:
                raise
            manifest["notes"].append({"failed": name, "error": str(exc)[:300]})
            print(f"  failed {name}: {exc}", flush=True)
            return None
        cache_write(pull_dir, name, request, response, source)
        manifest["files"].append(name)
        return response

    def info(name: str, body: dict):
        return cached(name, body, lambda: hl_info(body))

    flush()
    print(f"Depositor pull {pull_dir.name} (base pull {manifest['base_pull_id']})", flush=True)

    parent = info("vaultDetails_parent", {"type": "vaultDetails", "vaultAddress": HLP_PARENT})
    followers = [f for f in parent["followers"] if f["user"] != "Leader"]
    followers.sort(key=lambda f: float(f["vaultEquity"]), reverse=True)
    listed = [f["user"].lower() for f in followers]
    top = listed[:TOP_PROFILED]

    base_ledger = load_from(ROOT / "data" / "raw" / manifest["base_pull_id"], "ledger_parent")["rows"]
    withdrawers = largest_withdrawers(base_ledger, TOP_WITHDRAWERS)
    if FOCUS_WITHDRAWER not in withdrawers:
        withdrawers.append(FOCUS_WITHDRAWER)
    wallets = listed + [w for w in withdrawers if w not in listed]
    manifest.update({"listed": listed, "profiled": top, "withdrawers": withdrawers,
                     "focus_withdrawer": FOCUS_WITHDRAWER})
    flush()

    # Market context for valuing spot and staked balances.
    info("spotMetaAndAssetCtxs", {"type": "spotMetaAndAssetCtxs"})
    dexes = info("perpDexs", {"type": "perpDexs"}) or []
    dex_names = [d["name"] for d in dexes if d]

    # Profile the top 20 first.
    for i, addr in enumerate(top, 1):
        print(f"profile {i}/{len(top)} {addr}", flush=True)
        info(f"userVaultEquities_{addr}", {"type": "userVaultEquities", "user": addr})
        got = {kind: info(f"{prefix}_{addr}", {"type": kind, "user": addr}) for kind, prefix in PROFILE_CALLS}
        # Separate perp balances per HIP-3 dex only matter outside unified / portfolio margin.
        if got["userAbstraction"] not in ("unifiedAccount", "portfolioMargin"):
            for dex in dex_names:
                info(f"clearinghouse_{dex}_{addr}", {"type": "clearinghouseState", "user": addr, "dex": dex})
        for chain, url in RPCS.items():
            body = {"jsonrpc": "2.0", "id": 1, "method": "eth_getCode", "params": [addr, "latest"]}
            cached(f"code_{chain}_{addr}", body,
                   lambda url=url, body=body: request_json("POST", url, body=body, weight=2, max_retries=4),
                   url, optional=True)
            time.sleep(0.2)
        flush()

    # Stake and full ledger for every wallet in scope.
    for i, addr in enumerate(wallets, 1):
        info(f"userVaultEquities_{addr}", {"type": "userVaultEquities", "user": addr})

        def ledger(addr=addr):
            rows, meta = pull_ledger_capped(addr, 0, end_ms, LEDGER_MAX_ROWS)
            out = {"rows": rows, "meta": meta}
            if meta["hit_hard_cap"]:
                # Paging runs oldest first, so also fetch the recent window.
                start = end_ms - RECENT_LEDGER_DAYS * 86_400_000
                recent, recent_meta = pull_ledger_capped(addr, start, end_ms, LEDGER_MAX_ROWS)
                out["recent"] = {"rows": recent, "meta": recent_meta}
            return out

        got = cached(f"ledger_{addr}",
                     {"type": "userNonFundingLedgerUpdates", "user": addr, "startTime": 0, "endTime": end_ms},
                     ledger)
        print(f"ledger {i}/{len(wallets)} {addr}: {got['meta']['n_rows']} rows"
              f"{' (capped)' if got['meta']['hit_hard_cap'] else ''}", flush=True)
        flush()

    # Public label sources. Bulk files are filtered to the wallets in scope.
    scope = set(wallets)

    def leaderboard():
        rows = request_json("GET", LEADERBOARD_URL, weight=1, timeout=180, max_retries=3)["leaderboardRows"]
        return {"rows_in_source": len(rows), "rows": [r for r in rows if r["ethAddress"].lower() in scope]}

    def vaults():
        rows = request_json("GET", VAULTS_URL, weight=1, timeout=180, max_retries=3)
        keep = [r["summary"] for r in rows if r["summary"]["vaultAddress"].lower() in scope]
        return {"rows_in_source": len(rows), "rows": keep}

    note = "filtered to the wallets in this pull"
    cached("labels_leaderboard", {"method": "GET", "url": LEADERBOARD_URL, "note": note}, leaderboard,
           LEADERBOARD_URL, optional=True)
    cached("labels_vaults", {"method": "GET", "url": VAULTS_URL, "note": note}, vaults, VAULTS_URL, optional=True)
    cached("labels_hypurrscan", {"method": "GET", "url": HYPURRSCAN_URL},
           lambda: request_json("GET", HYPURRSCAN_URL, weight=1, max_retries=3), HYPURRSCAN_URL, optional=True)
    for chain, chain_id in BLOCKSCOUT_CHAINS.items():
        url = f"{BLOCKSCOUT_URL}?addresses={','.join(top)}&chainId={chain_id}"
        cached(f"labels_blockscout_{chain}", {"method": "GET", "url": url},
               lambda url=url: request_json("GET", url, weight=1, max_retries=3), url, optional=True)

    manifest["complete"] = True
    flush()
    (base / "LATEST").write_text(pull_dir.name + "\n")
    print(f"Done. {len(manifest['files'])} files in {pull_dir}", flush=True)


if __name__ == "__main__":
    main()
