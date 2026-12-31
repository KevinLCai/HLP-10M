#!/usr/bin/env python3
"""Pull every public series the notebooks need and cache the raw JSON.

Usage, from the repo root:
    python scripts/pull_data.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.hl_lib import (  # noqa: E402
    HLP_CHILDREN,
    HLP_PARENT,
    cache_write,
    hl_info,
    pull_funding_history,
    pull_ledger,
    pull_user_fills,
    pull_user_funding,
    request_json,
    utc_now,
    utc_stamp,
)

FUNDING_LOOKBACK_DAYS = 14
LEDGER_LOOKBACK_DAYS = 90
MARKET_FUNDING_LOOKBACK_DAYS = 30
CANDLE_LOOKBACK_DAYS = 45
MAJORS = ["BTC", "ETH", "SOL"]
SPOT_COINS = {"BTC": "@142", "ETH": "@151", "SOL": "@156"}


def main() -> None:
    pulled = utc_now()
    pull_id = utc_stamp(pulled)
    pull_dir = ROOT / "data" / "raw" / pull_id
    pull_dir.mkdir(parents=True, exist_ok=True)
    end_ms = int(pulled.timestamp() * 1000)
    manifest = {
        "pull_id": pull_id,
        "pulled_at_utc": pulled.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_ms": end_ms,
        "files": [],
        "notes": [],
    }

    def save(name: str, request, response, source: str) -> None:
        cache_write(pull_dir, name, request, response, source)
        manifest["files"].append(name)
        print(f"  cached {name}", flush=True)

    print(f"Pull {pull_id}", flush=True)

    # --- vault structure ---
    parent_req = {"type": "vaultDetails", "vaultAddress": HLP_PARENT}
    parent = hl_info(parent_req)
    save("vaultDetails_parent", parent_req, parent, HL_SOURCE)

    children_from_api = (
        ((parent or {}).get("relationship") or {}).get("data") or {}
    ).get("childAddresses") or []
    if [a.lower() for a in children_from_api] != [a.lower() for a in HLP_CHILDREN]:
        manifest["notes"].append(
            {
                "warning": "Parent childAddresses differ from the brief's list",
                "api": children_from_api,
                "brief": HLP_CHILDREN,
            }
        )

    followers = (parent or {}).get("followers") or []
    if followers:
        top = max(followers, key=lambda f: float(f["vaultEquity"]))
        req = {"type": "vaultDetails", "vaultAddress": HLP_PARENT, "user": top["user"]}
        save("vaultDetails_parent_top_follower", req, hl_info(req), HL_SOURCE)

    for addr in HLP_CHILDREN:
        req = {"type": "vaultDetails", "vaultAddress": addr}
        save(f"vaultDetails_{addr}", req, hl_info(req), HL_SOURCE)

    accounts = [HLP_PARENT] + HLP_CHILDREN
    for addr in accounts:
        for kind, prefix in (
            ("clearinghouseState", "clearinghouse"),
            ("spotClearinghouseState", "spot"),
            ("borrowLendUserState", "borrowLendUser"),
        ):
            req = {"type": kind, "user": addr}
            save(f"{prefix}_{addr}", req, hl_info(req), HL_SOURCE)

    spot_meta = None
    for kind, name in (
        ("allBorrowLendReserveStates", "allBorrowLendReserveStates"),
        ("metaAndAssetCtxs", "metaAndAssetCtxs"),
        ("spotMeta", "spotMeta"),
        ("spotMetaAndAssetCtxs", "spotMetaAndAssetCtxs"),
        ("predictedFundings", "predictedFundings"),
    ):
        req = {"type": kind}
        resp = hl_info(req)
        save(name, req, resp, HL_SOURCE)
        if kind == "spotMeta":
            spot_meta = resp

    spot_coins = dict(SPOT_COINS)
    if spot_meta:
        tokens = {t["index"]: t["name"] for t in spot_meta.get("tokens") or []}
        wanted = {"BTC": "UBTC", "ETH": "UETH", "SOL": "USOL"}
        resolved = {}
        for pair in spot_meta.get("universe") or []:
            names = [tokens.get(i) for i in pair.get("tokens") or []]
            for major, base in wanted.items():
                if names == [base, "USDC"]:
                    # Docs: spot books use the pair name for PURR/USDC and @{index} otherwise.
                    resolved[major] = "PURR/USDC" if pair["name"] == "PURR/USDC" else f"@{pair['index']}"
        if set(resolved) == set(wanted):
            spot_coins = resolved
        else:
            manifest["notes"].append({"warning": "Could not resolve all spot majors", "resolved": resolved})

    req = {"type": "borrowLendReserveState", "token": 0}
    save("borrowLendReserveState_usdc", req, hl_info(req), HL_SOURCE)

    # --- books ---
    for coin in MAJORS:
        req = {"type": "l2Book", "coin": coin}
        save(f"l2Book_{coin}", req, hl_info(req), HL_SOURCE)
        req = {"type": "l2Book", "coin": coin, "nSigFigs": 3}
        save(f"l2Book_{coin}_sig3", req, hl_info(req), HL_SOURCE)
        spot = spot_coins[coin]
        req = {"type": "l2Book", "coin": spot}
        save(f"l2Book_spot_{coin}", req, hl_info(req), HL_SOURCE)
        req = {"type": "l2Book", "coin": spot, "nSigFigs": 3}
        save(f"l2Book_spot_{coin}_sig3", req, hl_info(req), HL_SOURCE)

    # --- fills, funding, ledger ---
    # startTime 0 asks for the available history; the API still caps fills at
    # the 10,000 most recent. Funding and ledger use explicit lookbacks.
    # Page forward from a recent start. Starting at time 0 returns older fills
    # first, so a short pull can miss the latest trades. Strategy A and B quote
    # continuously, so they use a 3-day lookback. The other children use 45 days.
    fill_lookback_days = {
        "0x010461c14e146ac35fe42271bdc1134ee31c703a": 3,
        "0x31ca8395cf837de08b24da3f660e77761dfb974b": 3,
    }
    funding_start = end_ms - FUNDING_LOOKBACK_DAYS * 86_400_000
    for addr in HLP_CHILDREN:
        fill_start = end_ms - fill_lookback_days.get(addr, 45) * 86_400_000
        print(f"fills {addr}", flush=True)
        rows, meta = pull_user_fills(addr, fill_start, end_ms)
        save(
            f"fills_{addr}",
            {"type": "userFillsByTime", "user": addr, "startTime": fill_start, "endTime": end_ms},
            {"rows": rows, "meta": meta},
            HL_SOURCE,
        )
        print(f"funding {addr}", flush=True)
        rows, meta = pull_user_funding(addr, funding_start, end_ms)
        save(
            f"funding_{addr}",
            {"type": "userFunding", "user": addr, "startTime": funding_start, "endTime": end_ms},
            {"rows": rows, "meta": meta},
            HL_SOURCE,
        )

    ledger_start = end_ms - LEDGER_LOOKBACK_DAYS * 86_400_000
    print("ledger parent", flush=True)
    rows, meta = pull_ledger(HLP_PARENT, ledger_start, end_ms)
    save(
        "ledger_parent",
        {
            "type": "userNonFundingLedgerUpdates",
            "user": HLP_PARENT,
            "startTime": ledger_start,
            "endTime": end_ms,
        },
        {"rows": rows, "meta": meta},
        HL_SOURCE,
    )

    mkt_start = end_ms - MARKET_FUNDING_LOOKBACK_DAYS * 86_400_000
    candle_start = end_ms - CANDLE_LOOKBACK_DAYS * 86_400_000
    for coin in MAJORS:
        rows, meta = pull_funding_history(coin, mkt_start, end_ms)
        save(
            f"fundingHistory_{coin}",
            {"type": "fundingHistory", "coin": coin, "startTime": mkt_start, "endTime": end_ms},
            {"rows": rows, "meta": meta},
            HL_SOURCE,
        )
        req = {
            "type": "candleSnapshot",
            "req": {
                "coin": coin,
                "interval": "1h",
                "startTime": candle_start,
                "endTime": end_ms,
            },
        }
        save(f"candles_{coin}_1h", req, hl_info(req), HL_SOURCE)

    # --- DefiLlama, Binance, yields ---
    llama = [
        (
            "llama_hlp_dailyFees",
            "https://api.llama.fi/summary/fees/hyperliquid-hlp?dataType=dailyFees",
        ),
        (
            "llama_hlp_dailyRevenue",
            "https://api.llama.fi/summary/fees/hyperliquid-hlp?dataType=dailyRevenue",
        ),
        (
            "llama_hyperliquid_dailyFees",
            "https://api.llama.fi/summary/fees/hyperliquid?dataType=dailyFees",
        ),
        (
            "llama_hyperliquid_dailyRevenue",
            "https://api.llama.fi/summary/fees/hyperliquid?dataType=dailyRevenue",
        ),
        ("llama_yields_pools", "https://yields.llama.fi/pools"),
    ]
    for name, url in llama:
        print(f"GET {url}", flush=True)
        save(name, {"method": "GET", "url": url}, request_json("GET", url, weight=1), url)
        time.sleep(0.3)

    for coin in MAJORS:
        sym = f"{coin}USDT"
        prem = f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={sym}"
        save(
            f"binance_premium_{coin}",
            {"method": "GET", "url": prem},
            request_json("GET", prem, weight=1),
            prem,
        )
        fr = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&limit=100"
        save(
            f"binance_funding_{coin}",
            {"method": "GET", "url": fr},
            request_json("GET", fr, weight=1),
            fr,
        )
        depth = f"https://fapi.binance.com/fapi/v1/depth?symbol={sym}&limit=1000"
        save(
            f"binance_perp_depth_{coin}",
            {"method": "GET", "url": depth},
            request_json("GET", depth, weight=1),
            depth,
        )
        spot = f"https://api.binance.com/api/v3/depth?symbol={sym}&limit=1000"
        save(
            f"binance_spot_depth_{coin}",
            {"method": "GET", "url": spot},
            request_json("GET", spot, weight=1),
            spot,
        )

    # Documented constants, cached as labelled assumptions rather than API facts.
    assumptions = {
        "hlp_lockup_days": {
            "value": 4,
            "source": "https://hyperliquid.gitbook.io/hyperliquid-docs/hypercore/vaults/protocol-vaults",
            "note": "HLP deposit lock-up is 4 days after the most recent deposit.",
        },
        "withdraw3_fee_usdc": {
            "value": 1,
            "source": "https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/exchange-endpoint",
            "note": "Official exchange docs: withdraw3 has a $1 fee at the time of writing, about 5 minutes. Legacy bridge is deprecated in favour of CCTP.",
        },
        "legacy_bridge_deposit_min_usdc": {
            "value": 5,
            "source": "https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/usdc",
            "note": "Legacy bridge deposit minimum is 5 USDC; smaller deposits are lost. Docs do not list a protocol deposit fee.",
        },
        "cctp_preferred": {
            "value": True,
            "source": "https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/usdc",
            "note": "Official USDC page says CCTP is preferred. It does not state a CCTP fee on that page, so no CCTP fee is used as a measured cost.",
        },
        "hl_perp_base_taker": {
            "value": 0.00045,
            "source": "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees",
            "note": "Base perps taker fee, tier 0, no staking discount. Used only for the carry-cost comparison.",
        },
        "hl_spot_base_taker": {
            "value": 0.00070,
            "source": "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees",
            "note": "Base spot taker fee, tier 0, no staking discount.",
        },
        "binance_usdm_taker": {
            "value": 0.0005,
            "source": "assumption",
            "note": "ASSUMPTION: Binance USD-M taker 0.05% (VIP0 published schedule). Not pulled from a Binance fee API in this repo.",
        },
        "binance_spot_taker": {
            "value": 0.001,
            "source": "assumption",
            "note": "ASSUMPTION: Binance spot taker 0.10% (VIP0 published schedule). Not pulled from a Binance fee API in this repo.",
        },
        "followers_cap": {
            "value": 100,
            "source": "observed in vaultDetails response; official docs do not state a cap",
            "note": "Parent vaultDetails returned 100 followers. Treat concentration as covering the largest listed depositors only.",
        },
    }
    save("assumptions", {"note": "labelled constants, not API measurements"}, assumptions, "docs+assumptions")

    (pull_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (ROOT / "data" / "raw" / "LATEST").write_text(pull_id + "\n")
    print(f"Done. {len(manifest['files'])} files in {pull_dir}", flush=True)


HL_SOURCE = "https://api.hyperliquid.xyz/info"


if __name__ == "__main__":
    main()
