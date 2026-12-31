"""Depositor calculations for notebook 05. Inputs are cached API payloads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.hl_lib import HLP_PARENT, ledger_key, load_from
from analysis.metrics import fnum

DAY_MS = 86_400_000
UNIFIED_MODES = ("unifiedAccount", "portfolioMargin")
CODE_CHAINS = ("hyperevm", "arbitrum", "ethereum")


def followers_frame(details: dict) -> tuple[pd.DataFrame, list]:
    """Followers sorted by equity, without the Leader row. Returns (frame, leader rows)."""
    raw = details.get("followers") or []
    leader = [f for f in raw if f["user"] == "Leader"]
    df = pd.DataFrame([f for f in raw if f["user"] != "Leader"])
    df["user"] = df["user"].str.lower()
    for col in ("vaultEquity", "pnl", "allTimePnl"):
        df[col] = df[col].map(fnum)
    for col in ("daysFollowing", "vaultEntryTime", "lockupUntil"):
        df[col] = df[col].astype("int64")
    df = df.sort_values("vaultEquity", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    return df, leader


def weighted_quantile(values, weights, q: float) -> float:
    order = np.argsort(np.asarray(values, dtype=float))
    v = np.asarray(values, dtype=float)[order]
    w = np.asarray(weights, dtype=float)[order]
    cum = np.cumsum(w) / w.sum()
    return float(v[min(np.searchsorted(cum, q), len(v) - 1)])


def hlp_equity(vault_equities: list | None) -> float:
    return sum(fnum(v["equity"]) for v in vault_equities or [] if v["vaultAddress"].lower() == HLP_PARENT)


def ledger_rows(payload: dict) -> tuple[list, bool]:
    """All cached rows for one wallet, and whether the history is incomplete."""
    rows = list(payload["rows"])
    incomplete = bool(payload["meta"].get("hit_hard_cap") or payload["meta"].get("stalled"))
    recent = payload.get("recent")
    if recent:
        seen = {ledger_key(r) for r in rows}
        rows += [r for r in recent["rows"] if ledger_key(r) not in seen]
    return sorted(rows, key=lambda r: r["time"]), incomplete


FLOW_COLS = ["time_ms", "kind", "usd", "basis", "user", "hash"]


def hlp_flows(rows: list, user: str | None = None) -> pd.DataFrame:
    """Deposits into and withdrawals from the HLP parent vault.

    `basis` is the cost basis added or removed. Deposits add their full amount.
    """
    out = []
    for r in rows:
        d = r.get("delta") or {}
        if (d.get("vault") or "").lower() != HLP_PARENT:
            continue
        kind = d.get("type")
        if kind == "vaultDeposit":
            usd = fnum(d.get("usdc"))
            out.append((int(r["time"]), "deposit", usd, usd, user, r.get("hash")))
        elif kind == "vaultWithdraw":
            who = (d.get("user") or "").lower()
            if user and who != user:
                continue
            usd = fnum(d.get("requestedUsd") or d.get("netWithdrawnUsd"))
            out.append((int(r["time"]), "withdraw", usd, fnum(d.get("basis")), who, r.get("hash")))
    df = pd.DataFrame(out, columns=FLOW_COLS).sort_values("time_ms", kind="stable").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time_ms"].astype("int64"), unit="ms", utc=True)
    return df


def episodes(flows: pd.DataFrame, flat_usd: float = 1.0) -> list[dict]:
    """Split a wallet's flows into holding episodes, each ending when basis returns to ~0."""
    out, cur, basis = [], None, 0.0
    for r in flows.itertuples():
        if r.kind == "deposit":
            if cur is None:
                cur = {"start_ms": r.time_ms, "end_ms": None, "deposited": 0.0, "withdrawn": 0.0,
                       "basis_out": 0.0, "dep_weighted": 0.0, "out_weighted": 0.0, "peak_basis": 0.0}
                out.append(cur)
            basis += r.basis
            cur["deposited"] += r.usd
            cur["dep_weighted"] += r.usd * r.time_ms
            cur["peak_basis"] = max(cur["peak_basis"], basis)
        elif cur is not None:
            basis -= r.basis
            cur["withdrawn"] += r.usd
            cur["basis_out"] += r.basis
            cur["out_weighted"] += r.basis * r.time_ms
            if basis <= flat_usd:
                cur["end_ms"] = r.time_ms
                cur, basis = None, 0.0
    for e in out:
        e["avg_in_ms"] = e.pop("dep_weighted") / e["deposited"] if e["deposited"] else np.nan
        w = e.pop("out_weighted")
        e["avg_out_ms"] = w / e["basis_out"] if e["basis_out"] else np.nan
        e["hold_days"] = (e["avg_out_ms"] - e["avg_in_ms"]) / DAY_MS
    return out


def open_basis_since(flows: pd.DataFrame, since_ms: int) -> tuple[float, float]:
    """(basis still open that was deposited since `since_ms`, total open basis).

    Hyperliquid removes basis pro rata on withdrawal, so each withdrawal scales
    every open lot down by the same fraction.
    """
    recent = total = 0.0
    for r in flows.itertuples():
        if r.kind == "deposit":
            total += r.basis
            if r.time_ms >= since_ms:
                recent += r.basis
        elif total > 0:
            keep = max(0.0, 1 - r.basis / total)
            total *= keep
            recent *= keep
    return recent, total


def open_basis_age(flows: pd.DataFrame, now_ms: int) -> float:
    """Average age in days of the cost basis still open, weighted by dollars."""
    total = weighted = 0.0
    for r in flows.itertuples():
        if r.kind == "deposit":
            total += r.basis
            weighted += r.basis * (now_ms - r.time_ms) / DAY_MS
        elif total > 0:
            keep = max(0.0, 1 - r.basis / total)
            total *= keep
            weighted *= keep
    return weighted / total if total > 1 else np.nan


def withdrawn_hold_days(flows: pd.DataFrame, start_ms: int, end_ms: int) -> float:
    """Average days that basis withdrawn in [start_ms, end_ms] had been held."""
    total = weighted = held = out = 0.0
    for r in flows.itertuples():
        if r.kind == "deposit":
            total += r.basis
            weighted += r.basis * (r.time_ms - start_ms) / DAY_MS
        elif total > 0:
            if start_ms <= r.time_ms <= end_ms:
                held += r.basis * ((r.time_ms - start_ms) / DAY_MS - weighted / total)
                out += r.basis
            keep = max(0.0, 1 - r.basis / total)
            total *= keep
            weighted *= keep
    return held / out if out > 0 else np.nan


def flow_stats(flows: pd.DataFrame, now_ms: int, lookback_days: int, min_leg_share: float = 0.05) -> dict:
    since = now_ms - lookback_days * DAY_MS
    win = flows[flows["time_ms"] >= since]
    dep, wd = win[win["kind"] == "deposit"], win[win["kind"] == "withdraw"]

    # Largest cost basis held at any point inside the window.
    running = np.where(flows["kind"] == "deposit", flows["basis"], -flows["basis"]).cumsum()
    before = running[(flows["time_ms"] < since).to_numpy()]
    inside = running[(flows["time_ms"] >= since).to_numpy()]
    peak = max([float(before[-1]) if len(before) else 0.0, *inside.tolist()])

    # Merge consecutive flows in the same direction into one leg, so a split
    # deposit counts once. Legs below `min_leg_share` of peak basis are ignored.
    legs: list[list] = []
    for r in win.itertuples():
        if legs and legs[-1][0] == r.kind:
            legs[-1][1] += r.usd
        else:
            legs.append([r.kind, r.usd])
    kinds = [k for k, usd in legs if usd > 0 and usd >= min_leg_share * peak]

    eps = episodes(flows)
    closed = [e["hold_days"] for e in eps if e["end_ms"] is not None and not np.isnan(e["hold_days"])]
    all_dep = flows[flows["kind"] == "deposit"]
    return {
        "first_deposit_ms": int(all_dep["time_ms"].iloc[0]) if len(all_dep) else None,
        "last_deposit_ms": int(all_dep["time_ms"].iloc[-1]) if len(all_dep) else None,
        "deposited_all": float(all_dep["usd"].sum()),
        "withdrawn_all": float(flows.loc[flows["kind"] == "withdraw", "usd"].sum()),
        "dep_win": float(dep["usd"].sum()),
        "wd_win": float(wd["usd"].sum()),
        "dep_days": int(dep["time"].dt.floor("D").nunique()),
        "wd_days": int(wd["time"].dt.floor("D").nunique()),
        "peak_basis_win": peak,
        "two_way": min(float(dep["usd"].sum()), float(wd["usd"].sum())) / peak if peak > 0 else 0.0,
        "switches": sum(a != b for a, b in zip(kinds, kinds[1:])),
        "closed_episodes": len(closed),
        "median_closed_hold": float(np.median(closed)) if closed else np.nan,
        "open_since_ms": eps[-1]["start_ms"] if eps and eps[-1]["end_ms"] is None else None,
        "capital_age": open_basis_age(flows, now_ms),
    }


def is_in_and_out(stats: dict, min_switches: int, min_two_way: float) -> bool:
    return stats["switches"] >= min_switches and stats["two_way"] >= min_two_way


def behaviour_group(stats: dict, min_switches: int, min_two_way: float, recent_days: float, long_days: float) -> str:
    if is_in_and_out(stats, min_switches, min_two_way):
        return "frequent in-and-out"
    age = stats["capital_age"]
    if np.isnan(age):
        return "unclassified"
    if age < recent_days:
        return "recent entrant"
    if age >= long_days:
        return "long-term holder"
    return "in between"


def classify_wallet(p: dict, min_volume: float, min_notional: float, min_staked_share: float) -> str:
    """One class per wallet. The first matching rule wins."""
    if p["role"] == "subAccount":
        return "sub-account"
    if p["role"] == "vault":
        return "vault"
    if "contract" in p["codes"].values():
        return "contract"
    if p["vol_month"] >= min_volume or p["perp_notional"] >= min_notional:
        return "active trader"
    if p["total"] > 0 and p["staked"] / p["total"] >= min_staked_share:
        return "HYPE staker"
    return "passive holder"


def spot_prices(meta_ctxs: list) -> tuple[dict, dict]:
    """USD price per spot token index from USDC-quoted pairs, plus token names."""
    meta, ctxs = meta_ctxs
    ctx = {c["coin"]: c for c in ctxs}
    names = {t["index"]: t["name"] for t in meta["tokens"]}
    prices, volume = {0: 1.0}, {}
    for pair in meta["universe"]:
        base, quote = pair["tokens"]
        c = ctx.get(pair["name"])
        if quote != 0 or not c:
            continue
        vol = fnum(c.get("dayNtlVlm"))
        if base not in volume or vol > volume[base]:
            prices[base], volume[base] = fnum(c.get("markPx")), vol
    return prices, names


def code_kind(code: str | None) -> str:
    if code is None:
        return "unknown"
    code = code.lower()
    if code in ("0x", ""):
        return "eoa"
    # EIP-7702 delegation designator: an externally owned account with delegated code.
    if code.startswith("0xef0100") and len(code) == 48:
        return "eoa (7702)"
    return "contract"


def maybe_load(pull_dir: Path, name: str):
    path = Path(pull_dir) / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def wallet_profile(pull_dir: Path, addr: str, prices: dict, names: dict) -> dict:
    get = lambda kind: load_from(pull_dir, f"{kind}_{addr}")  # noqa: E731
    role = get("userRole") or {}
    subs = get("subAccounts") or []
    ch, spot, lend = get("clearinghouse"), get("spot"), get("borrowLendUser")
    stake, mode = get("delegatorSummary"), get("userAbstraction")
    vaults = get("userVaultEquities") or []
    port = dict(get("portfolio"))

    books = [ch] + [json.loads(p.read_text())["response"] for p in Path(pull_dir).glob(f"clearinghouse_*_{addr}.json")]
    perp = sum(fnum(b["marginSummary"]["accountValue"]) for b in books)
    notional = sum(fnum(b["marginSummary"]["totalNtlPos"]) for b in books)
    n_pos = sum(len(b.get("assetPositions") or []) for b in books)

    spot_usd, unpriced = 0.0, []
    for b in spot.get("balances") or []:
        qty = fnum(b.get("total"))
        if b.get("token") in prices:
            spot_usd += qty * prices[b["token"]]
        elif qty:
            unpriced.append(b.get("coin"))
    supplied = sum(fnum(s["supply"]["value"]) * prices.get(t, 0.0) for t, s in lend.get("tokenToState") or [])
    borrowed = sum(fnum(s["borrow"]["value"]) * prices.get(t, 0.0) for t, s in lend.get("tokenToState") or [])
    hype = next(i for i, n in names.items() if n == "HYPE")
    staked_hype = sum(fnum(stake.get(k)) for k in ("delegated", "undelegated", "totalPendingWithdrawal"))
    staked = staked_hype * prices[hype]
    hlp = hlp_equity(vaults)
    other_vaults = sum(fnum(v["equity"]) for v in vaults) - hlp

    unified = mode in UNIFIED_MODES
    # Unified and portfolio-margin accounts report everything in spot. Portfolio
    # margin also reports the same idle balance as Earn supply.
    components = hlp + other_vaults + spot_usd + staked
    if not unified:
        components += perp
    if mode != "portfolioMargin":
        components += supplied - borrowed

    codes = {}
    for chain in CODE_CHAINS:
        hit = maybe_load(pull_dir, f"code_{chain}_{addr}")
        codes[chain] = code_kind(((hit or {}).get("response") or {}).get("result"))

    total = fnum(port["day"]["accountValueHistory"][-1][1])
    return {
        "user": addr,
        "role": role.get("role"),
        "master": ((role.get("data") or {}).get("master") or "").lower() or None,
        "sub_accounts": [s["subAccountUser"].lower() for s in subs],
        "sub_balance": sum(
            fnum(s["clearinghouseState"]["marginSummary"]["accountValue"])
            + sum(fnum(b.get("total")) * prices.get(b.get("token"), 0.0)
                  for b in (s.get("spotState") or {}).get("balances") or [])
            for s in subs),
        "mode": mode,
        "codes": codes,
        "hlp": hlp,
        "other_vaults": other_vaults,
        "spot": spot_usd,
        "perp": perp,
        "perp_notional": notional,
        "n_positions": n_pos,
        "earn_supplied": supplied,
        "earn_borrowed": borrowed,
        "staked_hype": staked_hype,
        "staked": staked,
        "components": components,
        "total": total,
        "vol_month": fnum(port["month"]["vlm"]),
        "vol_all": fnum(port["allTime"]["vlm"]),
        "unpriced": unpriced,
    }


def public_labels(pull_dir: Path) -> tuple[dict, list]:
    """Map address -> list of (label, source name, source URL), plus sources checked."""
    labels: dict[str, list] = {}
    checked = []

    def add(addr, label, source, url):
        if label:
            labels.setdefault(addr.lower(), []).append((str(label), source, url))

    hit = maybe_load(pull_dir, "labels_leaderboard")
    if hit:
        checked.append(("Hyperliquid leaderboard displayName", hit["source"], hit["response"]["rows_in_source"]))
        for r in hit["response"]["rows"]:
            add(r["ethAddress"], r.get("displayName"), "Hyperliquid display name", hit["source"])
    hit = maybe_load(pull_dir, "labels_vaults")
    if hit:
        checked.append(("Hyperliquid vault list", hit["source"], hit["response"]["rows_in_source"]))
        for r in hit["response"]["rows"]:
            add(r["vaultAddress"], r.get("name"), "Hyperliquid vault name", hit["source"])
    hit = maybe_load(pull_dir, "labels_hypurrscan")
    if hit:
        checked.append(("Hypurrscan global aliases", hit["source"], len(hit["response"])))
        for addr, label in hit["response"].items():
            add(addr, label, "Hypurrscan alias", hit["source"])
    for chain in CODE_CHAINS:
        hit = maybe_load(pull_dir, f"labels_blockscout_{chain}")
        if not hit:
            continue
        chain_id = hit["source"].rsplit("chainId=", 1)[-1]
        found = hit["response"].get("addresses") or {}
        checked.append((f"Blockscout metadata ({chain})", hit["source"].split("?")[0], len(found)))
        for addr, meta in found.items():
            tags = sorted((t for t in meta.get("tags") or [] if t.get("tagType") == "name"),
                          key=lambda t: -(t.get("ordinal") or 0))
            if tags:
                url = f"{hit['source'].split('?')[0]}?addresses={addr}&chainId={chain_id}"
                add(addr, tags[0]["name"], f"Blockscout ({chain})", url)
    return labels, checked
