"""Calculations shared by the notebooks. Inputs are cached API payloads."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from analysis.hl_lib import iso_utc, portfolio_map


def fnum(x) -> float:
    if x is None or x == "":
        return 0.0
    return float(x)


def vault_tvl(details: dict, period: str = "day") -> tuple[float, int]:
    series = portfolio_map(details)[period]["accountValueHistory"]
    ts, val = series[-1]
    return fnum(val), int(ts)


def history_frame(details: dict, period: str) -> pd.DataFrame:
    port = portfolio_map(details)[period]
    av = pd.DataFrame(port["accountValueHistory"], columns=["time_ms", "account_value"])
    pnl = pd.DataFrame(port["pnlHistory"], columns=["time_ms", "pnl"])
    df = av.merge(pnl, on="time_ms", how="outer").sort_values("time_ms")
    df["account_value"] = df["account_value"].map(fnum)
    df["pnl"] = df["pnl"].map(fnum)
    df["time"] = pd.to_datetime(df["time_ms"], unit="ms", utc=True)
    df["flow"] = df["account_value"].diff() - df["pnl"].diff()
    prev_av = df["account_value"].shift(1)
    # Modified Dietz: flows assumed mid-interval, except a vault starting from ~0.
    weight = np.where((prev_av <= 0) | (prev_av < 0.05 * df["flow"].clip(lower=0)), 1.0, 0.5)
    base = prev_av + weight * df["flow"].fillna(0)
    df["ret"] = np.where(base > 0, df["pnl"].diff() / base, np.nan)
    df["share"] = (1 + df["ret"].fillna(0)).cumprod()
    if len(df):
        df.loc[df.index[0], "share"] = 1.0
    return df.reset_index(drop=True)


def _segment_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute returns inside one portfolio window. PnL bases differ across windows."""
    out = df.sort_values("time_ms").copy().reset_index(drop=True)
    out["pnl_change"] = out["pnl"].diff()
    out["flow"] = out["account_value"].diff() - out["pnl_change"]
    prev_av = out["account_value"].shift(1)
    weight = np.where((prev_av <= 0) | (prev_av < 0.05 * out["flow"].clip(lower=0)), 1.0, 0.5)
    base = prev_av + weight * out["flow"].fillna(0)
    out["ret"] = np.where(base > 0, out["pnl_change"] / base, np.nan)
    return out


def stitch_history(details: dict) -> pd.DataFrame:
    """Splice portfolio windows without mixing their PnL bases.

    Each vaultDetails window reports PnL cumulative from the start of that window.
    Returns are therefore computed inside a window, then compounded across windows.
    The first sample of a finer window does not invent a return across the splice.
    """
    port = portfolio_map(details)
    frames = {period: history_frame(details, period) for period in ("allTime", "month", "week", "day") if period in port}
    if "allTime" not in frames:
        return pd.DataFrame()

    cuts = []
    for period in ("month", "week", "day"):
        if period in frames and len(frames[period]):
            cuts.append((period, int(frames[period]["time_ms"].iloc[0])))

    segments = []
    # Coarse history up to the start of the month window.
    month_start = cuts[0][1] if cuts else None
    all_time = frames["allTime"]
    if month_start is None:
        segments.append(("allTime", all_time))
    else:
        segments.append(("allTime", all_time[all_time["time_ms"] < month_start]))
        order = ["month", "week", "day"]
        present = [p for p in order if p in frames]
        for i, period in enumerate(present):
            start = int(frames[period]["time_ms"].iloc[0])
            end = int(frames[present[i + 1]]["time_ms"].iloc[0]) if i + 1 < len(present) else None
            piece = frames[period][frames[period]["time_ms"] >= start]
            if end is not None:
                piece = piece[piece["time_ms"] < end]
            segments.append((period, piece))

    parts = []
    for period, piece in segments:
        if piece is None or len(piece) == 0:
            continue
        seg = _segment_returns(piece)
        seg["period"] = period
        # The first return in a segment refers to a prior sample that may have been dropped.
        seg.loc[seg.index[0], "ret"] = np.nan
        seg.loc[seg.index[0], "pnl_change"] = np.nan
        parts.append(seg)
    out = pd.concat(parts, ignore_index=True).sort_values("time_ms").drop_duplicates("time_ms", keep="last")
    out = out.reset_index(drop=True)
    out["share"] = (1 + out["ret"].fillna(0)).cumprod()
    if len(out):
        out.loc[out.index[0], "share"] = 1.0
    out["drawdown"] = out["share"] / out["share"].cummax() - 1
    # Continuous PnL increments, for charts. Levels are not comparable across windows.
    out["pnl_stitched"] = out["pnl_change"].fillna(0).cumsum()
    return out


def window_return(df: pd.DataFrame, days: float) -> dict:
    if df.empty:
        return {"days": days, "pnl": None, "apr": None, "start": None, "end": None}
    end = df["time"].iloc[-1]
    start_cut = end - pd.Timedelta(days=days)
    sub = df[df["time"] >= start_cut]
    if len(sub) < 2:
        sub = df.iloc[:1]
    # Use the last sample at or before the cut as the start, if present.
    before = df[df["time"] <= start_cut]
    if len(before):
        start_row = before.iloc[-1]
    else:
        start_row = df.iloc[0]
    end_row = df.iloc[-1]
    elapsed = (end_row["time"] - start_row["time"]).total_seconds() / 86400
    # Prefer share-price return when the frame is stitched across windows,
    # because raw pnl levels are not comparable across vaultDetails windows.
    if "share" in df.columns and "period" in df.columns and df["period"].nunique() > 1:
        pnl = None
        if "pnl_stitched" in df.columns:
            start_pnl = df.loc[df["time"] == start_row["time"], "pnl_stitched"]
            pnl = float(end_row["pnl_stitched"] - start_pnl.iloc[0]) if len(start_pnl) else None
        share_ret = end_row["share"] / start_row["share"] - 1 if start_row["share"] else None
        apr = (1 + share_ret) ** (365.0 / elapsed) - 1 if share_ret is not None and elapsed > 0 else None
        base = start_row["account_value"]
        return {
            "requested_days": days,
            "elapsed_days": elapsed,
            "pnl": pnl,
            "start_av": base,
            "apr": apr,
            "share_return": share_ret,
            "start": str(start_row["time"]),
            "end": str(end_row["time"]),
            "n_samples": int(((df["time"] >= start_row["time"]) & (df["time"] <= end_row["time"])).sum()),
        }
    pnl = end_row["pnl"] - start_row["pnl"]
    # Capital base: account value at start. APR uses start account value so a
    # later deposit does not rewrite the denominator after the fact.
    base = start_row["account_value"]
    apr = (pnl / base) * (365.0 / elapsed) if base > 0 and elapsed > 0 else None
    return {
        "requested_days": days,
        "elapsed_days": elapsed,
        "pnl": pnl,
        "start_av": base,
        "apr": apr,
        "start": str(start_row["time"]),
        "end": str(end_row["time"]),
        "n_samples": int(((df["time"] >= start_row["time"]) & (df["time"] <= end_row["time"])).sum()),
    }


def positions_frame(clearinghouse: dict, vault: str, name: str) -> pd.DataFrame:
    rows = []
    for item in clearinghouse.get("assetPositions") or []:
        pos = item.get("position") or item
        szi = fnum(pos.get("szi"))
        px = fnum(pos.get("entryPx"))
        ntl = fnum(pos.get("positionValue"))
        signed = ntl if szi >= 0 else -ntl
        rows.append(
            {
                "vault": vault,
                "name": name,
                "coin": pos.get("coin"),
                "szi": szi,
                "entry_px": px,
                "position_value": ntl,
                "signed_notional": signed,
                "unrealized_pnl": fnum(pos.get("unrealizedPnl")),
                "leverage": (pos.get("leverage") or {}).get("value"),
            }
        )
    return pd.DataFrame(rows)


def earn_usdc(borrow_lend: dict) -> dict:
    supplied = 0.0
    borrowed = 0.0
    basis = 0.0
    for token, state in borrow_lend.get("tokenToState") or []:
        if int(token) != 0:
            continue
        supplied = fnum((state.get("supply") or {}).get("value"))
        basis = fnum((state.get("supply") or {}).get("basis"))
        borrowed = fnum((state.get("borrow") or {}).get("value"))
    return {"supplied": supplied, "basis": basis, "borrowed": borrowed, "accrued": supplied - basis}


def walk_book(levels: list, notional: float, side: str) -> dict:
    """Walk bids or asks until `notional` USD is filled. side='buy' lifts asks."""
    remaining = float(notional)
    spent = 0.0
    qty = 0.0
    filled_levels = 0
    worst = None
    best = fnum(levels[0]["px"]) if levels else None
    for lvl in levels:
        px = fnum(lvl["px"])
        sz = fnum(lvl["sz"])
        level_ntl = px * sz
        take = min(remaining, level_ntl)
        if take <= 0:
            break
        spent += take
        qty += take / px
        remaining -= take
        filled_levels += 1
        worst = px
        if remaining <= 1e-9:
            break
    filled = remaining <= 1e-6
    vwap = spent / qty if qty else None
    if best and vwap:
        impact = (vwap / best - 1) if side == "buy" else (1 - vwap / best)
    else:
        impact = None
    return {
        "requested": notional,
        "filled": filled,
        "filled_notional": spent,
        "unfilled": max(0.0, remaining),
        "vwap": vwap,
        "best": best,
        "worst": worst,
        "impact": impact,
        "levels_used": filled_levels,
        "levels_available": len(levels),
        "book_notional": sum(fnum(l["px"]) * fnum(l["sz"]) for l in levels),
    }


def hl_levels(book: dict, side: str) -> list:
    # l2Book levels: [bids, asks]
    bids, asks = book["levels"]
    return asks if side == "buy" else bids


def binance_levels(book: dict, side: str) -> list:
    raw = book["asks"] if side == "buy" else book["bids"]
    return [{"px": px, "sz": sz} for px, sz in raw]


def concentration(followers: list, tvl: float) -> dict:
    eq = sorted((fnum(f["vaultEquity"]) for f in followers), reverse=True)
    shares = [e / tvl for e in eq] if tvl else []
    def top(n):
        return sum(eq[:n]), sum(shares[:n])
    hhi = sum(s * s for s in shares)
    return {
        "n_listed": len(eq),
        "listed_equity": sum(eq),
        "listed_share": sum(eq) / tvl if tvl else None,
        "top1": top(1),
        "top5": top(5),
        "top10": top(10),
        "hhi_listed_vs_tvl": hhi,
        "note": "Shares use vault TVL as the denominator. Followers beyond the API list are omitted, so HHI is incomplete.",
    }


def print_window(label: str, start_ms, end_ms, extra: str = "") -> None:
    print(f"{label}: {iso_utc(start_ms)} -> {iso_utc(end_ms)}{(' | ' + extra) if extra else ''}")


def _signed_fill(row: dict) -> float:
    sz = fnum(row.get("sz"))
    return sz if row.get("side") == "B" else -sz


def live_book(clearinghouse: dict) -> tuple[dict, dict]:
    """Signed size and mark price from a clearinghouse snapshot."""
    pos, marks = {}, {}
    for item in clearinghouse.get("assetPositions") or []:
        p = item.get("position") or item
        coin = p.get("coin")
        szi = fnum(p.get("szi"))
        pos[coin] = szi
        if szi:
            marks[coin] = fnum(p.get("positionValue")) / abs(szi)
    return pos, marks


def _first_fill(fills: list) -> dict:
    ordered = sorted(fills, key=lambda r: (int(r["time"]), int(r.get("tid") or 0)))
    t0 = int(ordered[0]["time"])
    same = [r for r in ordered if int(r["time"]) == t0]
    if len(same) == 1:
        return same[0]
    ends = {round(fnum(r.get("startPosition")) + _signed_fill(r), 8) for r in same}
    candidates = [r for r in same if round(fnum(r.get("startPosition")), 8) not in ends]
    return candidates[0] if len(candidates) == 1 else same[0]


def rebuild_delta_path(fills: list, clearinghouse: dict) -> dict:
    """Rebuild signed notional from fills, carrying coins that did not trade.

    Each fill's startPosition is the exchange size before that fill. Coins with
    no fill in the window keep their live size. Untraded coins are marked at the
    pull-time clearinghouse mark. A coin that later trades is marked at the fill
    price after that fill, and at the live mark before it when one exists.
    """
    live, marks = live_book(clearinghouse)
    by_coin: dict[str, list] = {}
    for row in fills:
        by_coin.setdefault(row["coin"], []).append(row)

    pos = dict(live)
    last_px = dict(marks)
    for coin, coin_fills in by_coin.items():
        first = _first_fill(coin_fills)
        pos[coin] = fnum(first.get("startPosition"))
        if coin not in last_px:
            last_px[coin] = fnum(first.get("px"))

    def snapshot() -> tuple[float, float, int]:
        net = 0.0
        gross = 0.0
        unmarked = 0
        for coin, sz in pos.items():
            if abs(sz) < 1e-12:
                continue
            px = last_px.get(coin)
            if px is None:
                unmarked += 1
                continue
            notional = sz * px
            net += notional
            gross += abs(notional)
        return net, gross, unmarked

    start_net, _, start_unmarked = snapshot()
    times, nets, grosses = [], [], []
    for row in sorted(fills, key=lambda r: (int(r["time"]), int(r.get("tid") or 0))):
        coin = row["coin"]
        pos[coin] = fnum(row.get("startPosition")) + _signed_fill(row)
        last_px[coin] = fnum(row.get("px"))
        net, gross, _ = snapshot()
        times.append(int(row["time"]))
        nets.append(net)
        grosses.append(gross)

    mismatches = []
    mismatch_notional = 0.0
    for coin in sorted(set(pos) | set(live)):
        end_sz = pos.get(coin, 0.0)
        live_sz = live.get(coin, 0.0)
        if abs(end_sz - live_sz) <= 1e-4:
            continue
        px = last_px.get(coin) or marks.get(coin) or 0.0
        gap = (end_sz - live_sz) * px
        mismatches.append({"coin": coin, "rebuilt": end_sz, "live": live_sz, "notional": gap})
        mismatch_notional += abs(gap)

    end_net, _, end_unmarked = snapshot()
    live_net = sum(sz * marks[coin] for coin, sz in live.items() if sz and coin in marks)
    path = pd.DataFrame({"time_ms": times, "net_delta": nets, "gross": grosses})
    if len(path):
        path["time"] = pd.to_datetime(path["time_ms"], unit="ms", utc=True)
        abs_idx = path["net_delta"].abs().idxmax()
        abs_max = float(path.loc[abs_idx, "net_delta"])
        abs_max_time = int(path.loc[abs_idx, "time_ms"])
    else:
        abs_max = None
        abs_max_time = None
    return {
        "path": path,
        "start_net": start_net,
        "end_net": end_net,
        "live_net": live_net,
        "min_net": float(path["net_delta"].min()) if len(path) else None,
        "max_net": float(path["net_delta"].max()) if len(path) else None,
        "abs_max": abs_max,
        "abs_max_time": abs_max_time,
        "mismatches": mismatches,
        "mismatch_notional": mismatch_notional,
        "untraded_live": sorted(set(live) - set(by_coin)),
        "start_unmarked": start_unmarked,
        "end_unmarked": end_unmarked,
    }
