#!/usr/bin/env python3
"""Write the research notebooks. Edit this file and re-run it."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = '''\
from pathlib import Path
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / "analysis").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from analysis.hl_lib import (
    HLP_PARENT, load_manifest, load_response, latest_pull_dir,
    latest_depositors_dir, load_from, iso_utc, child_addresses,
)
from analysis.metrics import fnum, vault_tvl, history_frame, window_return, earn_usdc, print_window
from analysis.depositors import followers_frame, hlp_flows, ledger_rows

manifest = load_manifest(ROOT)
PULL = latest_pull_dir(ROOT)
print("Cached pull:", manifest["pull_id"])
print("Pulled at:", manifest["pulled_at_utc"])
print("Cache:", PULL.name)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
pd.set_option("display.max_rows", 100)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 140)
plt.rcParams["figure.figsize"] = (10, 4.5)
plt.rcParams["axes.grid"] = True
'''


def nb(cells):
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    notebook["cells"] = cells
    return notebook


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def write(name, cells):
    path = NB / name
    nbf.write(nb(cells), path)
    print("wrote", path)


def notebook_01():
    write(
        "01_apr.ipynb",
        [
            md(
                """# 01 — APR

30-day APR of the HLP vault, the addresses that hold the capital, and the APR after a $1m or $10m deposit.

Every figure is read from the cached pull named below."""
            ),
            code(SETUP),
            md("## Vault addresses and where the capital sits"),
            code(
                '''\
parent = load_response("vaultDetails_parent", ROOT)
tvl, tvl_ts = vault_tvl(parent, "day")
print("Parent:", parent["name"], parent["vaultAddress"])
print(f"TVL ${tvl:,.2f} at {iso_utc(tvl_ts)}")
print("API apr field:", f"{parent['apr']:.2%}")
print("The official docs do not define the lookback of the apr field. The APR below is rebuilt from pnlHistory.")

rows = []
for addr in child_addresses(parent):
    details = load_response(f"vaultDetails_{addr}", ROOT)
    av, av_ts = vault_tvl(details, "day")
    earn = earn_usdc(load_response(f"borrowLendUser_{addr}", ROOT))
    rows.append({
        "name": details["name"],
        "address": addr,
        "account_value": av,
        "share_of_tvl": av / tvl,
        "usdc_lent": earn["supplied"],
        "account_value_time": iso_utc(av_ts),
    })
children = pd.DataFrame(rows).sort_values("account_value", ascending=False)
print(children.to_string(index=False))
print(f"Sum of child account values: ${children['account_value'].sum():,.2f}")

reserve = load_response("borrowLendReserveState_usdc", ROOT)
earn_rate = fnum(reserve["supplyYearlyRate"])
print(f"Current USDC Earn supply rate: {earn_rate:.2%}")
print("borrowLendReserveState returns the current rate only.")
'''
            ),
            md("## 30-day APR from vault PnL"),
            code(
                '''\
month = history_frame(parent, "month")
print_window("parent month history", month["time_ms"].iloc[0], month["time_ms"].iloc[-1], extra=f"{len(month)} samples")
stats = window_return(month, 30)
print(
    f"30d: PnL ${stats['pnl']:,.0f} over {stats['elapsed_days']:.2f} days "
    f"on start account value ${stats['start_av']:,.0f} -> APR {stats['apr']:.2%}"
)
print(f"Window: {stats['start']} to {stats['end']} ({stats['n_samples']} samples)")
print("APR = (end PnL − start PnL) / start account value × 365 / elapsed days.")

daily = month.copy()
daily["pnl_change"] = daily["pnl"].diff()
fig, ax = plt.subplots()
ax.bar(daily["time"].iloc[1:], daily["pnl_change"].iloc[1:], width=0.8, color="#1f4e79")
ax.set_title("HLP PnL change between month-window samples")
ax.set_ylabel("USDC")
fig.tight_layout()
plt.show()
'''
            ),
            md("## APR after a $1m or $10m deposit"),
            code(
                '''\
base_apr = stats["apr"]
print(f"Base 30d APR: {base_apr:.2%}")
print(f"Earn supply rate used for new capital: {earn_rate:.2%}")
print("Assumption: fee and trading dollar PnL stay fixed, and the new deposit earns only the Earn rate.")

base_dollars = base_apr * tvl
rows = []
for extra in (0, 1_000_000, 10_000_000):
    new_tvl = tvl + extra
    new_apr = (base_dollars + extra * earn_rate) / new_tvl
    rows.append({"deposit": extra, "tvl": new_tvl, "apr": new_apr})
dil = pd.DataFrame(rows)
print(dil.to_string(index=False))

fig, ax = plt.subplots()
ax.bar(["current", "+$1m", "+$10m"], dil["apr"] * 100, color="#1f4e79")
ax.axhline(earn_rate * 100, color="#72b7b2", ls="--", label="Earn supply rate")
ax.set_ylabel("APR, percent")
ax.set_title("APR if new capital earns only the Earn rate")
ax.legend()
fig.tight_layout()
plt.show()
'''
            ),
            md(
                """## What this notebook can say

- Child names and addresses are the `name` and `vaultAddress` fields from each child's `vaultDetails`.
- Strategy X account value is almost entirely USDC supplied to HyperCore Earn, from `borrowLendUserState`.
- The 30-day APR uses the parent month window, which is sampled about once a day.
- The diluted APR is the stated assumption applied to that 30-day APR. It is not a forecast."""
            ),
        ],
    )


def notebook_02():
    write(
        "02_market_participants.ipynb",
        [
            md(
                """# 02 — Who else is in the trade

Listed depositors, how long that capital has been in the vault, and two wallets: a recent large deposit and a large exit.

`vaultDetails` returned 100 followers, including a `Leader` row. The Leader row is excluded. The official docs do not state the 100-row cap."""
            ),
            code(SETUP),
            md("## Listed depositors"),
            code(
                '''\
parent = load_response("vaultDetails_parent", ROOT)
tvl, tvl_ts = vault_tvl(parent, "day")
followers, leader = followers_frame(parent)
listed = followers["vaultEquity"].sum()
print(f"TVL ${tvl:,.2f} at {iso_utc(tvl_ts)}")
print(f"Follower rows returned: {len(parent['followers'])}")
print(f"Leader equity excluded: ${fnum(leader[0]['vaultEquity']):,.0f}" if leader else "No Leader row")
print(f"Listed depositors: {len(followers)}")
print(f"Listed equity ${listed:,.0f} = {listed / tvl:.1%} of TVL")
for n in (1, 5, 10):
    top = followers["vaultEquity"].head(n).sum()
    print(f"Top {n}: ${top:,.0f} = {top / tvl:.1%} of TVL")

year = followers[followers["daysFollowing"] >= 365]
print(
    f"Listed equity with daysFollowing >= 365: ${year['vaultEquity'].sum():,.0f} "
    f"= {year['vaultEquity'].sum() / listed:.1%} of listed equity "
    f"({len(year)} wallets)"
)
print("daysFollowing is the vaultDetails field. It counts from vaultEntryTime.")

fig, ax = plt.subplots()
ax.bar(followers["rank"], followers["vaultEquity"] / 1e6, color="#1f4e79")
ax.set_xlabel("Rank by vault equity")
ax.set_ylabel("USDC, millions")
ax.set_title("Listed HLP depositors by equity")
fig.tight_layout()
plt.show()
'''
            ),
            md("## Top 20 listed depositors"),
            code(
                '''\
top20 = followers.head(20).copy()
table = pd.DataFrame({
    "rank": top20["rank"],
    "address": top20["user"],
    "equity": top20["vaultEquity"].map(lambda x: f"${x:,.0f}"),
    "share of TVL": (top20["vaultEquity"] / tvl).map(lambda x: f"{x:.2%}"),
    "days following": top20["daysFollowing"],
    "entry": pd.to_datetime(top20["vaultEntryTime"], unit="ms", utc=True).dt.strftime("%Y-%m-%d"),
})
display(table)
print(
    f"Top 20 equity ${top20['vaultEquity'].sum():,.0f} = "
    f"{top20['vaultEquity'].sum() / tvl:.1%} of TVL"
)
'''
            ),
            md("## Largest depositor, a recent deposit, and a large exit"),
            code(
                '''\
dep_dir = latest_depositors_dir(ROOT)
print("Depositor pull:", dep_dir.name)

top = followers.iloc[0]
print(
    f"Largest listed depositor {top['user']}: ${top['vaultEquity']:,.0f} "
    f"= {top['vaultEquity'] / tvl:.2%} of TVL, daysFollowing {int(top['daysFollowing'])}, "
    f"vaultEntryTime {iso_utc(int(top['vaultEntryTime']))}"
)
print(f"A $10m position is {10_000_000 / top['vaultEquity']:.1f} times the largest listed depositor.")

recent = followers.loc[followers["user"] == "0xd7de50b2870fa4043250c175a44be20a8a8c9a66"].iloc[0]
print(
    f"Recent depositor {recent['user']}: equity ${recent['vaultEquity']:,.0f}, "
    f"daysFollowing {int(recent['daysFollowing'])}, vaultEntryTime {iso_utc(int(recent['vaultEntryTime']))}"
)
recent_rows, recent_incomplete = ledger_rows(load_from(dep_dir, f"ledger_{recent['user']}"))
recent_flows = hlp_flows(recent_rows, recent["user"])
print("Ledger incomplete:" , recent_incomplete)
print(recent_flows[["time", "kind", "usd"]].to_string(index=False))

focus = "0x835024b41ab27f62ece30148a0a7cfb2a62f2855"
ledger = load_response("ledger_parent", ROOT)
print_window(
    "parent ledger",
    ledger["meta"]["first_time"],
    ledger["meta"]["last_time"],
    extra=f"{ledger['meta']['n_rows']} updates",
)
flows = hlp_flows(ledger["rows"])
exits = flows[(flows["kind"] == "withdraw") & (flows["user"] == focus)].copy()
print(f"Parent-vault withdrawals by {focus}:")
print(exits[["time", "usd"]].to_string(index=False))
nov = exits[(exits["time"] >= "2026-11-02") & (exits["time"] < "2026-11-04")]
nov2 = exits[(exits["time"] >= "2026-11-02") & (exits["time"] < "2026-11-03")]
print(f"Withdrawn 2–3 Nov: ${nov['usd'].sum():,.2f} in {len(nov)} withdrawals")
print(
    f"Withdrawn on 2 Nov: ${nov2['usd'].sum():,.2f} from {nov2['time'].min()} to {nov2['time'].max()} "
    f"({(nov2['time'].max() - nov2['time'].min()).total_seconds() / 60:.1f} minutes)"
)

focus_rows, focus_incomplete = ledger_rows(load_from(dep_dir, f"ledger_{focus}"))
focus_flows = hlp_flows(focus_rows, focus)
print("Focus-wallet ledger incomplete:", focus_incomplete)
print(focus_flows[["time", "kind", "usd"]].to_string(index=False))
deps = focus_flows[focus_flows["kind"] == "deposit"]
print(
    f"Deposits: {len(deps)}, ${deps['usd'].sum():,.2f}, "
    f"from {deps['time'].min()} to {deps['time'].max()}"
)
'''
            ),
            md(
                """## What this notebook can say

- Concentration uses the follower list in the main pull's `vaultDetails`. Wallets outside that list are not in these shares.
- `daysFollowing` and `vaultEntryTime` come from that same follower list.
- The 25 Dec deposit and the focus wallet's deposit history come from `userNonFundingLedgerUpdates` in the depositor pull.
- The 2–3 Nov withdrawals come from the parent vault ledger in the main pull. That ledger names the withdrawing user."""
            ),
        ],
    )


def notebook_03():
    write(
        "03_attribution.ipynb",
        [
            md(
                """# 03 — Attribution of the top 20

Public account facts for the 20 largest listed HLP depositors. A name is added only when a cached public source returns one. Addresses stay unlabelled otherwise. This notebook does not identify private individuals.

Account state comes from the depositor pull. Rank and HLP equity in the ranking come from the main pull, so the list matches notebook 02."""
            ),
            code(SETUP),
            code(
                '''\
from analysis.depositors import classify_wallet, public_labels, spot_prices, wallet_profile

dep_dir = latest_depositors_dir(ROOT)
dep_manifest = json.loads((dep_dir / "manifest.json").read_text())
print("Depositor pull:", dep_manifest["pull_id"])
print("Pulled at:", dep_manifest["pulled_at_utc"])
print("Cache:", dep_dir.name)

parent = load_response("vaultDetails_parent", ROOT)
followers, _ = followers_frame(parent)
top20 = followers.head(20).copy()
print("Top 20 addresses match the depositor pull:", list(top20["user"]) == dep_manifest["profiled"])
'''
            ),
            md("## Public labels"),
            code(
                '''\
labels, checked = public_labels(dep_dir)
print("Sources checked:")
for name, url, count in checked:
    print(f"  {name}: {count} records | {url}")

label_rows = []
for addr in top20["user"]:
    hits = labels.get(addr) or []
    label_rows.append({
        "address": addr,
        "label": hits[0][0] if hits else "",
        "source": hits[0][1] if hits else "",
        "source URL": hits[0][2] if hits else "",
    })
label_table = pd.DataFrame(label_rows)
display(label_table)
print(f"Top 20 addresses with a public label: {(label_table['label'] != '').sum()} of {len(label_table)}")
print("An empty Blockscout response means that source returned no metadata for these addresses.")
'''
            ),
            md("## Account classification"),
            code(
                '''\
# Thresholds used only for the class column. They are assumptions, not API fields.
MIN_MONTH_VOLUME = 1_000_000
MIN_PERP_NOTIONAL = 100_000
MIN_STAKED_SHARE = 0.10
print(
    f"Active trader: month volume >= ${MIN_MONTH_VOLUME:,.0f} "
    f"or open perp notional >= ${MIN_PERP_NOTIONAL:,.0f}."
)
print(f"HYPE staker: staked value >= {MIN_STAKED_SHARE:.0%} of the Hyperliquid account value.")
print("Otherwise the wallet is a passive holder, unless userRole or contract code says otherwise.")
print("Class priority: sub-account, vault, contract, active trader, HYPE staker, passive holder.")

prices, names = spot_prices(load_from(dep_dir, "spotMetaAndAssetCtxs"))
listed = set(followers["user"])
rows = []
for rank, addr in zip(top20["rank"], top20["user"]):
    profile = wallet_profile(dep_dir, addr, prices, names)
    hits = labels.get(addr) or []
    sub_in_list = [s for s in profile["sub_accounts"] if s in listed]
    rows.append({
        "rank": int(rank),
        "address": addr,
        "label": hits[0][0] if hits else "",
        "class": classify_wallet(profile, MIN_MONTH_VOLUME, MIN_PERP_NOTIONAL, MIN_STAKED_SHARE),
        "role": profile["role"],
        "account mode": profile["mode"],
        "code": ", ".join(sorted(set(profile["codes"].values()))),
        "HLP equity": profile["hlp"],
        "HL account value": profile["total"],
        "HLP share": profile["hlp"] / profile["total"] if profile["total"] else None,
        "staked": profile["staked"],
        "month volume": profile["vol_month"],
        "perp notional": profile["perp_notional"],
        "sub-accounts": len(profile["sub_accounts"]),
        "sub-accounts in listed followers": len(sub_in_list),
        "balance gap": profile["components"] - profile["total"],
        "unpriced spot": ", ".join(profile["unpriced"]),
    })
attr = pd.DataFrame(rows)
view = attr.copy()
for col in ("HLP equity", "HL account value", "staked", "month volume", "perp notional", "balance gap"):
    view[col] = view[col].map(lambda x: f"${x:,.0f}")
view["HLP share"] = attr["HLP share"].map(lambda x: "" if pd.isna(x) else f"{x:.1%}")
display(view[[
    "rank", "address", "label", "class", "role", "HLP equity",
    "HL account value", "HLP share", "staked", "month volume", "perp notional", "sub-accounts",
]])
print(attr["class"].value_counts().to_string())
'''
            ),
            md("## Sub-accounts and shared masters"),
            code(
                '''\
masters = {}
for addr in top20["user"]:
    role = load_from(dep_dir, f"userRole_{addr}")
    master = ((role.get("data") or {}).get("master") or "").lower()
    if role.get("role") == "subAccount" and master:
        masters.setdefault(master, []).append(addr)
    subs = load_from(dep_dir, f"subAccounts_{addr}") or []
    if subs:
        print(addr, "sub-accounts:")
        for sub in subs:
            sub_addr = sub["subAccountUser"].lower()
            in_top = sub_addr in set(top20["user"])
            in_listed = sub_addr in set(followers["user"])
            print(f"  {sub.get('name')} {sub_addr} | in top 20: {in_top} | in listed followers: {in_listed}")

print()
if masters:
    print("Top 20 addresses that are sub-accounts of the same master:")
    for master, members in masters.items():
        print(f"  {master}: {', '.join(members)}")
else:
    print("No top 20 address has userRole subAccount.")
print("Roles:", sorted({load_from(dep_dir, f"userRole_{a}").get("role") for a in top20["user"]}))
'''
            ),
            md(
                """## What this notebook can say

- Rank is the main-pull `vaultDetails` follower list. Account state is the depositor pull.
- `HLP share` is HLP equity divided by the `portfolio` account value.
- The class column uses the thresholds printed above.
- A blank label means none of the checked public sources returned a name.
- `balance gap` is the sum of priced balances minus the portfolio account value. A non-zero gap is a pricing or account-mode difference, not a second identity."""
            ),
        ],
    )


def main():
    NB.mkdir(parents=True, exist_ok=True)
    notebook_01()
    notebook_02()
    notebook_03()


if __name__ == "__main__":
    main()
