"""I7.4: a sourced, dated fee table (HK and US), and what it does to the books.

Run:   python3 course_lab/experiments/i7_fees.py      (numpy + pandas, about 20 s)

Where the rows come from
  Every rate below is typed ONCE, from research/quant/R6_market_structure_venues.md (section and tag in the `r6_ref` and `tag` columns).
    tag V          Hong Kong, R6 section 1.6: read on the HKEX, GovHK and IRD pages by R6's first researcher on 2026-10-20.
    tag V-search   US, R6 section 2.3: seen through search results restricted to the primary sources; the pages were NOT opened.
                   Every V-search row is [FACT-TBC] in the lesson and is on the "Verify before filming" list.
    tag UNVERIFIED a row that exists only to say "we do not know": its rate is empty and the lookup refuses to use it.
  `as_of` is the date R6 recorded the row (2026-10-20). This course build did not re-open any page (the hosts are blocked here).
  Empty valid_from = R6 gives the old rate but not the day it started. The lookup refuses to guess those dates.
  No blended or "all-in" fee is stored or computed anywhere. Broker commission, platform fees, FX, exchange rebates, borrow and
  ADR fees are NOT in R6, so they are NOT in the table; they are listed as missing lines.

What it computes
  1. fee_table.csv            the table (the single source of truth for the I7.4 demo and the lesson)
  2. fee_dated_drag.csv       a book that turns over 38.7 units a year, run through 2021-01-04 to 2026-10-20 with the dated stamp-duty rows,
                              against today's rate typed as a constant (the mistake). Weekdays stand in for trading days: an approximation.
  3. fee_lines_per_unit.csv   each Hong Kong and US line in basis points per unit traded for the momentum book, line by line
  4. fee_rerank.csv           net Sharpe of three books after spread only, after Hong Kong stamp duty alone, after the five Hong Kong
                              lines added one by one (each line stays its own column), and after the two US lines on two as-of dates
  5. fees_summary.json        headline numbers
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from i7_common import START, CostEngine, decile_weights, momentum_scores, run_fills, save_csv, save_json, setup, sharpe
import strategies as legacy  # noqa: E402

AS_OF = "2026-10-20"
OPEN = "2100-12-31"
HKEX_FEES = "https://www.hkex.com.hk/Services/Rules-and-Forms-and-Fees/Fees/Securities-(Hong-Kong)/Trading/Transaction?sc_lang=en"
HKEX_CLEAR = "https://www.hkex.com.hk/Services/Rules-and-Forms-and-Fees/Fees/Securities-(Hong-Kong)/Clearing-and-Settlement/Operational?sc_lang=en"
GOVHK = "https://www.gov.hk/en/residents/taxes/stamp/stamp_duty_rates.htm"
IRD = "https://www.ird.gov.hk/eng/pdf/sd_stock_rates.pdf"
SEC31 = "https://www.sec.gov/rules-regulations/fee-rate-advisories/2026-2"
SEC31_25 = "https://www.sec.gov/rules-regulations/fee-rate-advisories/2025-2"
TAF_SCHED = "https://www.finra.org/rules-guidance/rule-filings/sr-finra-2024-019/fee-adjustment-schedule"
TAF_PAUSE = "https://www.finra.org/rules-guidance/rule-filings/sr-finra-2026-021"
ACCESS = "https://www.sec.gov/files/rules/exorders/2026/34-105656.pdf"

# line, venue, side, unit, rate, minimum, maximum, valid_from, valid_to, source_url, tag, r6_ref, note
ROWS = [
    ("hk_stamp_duty", "HK", "both", "pct_of_consideration", 0.10, None, None, "2001-09-01", "2021-07-31", IRD, "V", "1.6", "every bought note and every sold note; IRD history"),
    ("hk_stamp_duty", "HK", "both", "pct_of_consideration", 0.13, None, None, "2021-08-01", "2023-11-16", IRD, "V", "1.6", ""),
    ("hk_stamp_duty", "HK", "both", "pct_of_consideration", 0.10, None, None, "2023-11-17", OPEN, GOVHK, "V", "1.6", "GovHK page last revised May 2026; rounded up to the next HK$1 per note"),
    ("hk_stamp_duty_etf", "HK", "both", "pct_of_consideration", 0.0, None, None, "2015-02-13", OPEN, "https://www.hkex.com.hk/News/Market-Communications/2015/150204news?sc_lang=en", "V", "1.6", "listed ETFs are exempt"),
    ("hk_hkex_trading_fee", "HK", "both", "pct_of_consideration", 0.005, None, None, None, "2022-12-31", HKEX_FEES, "V", "1.6", "R6 says 'was 0.005%' and gives no start day"),
    ("hk_hkex_trading_fee", "HK", "both", "pct_of_consideration", 0.00565, None, None, "2023-01-01", OPEN, HKEX_FEES, "V", "1.6", ""),
    ("hk_sfc_levy", "HK", "both", "pct_of_consideration", 0.003, None, None, "2010-10-01", "2014-10-31", HKEX_FEES, "V", "1.6", ""),
    ("hk_sfc_levy", "HK", "both", "pct_of_consideration", 0.0027, None, None, "2014-11-01", OPEN, HKEX_FEES, "V", "1.6", ""),
    ("hk_afrc_levy", "HK", "both", "pct_of_consideration", 0.00015, None, None, "2022-01-01", OPEN, HKEX_FEES, "V", "1.6", "R6 gives no earlier row: before 2022 the table does not know"),
    ("hk_investor_compensation_levy", "HK", "both", "pct_of_consideration", 0.0, None, None, "2005-12-19", OPEN, HKEX_FEES, "V", "1.6", "0.002% on paper, suspended by the SFC since 19 Dec 2005"),
    ("hk_ccass_settlement_fee", "HK", "both", "pct_of_consideration", 0.002, 2.0, 100.0, None, "2025-06-29", HKEX_CLEAR, "V", "1.6", "HK$2 minimum, HK$100 maximum per side; R6 gives no start day"),
    ("hk_ccass_settlement_fee", "HK", "both", "pct_of_consideration", 0.0042, None, None, "2025-06-30", OPEN, HKEX_CLEAR, "V", "1.6", "no minimum or maximum; the exact day is V-sec (Computershare notice)"),
    ("us_sec_section31", "US", "sell", "usd_per_million_of_sales", 27.80, None, None, None, "2025-05-13", SEC31_25, "V-search", "2.3", "FY2024-25 rate; R6 gives no start day"),
    ("us_sec_section31", "US", "sell", "usd_per_million_of_sales", 0.0, None, None, "2025-05-14", "2026-04-03", SEC31_25, "V-search", "2.3", "the formula gave a negative number; the SEC floored it at zero"),
    ("us_sec_section31", "US", "sell", "usd_per_million_of_sales", 20.60, None, None, "2026-04-04", OPEN, SEC31, "V-search", "2.3", "can change when the FY2027 appropriation is enacted"),
    ("us_finra_taf", "US", "sell", "usd_per_share_sold", 0.000166, None, 8.30, None, "2025-12-31", TAF_SCHED, "V-search", "2.3", "maximum USD 8.30 per trade; R6 gives no start day"),
    ("us_finra_taf", "US", "sell", "usd_per_share_sold", 0.000195, None, 9.79, "2026-01-01", "2026-09-30", TAF_SCHED, "V-search", "2.3", "maximum USD 9.79 per trade"),
    ("us_finra_taf", "US", "sell", "usd_per_share_sold", 0.0, None, None, "2026-10-01", "2026-12-31", TAF_PAUSE, "V-search", "2.3", "SR-FINRA-2026-021, filed immediately effective; no SEC order suspending it was found"),
    ("us_finra_taf", "US", "sell", "usd_per_share_sold", None, None, None, "2027-01-01", OPEN, TAF_PAUSE, "UNVERIFIED", "2.3", "'prior rates return' says the filing; the 2027 rate is UNVERIFIED, so the rate is left empty"),
    ("us_access_fee_cap", "US", "both", "usd_per_share_cap", 0.003, None, None, None, OPEN, ACCESS, "V-search", "2.7", "a CAP not a charge; the cut to USD 0.001 is deferred; Nov 2026 vs Nov 2027 conflict flag open in R6"),
]
COLUMNS = ["line", "venue", "side", "unit", "rate", "minimum", "maximum", "valid_from", "valid_to", "source_url", "tag", "r6_ref", "note"]
MISSING_LINES = ["broker commission", "platform fees", "FX conversion", "exchange access fees and rebates by venue", "borrow and locate fees", "ADR fees",
                 "mainland Stock Connect charges (R6 1.8 lists them [V]; not used here)"]


def build_table() -> pd.DataFrame:
    df = pd.DataFrame(ROWS, columns=COLUMNS)
    df["retrieved_on"] = AS_OF
    df["as_of"] = AS_OF
    return df


def check_table(df: pd.DataFrame) -> dict:
    """The three tests the lesson names: sources on every row, no overlaps, and what the lookup refuses."""
    assert df.source_url.str.startswith("http").all() and df.retrieved_on.notna().all() and df.as_of.notna().all()
    known = df.dropna(subset=["valid_from"]).copy()
    known["a"], known["b"] = pd.to_datetime(known.valid_from), pd.to_datetime(known.valid_to.replace(OPEN, "2262-04-11"))
    overlaps = 0
    for _, grp in known.groupby(["line", "side"]):
        grp = grp.sort_values("a")
        overlaps += int((grp.a.iloc[1:].to_numpy() <= grp.b.iloc[:-1].to_numpy()).sum())
    assert overlaps == 0, "overlapping rows"
    return {"rows": int(len(df)), "lines": int(df.line.nunique()), "overlaps": overlaps, "rows_with_unknown_start": int(df.valid_from.isna().sum()),
            "rows_V": int((df.tag == "V").sum()), "rows_V_search": int((df.tag == "V-search").sum()), "rows_unverified": int((df.tag == "UNVERIFIED").sum())}


def rate_on(df: pd.DataFrame, line: str, day: str) -> float:
    d = pd.Timestamp(day)
    sel = df[(df.line == line) & df.valid_from.notna()]
    hit = sel[(pd.to_datetime(sel.valid_from) <= d) & (d <= pd.to_datetime(sel.valid_to.replace(OPEN, "2262-04-11")))]
    if len(hit) != 1 or pd.isna(hit.rate.iloc[0]):
        raise LookupError(f"no single sourced rate for {line} on {day}")
    return float(hit.rate.iloc[0])


def main():
    g, panel = setup()
    fees = build_table()
    chk = check_table(fees)
    save_csv("fee_table", fees)

    # ---- 2. dated versus constant stamp duty over a real calendar (arithmetic, no market data) ----
    days = pd.bdate_range("2021-01-04", "2026-10-20")
    stamp_bps = np.array([rate_on(fees, "hk_stamp_duty", d.strftime("%Y-%m-%d")) * 100 for d in days])      # pct -> bps
    daily_units = 38.7 / 252                                                         # the momentum book's turnover, units per day
    dated = (stamp_bps / 1e4 * daily_units)
    const10, const13 = np.full(len(days), 10.0), np.full(len(days), 13.0)
    out = pd.DataFrame({"date": days, "stamp_bps": stamp_bps, "dated_cum_drag_pct": np.cumsum(dated) * 100,
                        "const_10bps_cum_drag_pct": np.cumsum(const10 / 1e4 * daily_units) * 100,
                        "const_13bps_cum_drag_pct": np.cumsum(const13 / 1e4 * daily_units) * 100})
    save_csv("fee_dated_drag", out)
    gap_pct = float(out.dated_cum_drag_pct.iloc[-1] - out.const_10bps_cum_drag_pct.iloc[-1])
    years = len(days) / 252

    # ---- 3. each line, per unit traded, for the momentum book ----
    scores = momentum_scores(panel)
    books = {"momentum_5d": decile_weights(panel, scores, 5), "momentum_21d": decile_weights(panel, scores, 21),
             "strategy_zero": legacy.breakout(g, 20, 10, panel.pit)}
    f5 = run_fills(panel, books["momentum_5d"], 1.0)
    t5 = float(f5.turnover[START:].mean() * 252)
    hk_lines = {"hk_stamp_duty": rate_on(fees, "hk_stamp_duty", "2026-10-20"), "hk_hkex_trading_fee": rate_on(fees, "hk_hkex_trading_fee", "2026-10-20"),
                "hk_sfc_levy": rate_on(fees, "hk_sfc_levy", "2026-10-20"), "hk_afrc_levy": rate_on(fees, "hk_afrc_levy", "2026-10-20"),
                "hk_ccass_settlement_fee": rate_on(fees, "hk_ccass_settlement_fee", "2026-10-20")}
    hk_bps = {k: v * 100 for k, v in hk_lines.items()}                                  # pct of consideration -> bps per unit traded (each unit is one side)
    s31 = rate_on(fees, "us_sec_section31", "2026-10-20")                               # USD per million of sales
    taf_sep, taf_oct = rate_on(fees, "us_finra_taf", "2026-09-30"), rate_on(fees, "us_finra_taf", "2026-10-26")
    px = np.vstack([g.close[:1], g.close[:-1]])                                         # previous unadjusted close, USD per share
    lines_rows = [{"line": k, "bps_per_unit_traded": v, "drag_pct_per_year_at_38.7x": v / 1e4 * t5 * 100, "applies_to": "every unit traded (buy and sell)"} for k, v in hk_bps.items()]
    lines_rows.append({"line": "us_sec_section31 (as of 2026-10-26)", "bps_per_unit_traded": 0.5 * s31 / 1e6 * 1e4, "drag_pct_per_year_at_38.7x": 0.5 * s31 / 1e6 * t5 * 100,
                       "applies_to": "sales only: half of the units traded"})

    def us_cost(W, taf_usd_per_share):
        f = run_fills(panel, W, 1.0)
        eng = CostEngine(g, f.exec_w)
        sale_bps = s31 / 1e6 * 1e4 + taf_usd_per_share / np.maximum(px, 0.01) * 1e4      # per unit SOLD, bps; TAF cap ignored (small orders)
        return f, (eng.traded * 0.5 * sale_bps).sum(axis=1) / 1e4

    f_, c_sep = us_cost(books["momentum_5d"], taf_sep)
    lines_rows.append({"line": "us_finra_taf (as of 2026-09-30, USD 0.000195/share)", "bps_per_unit_traded": float((c_sep - 0.5 * s31 / 1e6 * f_.turnover)[START:].sum() / f_.turnover[START:].sum() * 1e4),
                       "drag_pct_per_year_at_38.7x": float((c_sep - 0.5 * s31 / 1e6 * f_.turnover)[START:].mean() * 252 * 100), "applies_to": "sales only; cap ignored"})
    save_csv("fee_lines_per_unit", pd.DataFrame(lines_rows))

    # ---- 4. re-rank ----
    rr = []
    for name, W in books.items():
        f = run_fills(panel, W, 1.0)
        net = f.net.copy()
        turn = f.turnover
        gross_mean = float(f.gross[START:].mean() * 252 * 100)
        spread_drag = float(f.cost[START:].mean() * 252 * 100)
        hk_drag = sum(hk_bps.values()) / 1e4 * float(turn[START:].mean() * 252) * 100          # the five lines, each already a separate column below
        row = {"book": name, "turnover_x": float(turn[START:].mean() * 252), "gross_mean_pct": gross_mean, "spread_drag_pct": spread_drag,
               "hk_five_lines_drag_pct": hk_drag, "break_even_spread_multiple_spread_only": gross_mean / spread_drag,
               "break_even_spread_multiple_after_hk_lines": (gross_mean - hk_drag) / spread_drag, "spread_only": sharpe(net)}
        row["plus_hk_stamp"] = sharpe(net - hk_bps["hk_stamp_duty"] / 1e4 * turn)
        cum = net.copy()
        for k in ("hk_stamp_duty", "hk_hkex_trading_fee", "hk_sfc_levy", "hk_afrc_levy", "hk_ccass_settlement_fee"):
            cum = cum - hk_bps[k] / 1e4 * turn
            row["after_" + k] = sharpe(cum)
        eng = CostEngine(g, f.exec_w)
        sale = lambda taf: (eng.traded * 0.5 * (s31 / 1e6 * 1e4 + taf / np.maximum(px, 0.01) * 1e4)).sum(axis=1) / 1e4  # noqa: E731
        row["plus_us_lines_asof_2026_09_30"] = sharpe(net - sale(taf_sep))
        row["plus_us_lines_asof_2026_10_26"] = sharpe(net - sale(taf_oct))
        rr.append(row)
    rer = pd.DataFrame(rr)
    for c in ("spread_only", "plus_hk_stamp", "after_hk_ccass_settlement_fee", "plus_us_lines_asof_2026_10_26"):
        rer["rank_" + c] = rer[c].rank(ascending=False).astype(int)
    save_csv("fee_rerank", rer)

    us_drag_pct = float(c_sep[START:].mean() * 252 * 100)
    taf_bps_per_unit_sold = float((c_sep - 0.5 * s31 / 1e6 * f_.turnover)[START:].sum() / (0.5 * f_.turnover[START:].sum()) * 1e4)
    summary = {"as_of": AS_OF, "table_checks": chk, "missing_lines": MISSING_LINES,
               "dated_vs_constant": {"span": "2021-01-04 to 2026-10-20 (weekdays)", "years": years, "units_per_year": 38.7,
                                     "dated_cum_drag_pct": float(out.dated_cum_drag_pct.iloc[-1]), "const_10bps_cum_drag_pct": float(out.const_10bps_cum_drag_pct.iloc[-1]),
                                     "understated_by_pct_of_capital": gap_pct, "stamp_13bps_weekdays": int((stamp_bps == 13).sum()), "weekdays": int(len(days))},
               "hk_bps_per_unit_traded": hk_bps, "hk_share_of_statutory_lines_that_is_stamp": hk_bps["hk_stamp_duty"] / sum(hk_bps.values()),
               "us_sell_side_bps_per_unit_sold": {"section31": s31 / 1e6 * 1e4, "finra_taf_at_0.000195_per_share": taf_bps_per_unit_sold},
               "us_two_lines_drag_pct_per_year_momentum_5d_asof_2026_09_30": us_drag_pct,
               "hk_stamp_drag_pct_per_year_momentum_5d": hk_bps["hk_stamp_duty"] / 1e4 * t5 * 100,
               "rerank": rer.to_dict("records")}
    save_json("fees_summary", summary)
    pd.set_option("display.width", 250)
    print(chk)
    print(fees[["line", "venue", "rate", "valid_from", "valid_to", "tag"]].to_string(index=False))
    print(out.iloc[[0, 150, 700, 1500, -1]].round(3).to_string(index=False))
    print("dated vs constant 10 bps, cumulative drag %:", round(float(out.dated_cum_drag_pct.iloc[-1]), 2), round(float(out.const_10bps_cum_drag_pct.iloc[-1]), 2),
          "| understated by", round(gap_pct, 2), "| 13 bps weekdays", summary["dated_vs_constant"]["stamp_13bps_weekdays"], "of", len(days))
    print(pd.DataFrame(lines_rows).round(4).to_string(index=False))
    print(rer.round(2).T.to_string())
    print("US two lines drag %/yr (momentum 5d, 2026-09-30):", round(us_drag_pct, 4), "| HK stamp drag %/yr:", round(summary["hk_stamp_drag_pct_per_year_momentum_5d"], 2))


if __name__ == "__main__":
    main()
