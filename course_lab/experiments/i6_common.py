"""Shared helpers for the Module I6 experiments (AI and alternative-data alpha). Not run on its own.

Imported by i6_*.py (run from the repo root), for example:

    python3 course_lab/experiments/i6_text_pit.py

Conventions (same as Courses 1 and 2): Ground-Truth Market seed 3, evaluation from index 252 (Y01-Y12), the T+1 rule, `t+1_open`
execution, costs from gtm.half_spread_bps. gtm.py, strategies.py, toolkit/*, factory/*, evalkit/* and every existing output are
imported or read, never edited. Outputs of this module go to course_lab/outputs/L2/i6/. Trial registries written to outputs use a
FIXED clock, so a rerun regenerates the files byte for byte.

THE GTM HAS NO TEXT, so this file builds a small SYNTHETIC text layer on top of it. Everything below is SIMULATED and must be labelled
so on screen:

  * Filings   one quarterly filing per stock-spell, each with a printed date, an acceptance timestamp and a bag-of-words body that
              really changes from year to year (so the "Lazy Prices" cosine measure can be computed on actual vectors).
  * Headlines one short news item for about 5% of stock-days, with a publication timestamp, a vendor latency and real strings.
  * "LLM"     a SEEDED FUNCTION with a planted skill level. No model is called anywhere in this course lab (the network is blocked and
              the numbers must be reproducible). The "memorising" model adds a copy of the realised outcome for items published before
              its training cutoff, exactly the device of Course 1 lesson E9.6.

How the planted text effect works (the GTM's returns are never touched). Every item gets a latent tone
    L = a * z(react) + b * z(drift) + sqrt(1 - a^2 - b^2) * noise
where react is the move between the moment the item became known and the first open the honest pipeline can trade, drift is the move
over the next D days from that open, and z() is a rank-normal transform. The text is written FROM L, so it carries information about
the future by construction (a planted weak IC), and most of it sits in the part you cannot trade (react), as in published LLM-news
work. a and b are calibrated, like k_mom in gtm.py, so the honest drift edge is thin but real. They are design choices, not evidence
about real LLM signals.

Timing convention (the clocks): a decision run happens every evening at SNAPSHOT_MIN (20:00). An item known by then is in that day's
row s and trades at the next open E = s + 1. An item known later waits for the next evening. The first open after an item is known is
o. So react = everything between known_at and the open of E.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gtm  # noqa: E402
import strategies as S  # noqa: E402
import quantkit as qk  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L2", "i6")
L1 = os.path.join(LAB, "outputs", "L1")
START = 252
CUTOFF = START + 8 * 252                       # first day the "model's" training data does NOT cover (start of Y09), as in E9.6
FIXED_CLOCK = lambda: "2026-10-26T00:00:00Z"   # noqa: E731
OPEN_MIN, CLOSE_MIN, SNAPSHOT_MIN = 570, 960, 1200
DRIFT_DAYS = 10                                # D: how long the planted drift lasts
A_REACT, B_DRIFT = 0.05, 0.05                  # planted loadings of the latent tone on the untradable reaction and on the tradable drift
_ND = NormalDist()


# ---------------------------------------------------------------------------------------------------- io
def ensure_out() -> str:
    os.makedirs(OUT, exist_ok=True)
    return OUT


def save_json(name: str, obj) -> str:
    ensure_out()
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def save_csv(name: str, df: pd.DataFrame, **kw) -> str:
    ensure_out()
    path = os.path.join(OUT, name)
    df.to_csv(path, index=False, float_format=kw.pop("float_format", "%.4f"), **kw)
    return path


def setup(seed: int = 3):
    g = gtm.generate(gtm.GTMConfig(seed=seed))
    pit = (g.sid >= 0) & (g.age >= 1)
    return g, pit


# ---------------------------------------------------------------------------------------------------- small maths
def rank_normal(x: np.ndarray) -> np.ndarray:
    """Rank-normal scores (NaN stays NaN). Stops a -50% delisting day from dominating a z-score."""
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    n = int(ok.sum())
    if n == 0:
        return out
    ranks = np.empty(n)
    ranks[np.argsort(x[ok], kind="stable")] = np.arange(1, n + 1)
    out[ok] = [_ND.inv_cdf((r - 0.5) / n) for r in ranks]
    return out


def sharpe(x, start: int = 0) -> float:
    x = np.asarray(x, float)[start:]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(252)) if x.std() > 0 else float("nan")


def sharpe_se(x) -> float:
    """Approximate standard error of an annualised Sharpe ratio: sqrt((1 + SR^2 / 2) / years)."""
    x = np.asarray(x, float)
    sr = sharpe(x)
    return math.sqrt((1 + 0.5 * sr * sr) / (len(x) / 252))


def tstat(x) -> float:
    """t = Sharpe x sqrt(years) [MATH]."""
    x = np.asarray(x, float)
    return sharpe(x) * math.sqrt(len(x) / 252)


def text_hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------------- names and spells
_SYL = ["ar", "bel", "cor", "dra", "el", "fen", "gal", "hor", "ix", "jun", "kal", "lum", "mar", "nor", "ob", "pra", "qui", "ros",
        "sul", "tav", "um", "vel", "wyn", "xan", "yor", "zen", "bra", "cri", "dov", "fyr", "gro", "hal", "ist", "jor", "kes", "lor",
        "mon", "nex", "ovi", "pol"]
_SUFFIX = ["Corp", "Holdings", "Group", "Systems", "Industries", "Partners", "Labs", "Energy", "Foods", "Networks"]


def entity_name(stock_id: int) -> str:
    """A unique made-up company name per stock id (all names are fictional)."""
    a, b = _SYL[stock_id % 40], _SYL[(stock_id // 40) % 40]
    return f"{(a + b).capitalize()} {_SUFFIX[(stock_id // 1600 + stock_id) % 10]}"


def spells(g) -> list[tuple[int, int, int, int]]:
    """(stock_id, slot, first_trading_day, last_day) for every stock that ever traded."""
    out = []
    T, N = g.sid.shape
    for i in range(N):
        col = g.sid[:, i]
        start = 0
        for t in range(1, T + 1):
            if t == T or col[t] != col[start]:
                sid = int(col[start])
                if sid >= 0:
                    first = start + 1 if g.age[start, i] == 0 else start
                    out.append((sid, i, first, t - 1))
                start = t
    return out


# ---------------------------------------------------------------------------------------------------- timing and the planted effect
def day_minute_to_timestamp(g, day: np.ndarray, minute: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(g.dates.values[day]) + pd.to_timedelta(minute, unit="m")


def snapshot_row(day: np.ndarray, minute: np.ndarray) -> np.ndarray:
    """Honest decision row s: the first 20:00 snapshot at or after known_at."""
    return np.where(minute <= SNAPSHOT_MIN, day, day + 1)


def first_open_after(day: np.ndarray, minute: np.ndarray) -> np.ndarray:
    """o: the first session whose 09:30 open comes after the item is known."""
    return np.where(minute < OPEN_MIN, day, day + 1)


def _window_sum(arr: np.ndarray, sid: np.ndarray, start: np.ndarray, slot: np.ndarray, sid_item: np.ndarray, length: int) -> np.ndarray:
    """Sum of arr[start+k, slot] for k < length, counting only days on which the same stock still sits in the slot."""
    T = arr.shape[0]
    tot = np.zeros(len(start))
    for k in range(length):
        d = start + k
        ok = (d < T) & (d >= 0)
        dd = np.clip(d, 0, T - 1)
        same = ok & (sid[dd, slot] == sid_item)
        tot += np.where(same, np.nan_to_num(arr[dd, slot]), 0.0)
    return tot


_DEMEAN_CACHE: dict = {}


def _market_relative(g):
    """Daily returns minus that day's cross-sectional mean, so the planted text effect is stock-specific, not a market call."""
    key = id(g)
    if key not in _DEMEAN_CACHE:
        out = []
        for a in (g.r, g.r_on, g.r_id):
            with np.errstate(all='ignore'):
                m = np.nanmean(np.where(np.isfinite(a), a, np.nan), axis=1, keepdims=True)
            out.append(a - m)
        _DEMEAN_CACHE.clear()
        _DEMEAN_CACHE[key] = tuple(out)
    return _DEMEAN_CACHE[key]


def react_and_drift(g, day, minute, slot, sid_item, drift_days: int = DRIFT_DAYS):
    """The untradable reaction and the tradable drift of each item (sums of simple returns, [MATH] approximation).

    react = r_on[o] + sum_{k=o}^{E-1} (r_id[k] + r_on[k+1])      (from known_at to the open the honest pipeline trades at)
    drift = r_id[E] + sum_{k=E+1}^{E+D-1} r[k]                     (from that open, D days)
    all returns are market-relative (minus the day's cross-sectional mean).
    """
    s = snapshot_row(day, minute)
    E = s + 1
    o = first_open_after(day, minute)
    rr_, ron_, rid_ = _market_relative(g)
    react = _window_sum(ron_, g.sid, o, slot, sid_item, 1)
    extra = np.maximum(E - o, 0)                       # 0 or 1 (or 2) days between o and E
    for k in range(3):
        m = extra > k
        react += np.where(m, _window_sum(rid_, g.sid, o + k, slot, sid_item, 1) + _window_sum(ron_, g.sid, o + k + 1, slot, sid_item, 1), 0.0)
    drift = _window_sum(rid_, g.sid, E, slot, sid_item, 1) + _window_sum(rr_, g.sid, E + 1, slot, sid_item, drift_days - 1)
    return react, drift, E


def planted_latent(react: np.ndarray, drift: np.ndarray, rng, a: float = A_REACT, b: float = B_DRIFT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L = a z(react) + b z(drift) + sqrt(1 - a^2 - b^2) noise. Also returns z(react), z(drift) for the memorising model's use."""
    zr, zd = rank_normal(react), rank_normal(drift)
    e = rng.standard_normal(len(react))
    L = a * zr + b * zd + math.sqrt(1 - a * a - b * b) * e
    return L, zr, zd


# ---------------------------------------------------------------------------------------------------- headlines
_BUCKETS = [  # (phrases, lexicon score)
    (["slashes full-year guidance", "faces regulatory probe", "recalls flagship product", "reports surprise loss", "loses anchor customer"], -2),
    (["trims quarterly outlook", "reports weaker margins", "delays product launch", "sees softer demand", "notes rising costs"], -1),
    (["announces board meeting", "files routine report", "completes office move", "names new auditor", "schedules investor day"], 0),
    (["posts steady sales growth", "extends supplier contract", "widens product range", "reports firmer margins", "sees improving demand"], 1),
    (["raises full-year guidance", "wins major contract", "reports surprise profit", "announces buyback", "lands anchor customer"], 2),
]
# A general-purpose dictionary: it knows common words and misses finance jargon ("lands anchor customer", "extends supplier contract", ...).
_POS = {"raises", "wins", "buyback", "steady", "firmer"}
_NEG = {"slashes", "probe", "recalls", "trims", "weaker", "softer"}
LEX_CUTS = [-0.84, -0.25, 0.25, 0.84]               # latent-tone cut points for the five buckets (rank-normal scale)


def tone_bucket(L: np.ndarray) -> np.ndarray:
    """0..4 from the latent tone, on the standardised scale (cuts are normal quantiles 20/40/60/80%)."""
    z = (L - np.mean(L)) / np.std(L)
    return np.digitize(z, LEX_CUTS)


MIXED_SHARE = 0.35      # share of non-neutral headlines that carry a cue of the OPPOSITE sign in a minor clause (a dictionary cancels them out)


def make_headline(entity: str, bucket: int, pick: int, mixed: bool = False) -> str:
    """The main clause carries the true tone. A mixed headline adds 'even as it <opposite-sign phrase>'."""
    phrases = _BUCKETS[bucket][0]
    text = f"{entity} {phrases[pick % len(phrases)]}"
    if mixed and bucket != 2:
        minor = _BUCKETS[4 - bucket][0][(pick + 2) % 5]
        text += f" even as it {minor.split(' ', 0)[0]}"
    return text


def lexicon_score(text: str) -> float:
    """A simple dictionary score computed on the REAL string: +1 per positive cue, -1 per negative cue."""
    t = text.lower()
    return float(sum(c in t for c in _POS) - sum(c in t for c in _NEG))


def mask_entity(text: str, entity: str) -> str:
    return text.replace(entity, "[COMPANY]")


def make_news(g, pit, seed: int = 61, p_news: float = 0.05, a: float = A_REACT, b: float = B_DRIFT) -> pd.DataFrame:
    """The synthetic headline corpus (SIMULATED). One row per item, sorted by known_at. See the module docstring."""
    rng = np.random.default_rng(seed)
    T, N = pit.shape
    ok = pit.copy()
    ok[:20] = False
    ok[T - 30:] = False
    day, slot = np.nonzero(ok & (rng.random((T, N)) < p_news))
    n = len(day)
    u = rng.random(n)
    minute = np.where(u < 0.20, rng.uniform(360, OPEN_MIN, n), np.where(u < 0.65, rng.uniform(OPEN_MIN, CLOSE_MIN, n), rng.uniform(CLOSE_MIN, 1320, n))).astype(int)
    latency = rng.integers(1, 21, n)                    # vendor delivery latency, minutes
    known_min = minute + latency
    sid_item = g.sid[day, slot]
    react, drift, E = react_and_drift(g, day, known_min, slot, sid_item)
    L, zr, zd = planted_latent(react, drift, rng, a, b)
    bucket = tone_bucket(L)
    pick = rng.integers(0, 5, n)
    mixed = rng.random(n) < MIXED_SHARE
    ent = np.array([entity_name(int(s)) for s in sid_item])
    text = np.array([make_headline(e, int(b), int(p), bool(m)) for e, b, p, m in zip(ent, bucket, pick, mixed)])
    df = pd.DataFrame({"item_id": np.arange(n), "day": day, "slot": slot, "stock_id": sid_item, "entity": ent, "headline": text,
                       "minute_published": minute, "latency_min": latency, "minute_known": known_min,
                       "published_at": day_minute_to_timestamp(g, day, minute), "known_at": day_minute_to_timestamp(g, day, known_min),
                       "row": snapshot_row(day, known_min), "E": E, "react": react, "drift": drift, "z_react": zr, "z_drift": zd,
                       "latent": L, "bucket": bucket, "mixed": mixed})
    df["text_hash"] = [text_hash(t) for t in df.headline]
    df["lexicon"] = [lexicon_score(t) for t in df.headline]
    df["brand"] = np.random.default_rng(seed + 1).standard_normal(sid_item.max() + 1)[sid_item]   # a stock's persistent "reputation" (for the distraction effect)
    df["z_out"] = rank_normal(df.react.to_numpy() + df.drift.to_numpy())                         # the outcome a memorising model has seen
    df = df[np.isfinite(df.latent)].sort_values("known_at", kind="stable").reset_index(drop=True)
    df["item_id"] = np.arange(len(df))
    return df


# ---------------------------------------------------------------------------------------------------- simulated "LLM" scorer
def sim_llm_scores(df: pd.DataFrame, *, prompt: int, masked: bool, skill_noise: float = 0.45, prompt_noise: float = 0.55,
                   memory: float = 0.0, cutoff_day: int | None = None, mask_leak: float = 0.25, distraction: float = 0.0,
                   model_seed: int = 7) -> np.ndarray:
    """SIMULATED model score for each item. NOT a real model.

    score = L (what the text really says) + shared reading noise + prompt-specific noise
            + memory * z_out        for items known BEFORE the model's training cutoff (the model has seen how it ended)
            + distraction * brand   when the company name is visible (the model is pulled by what it 'knows' about the firm)
    Entity masking removes the name, so the distraction goes away and the memory shrinks to `mask_leak` of itself
    (dates, products and amounts still leak a little).
    """
    n = len(df)
    shared = np.random.default_rng(model_seed).standard_normal(n) * skill_noise
    own = np.random.default_rng(1000 * model_seed + prompt).standard_normal(n) * prompt_noise
    s = df.latent.to_numpy() + shared + own
    if memory > 0 and cutoff_day is not None:
        before = df.day.to_numpy() < cutoff_day
        s = s + memory * (mask_leak if masked else 1.0) * np.where(before, df.z_out.to_numpy(), 0.0)
    if distraction > 0 and not masked:
        s = s + distraction * df.brand.to_numpy()
    return s


# ---------------------------------------------------------------------------------------------------- items -> weights -> P&L
def expanding_sd(row: np.ndarray, score: np.ndarray, min_n: int = 300) -> np.ndarray:
    """For each item, the std of all item scores whose decision row is <= its own row (point-in-time dispersion). inf until min_n items exist."""
    order = np.argsort(row, kind="stable")
    r, s = row[order], score[order].astype(float)
    cs, cs2 = np.cumsum(s), np.cumsum(s * s)
    k = np.searchsorted(r, r, side="right")                 # how many items are known at this item's decision row
    mean = cs[k - 1] / k
    sd = np.sqrt(np.maximum(cs2[k - 1] / k - mean ** 2, 0.0))
    sd = np.where(k >= min_n, sd, np.inf)
    out = np.empty(len(row))
    out[order] = sd
    return out


def item_book(g, pit, row: np.ndarray, slot: np.ndarray, sid_item: np.ndarray, score: np.ndarray, hold: int, *, z_cut: float = 0.0,
              sd_scores: np.ndarray | None = None) -> np.ndarray:
    """The in-force book of scores, T x N. An item enters at its decision row and stays `hold` days while the same stock sits in the slot; a stock
    with two live items takes the mean. Items whose |score| is not above z_cut standard deviations of the scores KNOWN at its own decision row are dropped."""
    T, N = pit.shape
    ok = (row >= 0) & (row < T)
    row, slot, sid_item, score = row[ok], slot[ok], sid_item[ok], score[ok]
    base = score if sd_scores is None else sd_scores[ok]
    sd = expanding_sd(row, base) if z_cut > 0 else np.zeros(len(row))
    keep = (np.abs(score) > z_cut * sd) & (score != 0)
    row, slot, sid_item, score = row[keep], slot[keep], sid_item[keep], score[keep]
    tot = np.zeros((T, N))
    cnt = np.zeros((T, N))
    for k in range(hold):
        r = row + k
        v = r < T
        rr, ss, si, sc = r[v], slot[v], sid_item[v], score[v]
        same = g.sid[rr, ss] == si
        np.add.at(tot, (rr[same], ss[same]), sc[same])
        np.add.at(cnt, (rr[same], ss[same]), 1.0)
    return np.divide(tot, cnt, out=np.zeros_like(tot), where=cnt > 0)


def book_to_weights(avg: np.ndarray, pit: np.ndarray, gross: float = 2.0) -> np.ndarray:
    """Long positive / short negative scores, dollar-neutral, each side gets gross/2 split equally; flat on days when either side is empty."""
    long, short = (avg > 0) & pit, (avg < 0) & pit
    nl, ns = long.sum(1, keepdims=True), short.sum(1, keepdims=True)
    both = (nl > 0) & (ns > 0)
    w = np.where(long & both, (gross / 2) / np.maximum(nl, 1), 0.0)
    return np.where(short & both, -(gross / 2) / np.maximum(ns, 1), w)


def item_weights(g, pit, row, slot, sid_item, score, hold: int, *, z_cut: float = 0.0, gross: float = 2.0, sd_scores: np.ndarray | None = None) -> np.ndarray:
    return book_to_weights(item_book(g, pit, row, slot, sid_item, score, hold, z_cut=z_cut, sd_scores=sd_scores), pit, gross)


def run_weights(g, w: np.ndarray, execution: str = "t+1_open", cost_mult: float = 1.0) -> dict:
    return gtm.pnl_from_weights(g, w, execution, cost_mult=cost_mult)


def tear(x, start: int = START) -> dict:
    return qk.tear_sheet(x, start=start)


def split_sharpes(x: np.ndarray, start: int = START, cutoff: int = CUTOFF) -> dict:
    """Sharpe (with approximate standard errors) before and after the model's training cutoff."""
    pre, post = np.asarray(x)[start:cutoff], np.asarray(x)[cutoff:]
    return {"sharpe_before": round(sharpe(pre), 2), "se_before": round(sharpe_se(pre), 2), "sharpe_after": round(sharpe(post), 2),
            "se_after": round(sharpe_se(post), 2), "years_before": round(len(pre) / 252, 1), "years_after": round(len(post) / 252, 1)}


# ---------------------------------------------------------------------------------------------------- the news pipeline (pre-registered shape)
CAP_FLOOR_BN = 3.0      # tradable floor for news-driven turnover: half-spread at US$3bn is 2 + 20 / sqrt(3) = 13.5 bps in the GTM [MATH]
HOLD_DAYS = 20
Z_CUT = 1.0


def cap_mask(g, df: pd.DataFrame, cap_floor: float = CAP_FLOOR_BN) -> np.ndarray:
    cap = g.cap_bn[df.day.to_numpy(), df.slot.to_numpy()]
    return np.isfinite(cap) & (cap >= cap_floor)


def news_pnl(g, pit, df: pd.DataFrame, score: np.ndarray, *, hold: int = HOLD_DAYS, z_cut: float = Z_CUT, cap_floor: float = CAP_FLOOR_BN,
             row_shift: int = 0, execution: str = "t+1_open", cost_mult: float = 1.0, sd_scores: np.ndarray | None = None) -> dict:
    """score per item -> dollar-neutral weights -> gtm.pnl_from_weights. row_shift=-1 is the date-join bug (item used one row early).
    Items with score 0 are never traded. z_cut is measured in standard deviations of the scores known at each item's decision row
    (sd_scores: the scores that define that dispersion; default the scores themselves)."""
    m = cap_mask(g, df, cap_floor)
    w = item_weights(g, pit, df.row.to_numpy()[m] + row_shift, df.slot.to_numpy()[m], df.stock_id.to_numpy()[m], score[m], hold, z_cut=z_cut, sd_scores=None if sd_scores is None else sd_scores[m])
    out = run_weights(g, w, execution, cost_mult)
    out["w"] = w
    return out
