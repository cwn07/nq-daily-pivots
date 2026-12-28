import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import requests
import yfinance as yf
from matplotlib.patches import Rectangle

WEBHOOK_URL = os.environ["DISCORD_WEBHOOK_URL"]
EST = ZoneInfo("America/New_York")


# ==========================================
# 1. FETCH OPTIONS DATA FOR GEX LEVELS
# ==========================================
def fetch_cboe_gex(symbol_code, spot_price):
    """Fetch delayed options chain from CBOE and compute Net GEX per strike."""
    url = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol_code}.json"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(url, headers=headers, timeout=15)
        res.raise_for_status()
        options = res.json().get("data", {}).get("options", [])
        if not options:
            return pd.DataFrame()

        rows = []
        for opt in options:
            sym = opt.get("option", "")
            if len(sym) < 15:
                continue
            opt_type = sym[-9]
            if opt_type not in ("C", "P"):
                continue
            try:
                strike = int(sym[-8:]) / 1000.0
            except ValueError:
                continue

            oi = float(opt.get("open_interest") or 0)
            gamma = float(opt.get("gamma") or 0)
            if oi <= 0 or gamma <= 0:
                continue

            # Focus on strikes within +/- 8% of spot for intraday relevance
            if abs(strike - spot_price) / spot_price > 0.08:
                continue

            gex = gamma * oi * 100 * (spot_price ** 2) * 0.01
            if opt_type == "P":
                gex = -gex

            rows.append(
                {
                    "strike": strike,
                    "type": opt_type,
                    "oi": oi,
                    "gamma": gamma,
                    "gex": gex,
                }
            )

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        return (
            df.groupby("strike")
            .agg(
                net_gex=("gex", "sum"),
                call_gex=("gex", lambda s: s[s > 0].sum()),
                put_gex=("gex", lambda s: s[s < 0].sum()),
                total_oi=("oi", "sum"),
            )
            .reset_index()
        )
    except Exception as e:
        print(f"CBOE fetch warning for {symbol_code}: {e}")
        return pd.DataFrame()


def fetch_yf_oi_fallback(yf_symbol, spot_price):
    """Fallback using yfinance Open Interest walls if CBOE blocks or fails."""
    try:
        ticker = yf.Ticker(yf_symbol)
        expirations = ticker.options[:3]
        if not expirations:
            return pd.DataFrame()

        rows = []
        for exp in expirations:
            chain = ticker.option_chain(exp)
            for opt_type, part in (("C", chain.calls), ("P", chain.puts)):
                if part is None or part.empty:
                    continue
                for _, row in part.iterrows():
                    strike = float(row.get("strike") or 0)
                    oi = float(row.get("openInterest") or 0)
                    if oi <= 0 or abs(strike - spot_price) / spot_price > 0.08:
                        continue
                    rows.append(
                        {
                            "strike": strike,
                            "type": opt_type,
                            "oi": oi,
                            "gex": oi if opt_type == "C" else -oi,
                        }
                    )

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        return (
            df.groupby("strike")
            .agg(
                net_gex=("gex", "sum"),
                call_gex=("gex", lambda s: s[s > 0].sum()),
                put_gex=("gex", lambda s: s[s < 0].sum()),
                total_oi=("oi", "sum"),
            )
            .reset_index()
        )
    except Exception as e:
        print(f"yfinance OI fallback warning for {yf_symbol}: {e}")
        return pd.DataFrame()


def add_gex_candidates(candidates, gex_df, ratio, current_price, base_weight, tag):
    if gex_df.empty:
        return

    top = gex_df.reindex(
        gex_df["net_gex"].abs().sort_values(ascending=False).index
    ).head(6)
    max_abs = float(top["net_gex"].abs().max())
    if max_abs <= 0:
        return

    for _, row in top.iterrows():
        mapped_nq = float(row["strike"]) * ratio
        strength = abs(float(row["net_gex"])) / max_abs
        call_g = float(row["call_gex"])
        put_g = abs(float(row["put_gex"]))

        # Heavy positive call gamma below price acts as a strong ds floor;
        # extreme GEX barrier above price acts as a strong us ceiling.
        is_floor = (
            mapped_nq < current_price
            and strength >= 0.65
            and (call_g > put_g * 1.8 or put_g > call_g * 2.2)
        )
        is_ceiling = mapped_nq > current_price and strength >= 0.75

        candidates.append(
            {
                "price": mapped_nq,
                "weight": base_weight + (2.5 * strength),
                "tag": tag,
                "is_extreme_floor": is_floor,
                "is_extreme_ceiling": is_ceiling,
            }
        )


# ==========================================
# 2. HELPER FUNCTIONS FOR HTF & SWING LEVELS
# ==========================================
def ensure_est_index(df, is_daily=False):
    if df.empty:
        return df
    out = df.copy()
    if out.index.tz is None:
        if is_daily:
            out.index = out.index.tz_localize(EST)
        else:
            out.index = out.index.tz_localize("UTC").tz_convert(EST)
    else:
        out.index = out.index.tz_convert(EST)
    return out


def extract_htf_levels(df_src, mult, label, today_date, session_high, session_low):
    """Extract PDH/PDL/PDC, CWH/CWL, PWH/PWL, PMH/PML and detect pre-market sweeps."""
    out = []
    if df_src.empty:
        return out

    df = ensure_est_index(df_src, is_daily=True)
    dates = pd.Series(df.index.date, index=df.index)

    # Separate completed prior daily candles from today's incomplete session candle
    completed = df[dates < today_date]
    if completed.empty:
        completed = df

    def maybe_add(raw_price, base_weight, tag):
        price = float(raw_price) * mult
        swept = (
            session_high is not None
            and session_low is not None
            and session_low <= price <= session_high
        )
        out.append(
            {
                "price": price,
                "weight": base_weight + (0.6 if swept else 0.0),
                "tag": f"{tag}_SWEPT" if swept else tag,
                "is_extreme_floor": False,
                "is_extreme_ceiling": False,
            }
        )

    # Previous Day High / Low / Close
    prev_day = completed.iloc[-1]
    maybe_add(prev_day["High"], 4.2, f"{label}_PDH")
    maybe_add(prev_day["Low"], 4.2, f"{label}_PDL")
    maybe_add(prev_day["Close"], 2.5, f"{label}_PDC")

    # Current Week High / Low (completed days in current ISO week)
    iso_cal = df.index.isocalendar()
    today_iso = pd.Timestamp(today_date).isocalendar()
    curr_week = completed[
        (iso_cal.year.loc[completed.index] == today_iso.year)
        & (iso_cal.week.loc[completed.index] == today_iso.week)
    ]
    if not curr_week.empty:
        maybe_add(curr_week["High"].max(), 3.6, f"{label}_CWH")
        maybe_add(curr_week["Low"].min(), 3.6, f"{label}_CWL")

    # Previous Calendar Week High / Low
    prev_week_date = today_date - timedelta(days=7)
    prev_iso = pd.Timestamp(prev_week_date).isocalendar()
    prev_week = df[
        (iso_cal.year == prev_iso.year) & (iso_cal.week == prev_iso.week)
    ]
    if not prev_week.empty:
        maybe_add(prev_week["High"].max(), 3.9, f"{label}_PWH")
        maybe_add(prev_week["Low"].min(), 3.9, f"{label}_PWL")

    # Previous Calendar Month High / Low
    first_of_month = today_date.replace(day=1)
    prev_month_end = first_of_month - timedelta(days=1)
    prev_month = df[
        (df.index.year == prev_month_end.year)
        & (df.index.month == prev_month_end.month)
    ]
    if not prev_month.empty:
        maybe_add(prev_month["High"].max(), 3.3, f"{label}_PMH")
        maybe_add(prev_month["Low"].min(), 3.3, f"{label}_PML")

    return out


def extract_1h_swings(df_1h, mult, label, lookback=3):
    """Find notable 1-hour swing highs and lows across recent sessions."""
    out = []
    if df_1h.empty or len(df_1h) < (lookback * 2 + 1):
        return out

    highs = df_1h["High"].values
    lows = df_1h["Low"].values

    for i in range(lookback, len(df_1h) - lookback):
        h = highs[i]
        l = lows[i]
        if h == max(highs[i - lookback : i + lookback + 1]):
            out.append(
                {
                    "price": float(h) * mult,
                    "weight": 2.4,
                    "tag": f"{label}_1H_SH",
                    "is_extreme_floor": False,
                    "is_extreme_ceiling": False,
                }
            )
        if l == min(lows[i - lookback : i + lookback + 1]):
            out.append(
                {
                    "price": float(l) * mult,
                    "weight": 2.4,
                    "tag": f"{label}_1H_SL",
                    "is_extreme_floor": False,
                    "is_extreme_ceiling": False,
                }
            )
    return out


# ==========================================
# 3. GATHER MARKET DATA, HTF LEVELS & GEX
# ==========================================
def build_candidate_levels():
    # 1-minute NQ futures data (last 5 days to cover overnight + prior sessions)
    nq_1m = ensure_est_index(yf.Ticker("NQ=F").history(period="5d", interval="1m"))
    if nq_1m.empty:
        raise RuntimeError("Failed to fetch NQ=F 1-minute data from yfinance.")

    # Daily & 1-hour data for NQ, NDX, QQQ, SPX, VIX
    nq_d = yf.Ticker("NQ=F").history(period="90d", interval="1d")
    ndx_d = yf.Ticker("^NDX").history(period="90d", interval="1d")
    nq_1h = yf.Ticker("NQ=F").history(period="14d", interval="1h")
    ndx_1h = yf.Ticker("^NDX").history(period="14d", interval="1h")
    qqq_d = yf.Ticker("QQQ").history(period="10d", interval="1d")
    spx_d = yf.Ticker("^GSPC").history(period="10d", interval="1d")
    vix_d = yf.Ticker("^VIX").history(period="10d", interval="1d")

    if any(df.empty for df in (nq_d, ndx_d, qqq_d, spx_d, vix_d)):
        raise RuntimeError("One or more required daily tickers returned empty data.")

    # Target session window: today 00:00-09:15 EST, or most recent available session
    now_est = datetime.now(EST)
    session_date = now_est.date()
    start_dt = datetime(session_date.year, session_date.month, session_date.day, 0, 0, tzinfo=EST)
    cutoff_dt = datetime(session_date.year, session_date.month, session_date.day, 9, 15, tzinfo=EST)

    session_1m = nq_1m[(nq_1m.index >= start_dt) & (nq_1m.index <= cutoff_dt)].copy()
    if session_1m.empty:
        session_date = nq_1m.index[-1].date()
        start_dt = datetime(session_date.year, session_date.month, session_date.day, 0, 0, tzinfo=EST)
        cutoff_dt = datetime(session_date.year, session_date.month, session_date.day, 9, 15, tzinfo=EST)
        session_1m = nq_1m[(nq_1m.index >= start_dt) & (nq_1m.index <= cutoff_dt)].copy()

    if session_1m.empty:
        session_1m = nq_1m.tail(555).copy()

    current_price = float(session_1m["Close"].iloc[-1])
    qqq_spot = float(qqq_d["Close"].iloc[-1])
    spx_spot = float(spx_d["Close"].iloc[-1])
    ndx_spot = float(ndx_d["Close"].iloc[-1])
    vix_spot = float(vix_d["Close"].iloc[-1])

    # Dynamic ratios to project QQQ, SPX, and NDX levels accurately onto NQ1!
    nq_to_qqq = current_price / qqq_spot
    nq_to_spx = current_price / spx_spot
    nq_to_ndx = current_price / ndx_spot

    candidates = []

    # --- A. QQQ & SPX GEX Levels (CBOE primary, yfinance OI fallback) ---
    qqq_gex = fetch_cboe_gex("QQQ", qqq_spot)
    if qqq_gex.empty:
        qqq_gex = fetch_yf_oi_fallback("QQQ", qqq_spot)
    add_gex_candidates(candidates, qqq_gex, nq_to_qqq, current_price, 4.0, "QQQ_GEX")

    spx_gex = fetch_cboe_gex("_SPX", spx_spot)
    if spx_gex.empty:
        spx_gex = fetch_yf_oi_fallback("^SPX", spx_spot)
    add_gex_candidates(candidates, spx_gex, nq_to_spx, current_price, 3.5, "SPX_GEX")

    # --- B. Overnight / Current Day High & Low (00:00-09:15 EST) ---
    session_high = float(session_1m["High"].max())
    session_low = float(session_1m["Low"].min())
    candidates.append(
        {
            "price": session_high,
            "weight": 3.5,
            "tag": "ONH",
            "is_extreme_floor": False,
            "is_extreme_ceiling": False,
        }
    )
    candidates.append(
        {
            "price": session_low,
            "weight": 3.5,
            "tag": "ONL",
            "is_extreme_floor": False,
            "is_extreme_ceiling": False,
        }
    )

    # --- C. NDX & NQ HTF Levels (PDH/PDL/PDC, CWH/CWL, PWH/PWL, PMH/PML) ---
    candidates.extend(
        extract_htf_levels(ndx_d, nq_to_ndx, "NDX", session_date, session_high, session_low)
    )
    candidates.extend(
        extract_htf_levels(nq_d, 1.0, "NQ", session_date, session_high, session_low)
    )

    # --- D. Recent 1-Hour Swing Highs / Lows ---
    candidates.extend(extract_1h_swings(ndx_1h, nq_to_ndx, "NDX"))
    candidates.extend(extract_1h_swings(nq_1h, 1.0, "NQ"))

    # --- E. VIX Full-Point Magnet & Psychological NQ 50/100 Levels ---
    vix_dist_to_int = abs(vix_spot - round(vix_spot))
    vix_round_boost = 1.3 if vix_dist_to_int <= 0.25 else 1.0

    base_50 = round(current_price / 50.0) * 50.0
    for offset in range(-350, 400, 50):
        lvl = base_50 + offset
        w = (2.8 if lvl % 100 == 0 else 1.8) * vix_round_boost
        candidates.append(
            {
                "price": lvl,
                "weight": w,
                "tag": "PSYCH",
                "is_extreme_floor": False,
                "is_extreme_ceiling": False,
            }
        )

    return session_1m, session_date, current_price, vix_spot, candidates


# ==========================================
# 4. CLUSTER & LABEL PIVOTS (us, r2, r1, pv, s1, s2, ds)
# ==========================================
def select_final_pivots(current_price, candidates):
    # Focus on reasonable intraday NQ range (+/- 380 points from current price)
    valid = [c for c in candidates if abs(c["price"] - current_price) <= 380]
    valid.sort(key=lambda x: x["price"])

    # Merge levels within 18 NQ points into high-confluence clusters
    clusters = []
    for c in valid:
        if not clusters or (c["price"] - clusters[-1]["price"]) > 18.0:
            clusters.append(
                {
                    "price": c["price"],
                    "weight": c["weight"],
                    "count": 1,
                    "is_extreme_floor": c["is_extreme_floor"],
                    "is_extreme_ceiling": c["is_extreme_ceiling"],
                }
            )
        else:
            prev = clusters[-1]
            total_w = prev["weight"] + c["weight"]
            prev["price"] = (prev["price"] * prev["weight"] + c["price"] * c["weight"]) / total_w
            prev["weight"] = total_w + 1.5  # Confluence bonus
            prev["count"] += 1
            prev["is_extreme_floor"] = prev["is_extreme_floor"] or c["is_extreme_floor"]
            prev["is_extreme_ceiling"] = prev["is_extreme_ceiling"] or c["is_extreme_ceiling"]

    # Snap final cluster prices cleanly to nearest 0.25 NQ tick
    for cl in clusters:
        cl["price"] = round(cl["price"] * 4) / 4.0

    # 1. Pick Pivot(s) (pv) within +/- 32 pts of current price
    pv_zone = [cl for cl in clusters if abs(cl["price"] - current_price) <= 32]
    pv_zone.sort(key=lambda x: x["weight"], reverse=True)
    pvs = sorted(pv_zone[:2], key=lambda x: x["price"]) if pv_zone else []

    if not pvs and clusters:
        closest = min(clusters, key=lambda x: abs(x["price"] - current_price))
        pvs = [closest]

    pv_prices = {p["price"] for p in pvs}

    # 2. Pick Resistance levels above pv (min 35 pts above highest pv and 35 pts apart)
    top_pv = max(pv_prices) if pv_prices else current_price
    res_candidates = [
        cl for cl in clusters if cl["price"] >= top_pv + 35 and cl["price"] not in pv_prices
    ]
    res_candidates.sort(key=lambda x: x["weight"], reverse=True)
    selected_res = []
    for cand in res_candidates:
        if all(abs(cand["price"] - r["price"]) >= 35 for r in selected_res):
            selected_res.append(cand)
        if len(selected_res) == 2:
            break

    # 3. Pick Support levels below pv (min 35 pts below lowest pv and 35 pts apart)
    bot_pv = min(pv_prices) if pv_prices else current_price
    sup_candidates = [
        cl for cl in clusters if cl["price"] <= bot_pv - 35 and cl["price"] not in pv_prices
    ]
    sup_candidates.sort(key=lambda x: x["weight"], reverse=True)
    selected_sup = []
    for cand in sup_candidates:
        if all(abs(cand["price"] - s["price"]) >= 35 for s in selected_sup):
            selected_sup.append(cand)
        if len(selected_sup) == 2:
            break

    # Keep total pivots strictly between 3 and 5 (if 2 pvs exist, trim the weaker outer s/r)
    while len(pvs) + len(selected_res) + len(selected_sup) > 5:
        if len(selected_res) > 1 and len(selected_sup) > 1:
            if selected_res[-1]["weight"] < selected_sup[-1]["weight"]:
                selected_res.pop()
            else:
                selected_sup.pop()
        elif len(selected_res) > 1:
            selected_res.pop()
        elif len(selected_sup) > 1:
            selected_sup.pop()
        else:
            pvs.pop()

    # Order outward from pivot: r1 -> r2/us, s1 -> s2/ds
    selected_res.sort(key=lambda x: x["price"])
    selected_sup.sort(key=lambda x: x["price"], reverse=True)

    final_levels = []

    if len(pvs) == 1:
        final_levels.append({"label": "pv", "price": pvs[0]["price"]})
    elif len(pvs) == 2:
        final_levels.append({"label": "pv1", "price": pvs[0]["price"]})
        final_levels.append({"label": "pv2", "price": pvs[1]["price"]})

    for idx, r in enumerate(selected_res):
        if idx == len(selected_res) - 1 and (r["is_extreme_ceiling"] or r["weight"] >= 9.0):
            lbl = "us"
        else:
            lbl = f"r{idx + 1}"
        final_levels.append({"label": lbl, "price": r["price"]})

    for idx, s in enumerate(selected_sup):
        if idx == len(selected_sup) - 1 and (s["is_extreme_floor"] or s["weight"] >= 9.0):
            lbl = "ds"
        else:
            lbl = f"s{idx + 1}"
        final_levels.append({"label": lbl, "price": s["price"]})

    final_levels.sort(key=lambda x: x["price"], reverse=True)
    return final_levels


# ==========================================
# 5. RENDER EXACT DARK-MODE CHART IMAGE
# ==========================================
def render_chart(df, session_date, current_price, final_levels, output_path="nq_pivots.png"):
    # Window: 00:00 AM to 09:15 AM EST (555 mins) + 105 mins empty space to 11:00 AM EST
    start_dt = datetime(session_date.year, session_date.month, session_date.day, 0, 0, tzinfo=EST)
    end_dt = datetime(session_date.year, session_date.month, session_date.day, 11, 0, tzinfo=EST)

    # Exact color specification
    BG_COLOR = "#0F0F0F"
    BULL_COLOR = "#E0E0E0"
    BEAR_COLOR = "#404040"
    AXIS_TEXT_COLOR = "#B8B8B8"
    PIVOT_COLOR = "#FFFFFF"

    fig, ax = plt.subplots(figsize=(14, 8), dpi=200)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    times = mdates.date2num(df.index.to_pydatetime())
    candle_width = 0.00048  # Crisp 1-minute candle width

    # Plot Candlesticks
    for t, o, h, l, c in zip(times, df["Open"], df["High"], df["Low"], df["Close"]):
        is_bull = c >= o
        color = BULL_COLOR if is_bull else BEAR_COLOR
        ax.plot([t, t], [l, h], color=color, linewidth=0.75, zorder=3)
        lower = min(o, c)
        height = max(abs(c - o), 0.25)
        rect = Rectangle(
            (t - candle_width / 2, lower),
            candle_width,
            height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.5,
            zorder=4,
        )
        ax.add_patch(rect)

    # Y-axis bounds framing candles and all pivot levels cleanly
    all_prices = list(df["High"]) + list(df["Low"]) + [lvl["price"] for lvl in final_levels]
    y_min = min(all_prices) - 25
    y_max = max(all_prices) + 25
    y_span = y_max - y_min
    ax.set_ylim(y_min, y_max)

    # X-axis limits: 00:00 AM to 11:00 AM EST
    ax.set_xlim(mdates.date2num(start_dt), mdates.date2num(end_dt))

    # Plot Pivot Lines + Continuous Fading Reaction Zones + Bold/Italic Size 8 Labels
    halo_half_height = y_span * 0.044
    num_bands = 32
    label_x = mdates.date2num(end_dt - timedelta(minutes=8))

    for lvl in final_levels:
        p = lvl["price"]
        lbl = lvl["label"]

        for step in range(1, num_bands + 1):
            frac = step / num_bands
            band_h = halo_half_height * frac
            alpha = 0.032 * ((1.0 - frac) ** 0.7)
            ax.axhspan(p - band_h, p + band_h, color="#E0E0E0", alpha=alpha, lw=0, zorder=1)

        ax.axhline(p, color=PIVOT_COLOR, linewidth=2.0, zorder=5)

        ax.text(
            label_x,
            p + (y_span * 0.005),
            f"{lbl} {p:,.2f}",
            color=PIVOT_COLOR,
            fontsize=8,
            fontweight="bold",
            fontstyle="italic",
            ha="right",
            va="bottom",
            zorder=6,
        )

    # Current price marker matching the last candle's direction
    last_bull = df["Close"].iloc[-1] >= df["Open"].iloc[-1]
    curr_color = BULL_COLOR if last_bull else BEAR_COLOR
    curr_text_color = "#0F0F0F" if last_bull else "#FFFFFF"
    ax.axhline(current_price, color=curr_color, linestyle=":", linewidth=0.9, alpha=0.75, zorder=4)
    ax.text(
        1.003,
        current_price,
        f" {current_price:,.2f} ",
        transform=ax.get_yaxis_transform(),
        color=curr_text_color,
        backgroundcolor=curr_color,
        fontsize=8,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=7,
    )

    # Clean axes: no grids, no borders, #B8B8B8 right price & bottom time text
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.yaxis.tick_right()
    ax.tick_params(axis="x", colors=AXIS_TEXT_COLOR, labelsize=8, length=0, pad=6)
    ax.tick_params(axis="y", colors=AXIS_TEXT_COLOR, labelsize=8, length=0, pad=6)

    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1, tz=EST))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=EST))

    plt.subplots_adjust(left=0.01, right=0.92, top=0.98, bottom=0.05)
    plt.savefig(output_path, facecolor=BG_COLOR, dpi=200)
    plt.close(fig)


# ==========================================
# 6. MAIN EXECUTION & DISCORD POST
# ==========================================
def main():
    session_1m, session_date, current_price, vix_spot, candidates = build_candidate_levels()
    final_levels = select_final_pivots(current_price, candidates)
    output_path = "nq_pivots.png"
    render_chart(session_1m, session_date, current_price, final_levels, output_path)

    formatted_date = session_date.strftime("%a. %d/%m/%y")
    levels_summary = " | ".join(
        [f"vix-{vix_spot:.2f}"]
        + [f"{lvl['label']}-{lvl['price']:,.2f}" for lvl in final_levels]
    )

    payload = {
        "content": (
            f"**NQ Key Levels & Pivots**\n"
            f"*{formatted_date}* ||<@&1580684786706419762>||\n"
            f"{levels_summary}"
        )
    }

    with open(output_path, "rb") as f:
        res = requests.post(
            WEBHOOK_URL,
            data={"payload_json": json.dumps(payload)},
            files={"file": (output_path, f, "image/png")},
            timeout=30,
        )
    print("Discord status:", res.status_code, res.text)
    res.raise_for_status()


if __name__ == "__main__":
    main()
