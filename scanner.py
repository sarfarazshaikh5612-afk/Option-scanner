import pandas as pd, numpy as np, yfinance as yf, requests, io, time, warnings
warnings.filterwarnings("ignore")

# ===================== SETTINGS (yahan badal sakte ho) =====================
TOL = 2                  # RSI "nazdeek" range: level +/- TOL  (40 -> 38-42, 60 -> 58-62)
RSI_LEN = 14             # RSI period
LOOKBACK_DAYS = 2        # RSI zone check: pichle kitne candles (aaj + kal) dekhne hain
RUN_INTRADAY = True      # False karo to Expiry 1-4 skip (scan tez ho jata hai)
TEST_MODE = False        # True = sirf 30 stocks pe quick test

# Cup Pattern
CUP_MIN_YEARS = 5        # kam se kam itne saal ke high ke paas ya upar
CUP_MAX_YEARS = 10       # zyada se zyada kitne saal tak dekhna hai
CUP_NEAR_PCT = 3.0       # high se kitne % neeche tak "nazdeek" maanna hai

# Bollinger Band squeeze (Expiry 1, 3)
BB_LEN, BB_K = 20, 2
SQ_WINDOW = 100          # band-width ko pichle itne candles se compare karna hai
SQ_PCT = 15              # width in 15% mein sabse kam ho to "squeeze"
SQ_RECENT = 5            # breakout se pehle ke itne candles mein squeeze tha

# System 1 / 2 (daily middle band)
SYSTEM_MAX_DIST_PCT = 5  # price middle band se itne % se zyada door ho to list mein nahi
# ===========================================================================

STRATS = ["GFS", "Advance GFS", "Cup Pattern", "Value Buy",
          "Expiry 1", "Expiry 2", "Expiry 3", "Expiry 4", "System 1", "System 2"]

def rsi(close, n=RSI_LEN):
    d = close.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    au = up.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    ad = dn.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + au / ad)

def zone_status(rsi_s, level, lookback=None):
    """Pichle `lookback` candles mein RSI level +/- TOL ke zone mein aaya ho ya wahan se support liya ho."""
    lookback = lookback or LOOKBACK_DAYS
    r = rsi_s.dropna()
    if len(r) < lookback + 1:
        return None
    lo, hi = level - TOL, level + TOL
    if not r.iloc[-lookback:].between(lo, hi).any():
        return None
    now, prev = r.iloc[-1], r.iloc[-2]
    if lo <= now <= hi:
        return "Abhi zone mein"
    if now > hi and now > prev:
        return "Zone se support leke upar"
    return None   # zone mein tha par neeche nikal gaya = rule fit nahi

def bb(close, n=BB_LEN, k=BB_K):
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    up, lo = mid + k * sd, mid - k * sd
    return mid, up, lo, (up - lo) / mid

def squeeze_break(close):
    """Squeeze ke baad breakout: 'Up' / 'Down' / None."""
    c = close.dropna()
    if len(c) < SQ_WINDOW + 25:
        return None
    mid, up, lo, w = bb(c)
    thr = w.iloc[-SQ_WINDOW:].quantile(SQ_PCT / 100)
    if not (w.iloc[-1 - SQ_RECENT:-1] <= thr).any():
        return None
    if c.iloc[-1] > up.iloc[-1]:
        return "Up"
    if c.iloc[-1] < lo.iloc[-1]:
        return "Down"
    return None

def rsi_cross_up(rsi_s, level=60, lookback=2):
    r = rsi_s.dropna()
    if len(r) < lookback + 2:
        return False
    cross = ((r.shift(1) < level) & (r >= level)).iloc[-lookback:].any()
    return bool(cross and r.iloc[-1] >= level)

def cup_pattern(c):
    """Sabse zyada kitne saal ke high ke nazdeek / upar hai. (saal, status, % door) ya None."""
    px = c.iloc[-1]
    for yrs in range(CUP_MAX_YEARS, CUP_MIN_YEARS - 1, -1):
        n = yrs * 245
        if len(c) < n + 5:
            continue
        hi = c.iloc[-n:-3].max()
        if px >= hi * (1 - CUP_NEAR_PCT / 100):
            pct = (px / hi - 1) * 100
            return yrs, ("High break kiya" if px > hi else "High ke nazdeek"), round(pct, 1)
    return None

def system_status(c):
    mid, up, lo, w = bb(c)
    if mid.dropna().shape[0] < 10:
        return []
    px, m0, m5 = c.iloc[-1], mid.iloc[-1], mid.iloc[-6]
    dist = (px / m0 - 1) * 100
    out = []
    if px > m0 and m0 > m5 and dist <= SYSTEM_MAX_DIST_PCT:
        touched = (c.iloc[-4:-1] <= mid.iloc[-4:-1] * 1.01).any()
        out.append(("System 1", "Middle band se support leke upar" if touched else "Middle band ke upar (band upar ja raha)", round(dist, 1)))
    if px < m0 and m0 < m5 and -dist <= SYSTEM_MAX_DIST_PCT:
        touched = (c.iloc[-4:-1] >= mid.iloc[-4:-1] * 0.99).any()
        out.append(("System 2", "Middle band se rejection (resistance)" if touched else "Middle band ke neeche (band neeche ja raha)", round(dist, 1)))
    return out

def daily_rsis(c):
    rd = rsi(c)
    rw = rsi(c.resample("W-FRI").last().dropna())
    try:
        rm = rsi(c.resample("ME").last().dropna())
    except Exception:
        rm = rsi(c.resample("M").last().dropna())
    return rd, rw, rm

INDEX_MAP = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}
SKIP = {"FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}
FALLBACK = """ABB ABCAPITAL ABFRL ACC ADANIENSOL ADANIENT ADANIGREEN ADANIPORTS ALKEM AMBUJACEM ANGELONE APLAPOLLO APOLLOHOSP ASHOKLEY ASIANPAINT ASTRAL ATGL AUBANK AUROPHARMA AXISBANK BAJAJ-AUTO BAJAJFINSV BAJFINANCE BANDHANBNK BANKBARODA BANKINDIA BDL BEL BHARATFORG BHARTIARTL BHEL BIOCON BLUESTARCO BOSCHLTD BPCL BRITANNIA BSE CAMS CANBK CDSL CGPOWER CHOLAFIN CIPLA COALINDIA COFORGE COLPAL CONCOR CROMPTON CUMMINSIND DABUR DALBHARAT DELHIVERY DIVISLAB DIXON DLF DMART DRREDDY EICHERMOT ETERNAL EXIDEIND FEDERALBNK FORTIS GAIL GLENMARK GMRAIRPORT GODREJCP GODREJPROP GRASIM HAL HAVELLS HCLTECH HDFCAMC HDFCBANK HDFCLIFE HEROMOTOCO HFCL HINDALCO HINDPETRO HINDUNILVR HINDZINC HUDCO ICICIBANK ICICIGI ICICIPRULI IDEA IDFCFIRSTB IEX IGL IIFL INDHOTEL INDIANB INDIGO INDUSINDBK INDUSTOWER INFY INOXWIND IOC IRB IRCTC IREDA IRFC ITC JINDALSTEL JIOFIN JSWENERGY JSWSTEEL JUBLFOOD KALYANKJIL KAYNES KEI KFINTECH KOTAKBANK KPITTECH LAURUSLABS LICHSGFIN LICI LODHA LT LTF LTIM LUPIN M&M M&MFIN MANAPPURAM MANKIND MARICO MARUTI MAXHEALTH MAZDOCK MCX MFSL MOTHERSON MPHASIS MUTHOOTFIN NATIONALUM NAUKRI NBCC NCC NESTLEIND NHPC NMDC NTPC NYKAA OBEROIRLTY OFSS OIL ONGC PAGEIND PATANJALI PAYTM PERSISTENT PETRONET PFC PGEL PIDILITIND PIIND PNB PNBHOUSING POLICYBZR POLYCAB POONAWALLA POWERGRID PPLPHARMA PRESTIGE RBLBANK RECLTD RELIANCE RVNL SAIL SAMMAANCAP SBICARD SBILIFE SBIN SHREECEM SHRIRAMFIN SIEMENS SOLARINDS SONACOMS SRF SUNPHARMA SUPREMEIND SUZLON SYNGENE TATACONSUM TATAELXSI TATAMOTORS TATAPOWER TATASTEEL TATATECH TCS TECHM TIINDIA TITAGARH TITAN TORNTPHARM TORNTPOWER TRENT TVSMOTOR UNIONBANK UNITDSPR ULTRACEMCO UNOMINDA UPL VBL VEDL VOLTAS WIPRO YESBANK ZYDUSLIFE""".split()

def fno_tickers():
    url = "https://archives.nseindia.com/content/fo/fo_mktlots.csv"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = [c.strip() for c in df.columns]
        syms = [str(s).strip() for s in df["SYMBOL"].dropna()]
        syms = [s for s in syms if s and s.upper() != "SYMBOL"]
        if len(syms) < 50:
            raise ValueError("list bahut chhoti mili")
        print(f"NSE se F&O list mili: {len(syms)} symbols")
    except Exception as e:
        print(f"NSE se list nahi mili ({type(e).__name__}), built-in F&O list use ho rahi hai ({len(FALLBACK)} stocks)")
        syms = FALLBACK + list(INDEX_MAP)
    out = {}
    for s in syms:
        if s in SKIP:
            continue
        out[s] = INDEX_MAP.get(s, s + ".NS")
    return out


def _extract_close(data, t, single):
    """yfinance ke alag-alag versions ke columns handle karta hai."""
    if isinstance(data.columns, pd.MultiIndex):
        lv0 = data.columns.get_level_values(0)
        lv1 = data.columns.get_level_values(1)
        if t in lv0:
            return data[t]["Close"]
        if t in lv1:
            return data["Close"][t]
        if single and "Close" in lv0:
            return data["Close"].iloc[:, 0]
        raise KeyError(t)
    return data["Close"]

def _download(batch, period, interval):
    for attempt in range(3):
        try:
            data = yf.download(batch, period=period, interval=interval, group_by="ticker",
                               auto_adjust=False, threads=False, progress=False)
            if data is not None and len(data):
                return data
        except Exception as e:
            print(f"   (dobara try, {type(e).__name__})")
        time.sleep(3 * (attempt + 1))
    return None

def load_all(tickers, period, interval, label="", batch=20):
    out, failed = {}, []
    tl = list(tickers)
    for i in range(0, len(tl), batch):
        b = tl[i:i + batch]
        data = _download(b, period, interval)
        for t in b:
            try:
                s = _extract_close(data, t, len(b) == 1).dropna()
                if len(s):
                    out[t] = s
                else:
                    failed.append(t)
            except Exception:
                failed.append(t)
        print(f"[{label}] Data download: {min(i + batch, len(tl))}/{len(tl)}  (mila: {len(out)})")
        time.sleep(1)
    if failed:
        print(f"[{label}] {len(failed)} stocks dobara ek-ek karke try ho rahe hain...")
        still = []
        for t in failed:
            try:
                s = yf.Ticker(t).history(period=period, interval=interval, auto_adjust=False)["Close"].dropna()
                if len(s):
                    if getattr(s.index, "tz", None) is not None and interval == "1d":
                        s.index = s.index.tz_localize(None)
                    out[t] = s
                else:
                    still.append(t)
            except Exception:
                still.append(t)
            time.sleep(0.3)
        failed = still
    return out, failed

def run_scan():
    mp = fno_tickers()
    if TEST_MODE:
        mp = dict(list(mp.items())[:30])
    inv = {v: k for k, v in mp.items()}
    tick = list(mp.values())
    res = {k: [] for k in STRATS}
    info = {}      # stock -> (price, daily RSI, weekly RSI)
    exp3 = {}      # stock -> ["30m Up", ...]
    cnt = {}

    # ---------- DAILY ----------
    daily, f_d = load_all(tick, "10y", "1d", "Daily")
    cnt["Daily data mila"] = len(daily)
    for t, s in daily.items():
        c = s.dropna()
        if len(c) < 300:
            continue
        name = inv[t]
        try:
            rd, rw, rm = daily_rsis(c)
            if rd.dropna().empty or rw.dropna().empty or rm.dropna().empty:
                continue
            px = round(float(c.iloc[-1]), 2)
            d, w, m = float(rd.iloc[-1]), float(rw.iloc[-1]), float(rm.iloc[-1])
            info[name] = (px, d, w)
            base = {"Stock": name, "Price": px}
            if m > 60 and w > 60:
                cnt["Monthly+Weekly RSI > 60"] = cnt.get("Monthly+Weekly RSI > 60", 0) + 1
                r = {**base, "Monthly RSI": round(m, 1), "Weekly RSI": round(w, 1), "Daily RSI": round(d, 1)}
                s40 = zone_status(rd, 40)
                if s40: res["GFS"].append({**r, "Daily setup": s40})
                s60 = zone_status(rd, 60)
                if s60: res["Advance GFS"].append({**r, "Daily setup": s60})
            cp = cup_pattern(c)
            if cp:
                res["Cup Pattern"].append({**base, "Saal ka high": cp[0], "Status": cp[1], "High se %": cp[2]})
            sv = zone_status(rm, 40, lookback=2)
            if sv:
                res["Value Buy"].append({**base, "Monthly RSI": round(m, 1), "Monthly setup": sv})
            sb = squeeze_break(c)
            if sb: exp3.setdefault(name, []).append(f"Daily {sb}")
            for strat, label, dist in system_status(c):
                res[strat].append({**base, "Setup": label, "Middle band se %": dist})
        except Exception:
            continue

    # ---------- INTRADAY ----------
    if RUN_INTRADAY:
        m15, _ = load_all(tick, "60d", "15m", "15m")
        cnt["15m data mila"] = len(m15)
        for t, s in m15.items():
            name = inv[t]
            try:
                sb = squeeze_break(s)
                if sb:
                    res["Expiry 1"].append({"Stock": name, "Price": round(float(s.iloc[-1]), 2), "15m squeeze break": sb})
                r15 = rsi(s)
                if rsi_cross_up(r15, 60):
                    res["Expiry 2"].append({"Stock": name, "Price": round(float(s.iloc[-1]), 2), "15m RSI": round(float(r15.iloc[-1]), 1)})
            except Exception:
                pass
        m30, _ = load_all(tick, "60d", "30m", "30m")
        cnt["30m data mila"] = len(m30)
        for t, s in m30.items():
            try:
                sb = squeeze_break(s)
                if sb: exp3.setdefault(inv[t], []).append(f"30m {sb}")
            except Exception:
                pass
        h1, _ = load_all(tick, "6mo", "60m", "60m")
        cnt["60m data mila"] = len(h1)
        for t, s in h1.items():
            name = inv[t]
            try:
                sb = squeeze_break(s)
                if sb: exp3.setdefault(name, []).append(f"60m {sb}")
                if name in info and info[name][1] > 60 and info[name][2] > 60:
                    r1 = rsi(s)
                    st = zone_status(r1, 40) or zone_status(r1, 60)
                    if st:
                        res["Expiry 4"].append({"Stock": name, "Price": info[name][0], "Weekly RSI": round(info[name][2], 1),
                                                "Daily RSI": round(info[name][1], 1), "1h RSI": round(float(r1.iloc[-1]), 1), "1h setup": st})
            except Exception:
                pass

    for name, lst in exp3.items():
        res["Expiry 3"].append({"Stock": name, "Price": info.get(name, ("",))[0], "Squeeze breakout": ", ".join(lst)})

    print("\n================ REPORT ================")
    print(f"F&O list mein stocks        : {len(mp)}")
    for k, v in cnt.items():
        print(f"{k:28s}: {v}")
    print("--- Kitne stocks mile ---")
    for k in STRATS:
        print(f"{k:12s}: {len(res[k])}")
    if f_d:
        print("Daily data na milne wale (pehle 15):", ", ".join(f_d[:15]))
    print("========================================")
    return {k: pd.DataFrame(v) for k, v in res.items()}

def check(symbol):
    """Ek stock ka RSI dekho, TradingView se match karne ke liye. Example: check('RELIANCE')"""
    t = INDEX_MAP.get(symbol, symbol + ".NS")
    s = yf.Ticker(t).history(period="10y", interval="1d", auto_adjust=False)["Close"].dropna()
    s.index = s.index.tz_localize(None)
    if len(s) < 300:
        print("Data kam hai ya nahi mila"); return
    rd, rw, rm = daily_rsis(s)
    print(f"{symbol}: last candle {s.index[-1].date()}  close {s.iloc[-1]:.2f}")
    print("Daily RSI (last 4):", [round(v, 1) for v in rd.iloc[-4:]])
    print("Weekly RSI (abhi) :", round(rw.iloc[-1], 1))
    print("Monthly RSI (abhi):", round(rm.iloc[-1], 1))
