import io, contextlib, datetime as dt
from zoneinfo import ZoneInfo
import pandas as pd
import streamlit as st
import scanner as sc

st.set_page_config(page_title="F&O Scanner", page_icon="📈", layout="wide")
st.title("📈 F&O Stock Scanner")
st.caption("GFS · Advance GFS · Cup Pattern · Value Buy · Expiry 1-4 · System 1/2")

# ------------------------- Sidebar: settings -------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    run_intraday = st.checkbox("Expiry 1-4 bhi scan karo (intraday, slow)", value=True)
    test_mode = st.checkbox("Quick test (sirf 30 stocks)", value=False)
    st.subheader("RSI")
    tol = st.slider("RSI 'nazdeek' range (±)", 1, 5, 2)
    lookback = st.slider("Daily RSI: pichle kitne candles", 1, 5, 2)
    st.subheader("Cup Pattern")
    cup_min = st.slider("Kam se kam kitne saal ka high", 3, 10, 5)
    cup_near = st.slider("High se kitna % neeche tak 'nazdeek'", 1.0, 10.0, 3.0, 0.5)
    st.subheader("Bollinger squeeze")
    sq_pct = st.slider("Squeeze: width sabse tang kitne % mein", 5, 30, 15)
    sq_recent = st.slider("Breakout se pehle kitne candles mein squeeze", 1, 10, 5)
    st.subheader("System 1/2")
    sys_dist = st.slider("Middle band se max door (%)", 1, 15, 5)

def apply_settings():
    sc.TOL, sc.LOOKBACK_DAYS = tol, lookback
    sc.RUN_INTRADAY, sc.TEST_MODE = run_intraday, test_mode
    sc.CUP_MIN_YEARS, sc.CUP_NEAR_PCT = cup_min, cup_near
    sc.SQ_PCT, sc.SQ_RECENT = sq_pct, sq_recent
    sc.SYSTEM_MAX_DIST_PCT = sys_dist

class LiveLog(io.StringIO):
    """Scanner ke print() ko screen pe live dikhata hai."""
    def __init__(self, box):
        super().__init__()
        self.box = box
    def write(self, s):
        super().write(s)
        lines = [l for l in self.getvalue().splitlines() if l.strip()]
        self.box.code("\n".join(lines[-6:]))
        return len(s)

# ------------------------- Scan button -------------------------
if st.button("🔍 Scan karo", type="primary", use_container_width=True):
    apply_settings()
    box = st.empty()
    log = LiveLog(box)
    with st.spinner("Scan chal raha hai... (intraday ke saath 8-12 minute lag sakte hain)"):
        with contextlib.redirect_stdout(log):
            results = sc.run_scan()
    box.empty()
    st.session_state["results"] = results
    st.session_state["report"] = log.getvalue().split("REPORT ================")[-1]
    st.session_state["time"] = dt.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %I:%M %p")

# ------------------------- Results -------------------------
results = st.session_state.get("results")
if not results:
    st.info("Upar **Scan karo** dabao. Har baar latest data se fresh scan hota hai.")
    st.stop()

st.success(f"Last scan: {st.session_state['time']} (IST)")

# ---- Board: har strategy ka alag column, usme sirf wahi stock jo rule pe fit hain ----
def names(k):
    df = results[k]
    if df.empty:
        return []
    if k == "Cup Pattern":
        df = df.sort_values("Saal ka high", ascending=False)
    return df["Stock"].tolist()

lists = {k: names(k) for k in sc.STRATS}
rows = max([len(v) for v in lists.values()] + [1])
board = pd.DataFrame({f"{k} ({len(v)})": v + [""] * (rows - len(v)) for k, v in lists.items()})
st.subheader("✅ Strategy ke hisaab se fit stocks")
st.dataframe(board, use_container_width=True, hide_index=True, height=min(60 + rows * 35, 600))

st.subheader("🔎 Detail (RSI, price, setup)")
tabs = st.tabs(sc.STRATS)
frames = []
for tab, name in zip(tabs, sc.STRATS):
    with tab:
        df = results[name]
        if df.empty:
            st.write("Abhi koi stock fit nahi hua.")
            continue
        if name == "Cup Pattern":
            df = df.sort_values("Saal ka high", ascending=False)
        st.dataframe(df.reset_index(drop=True), use_container_width=True, hide_index=True)
        frames.append(df.assign(Strategy=name))

if frames:
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False).encode()
    st.download_button("⬇️ Sab results CSV mein download karo", csv, "scan_results.csv", "text/csv")

with st.expander("📋 Scan report"):
    st.code(st.session_state.get("report", ""))
