import streamlit as st
import pandas as pd
import requests
import urllib3
from datetime import datetime, timedelta, timezone

# 關閉部分台灣官方憑證在 Linux 雲端主機的 SSL 警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

st.set_page_config(
    page_title="今日投信買超即時排行 | TWSE & TPEx",
    page_icon="🔥",
    layout="wide"
)

st.title("🔥 全台股上市櫃｜今日投信買超排行榜")
st.caption("資料來源：證交所 OpenAPI / 櫃買中心 OpenAPI / FinMind 雲端備援")


# --- 1. 雲端穩定抓取模組（OpenAPI 優先 + FinMind 備援） ---
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_twse_openapi() -> pd.DataFrame:
    """使用證交所 OpenAPI（雲端機房不擋 IP）取得最新上市三大法人買賣超"""
    url = "https://openapi.twse.com.tw/v1/fund/T86_ALL"
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15, verify=False)
        if res.status_code != 200:
            return pd.DataFrame()
        data = res.json()
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        df["代號"] = df["Code"].astype(str).str.strip()
        df["名稱"] = df["Name"].astype(str).str.strip()
        df = df[df["代號"].str.match(r"^[1-9]\d{3}$")].copy()

        for col in ["InvestmentTrustBuy", "InvestmentTrustSell", "InvestmentTrustDiff"]:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce").fillna(0)

        return pd.DataFrame({
            "市場": "上市",
            "代號": df["代號"],
            "名稱": df["名稱"],
            "投信買進(張)": (df["InvestmentTrustBuy"] / 1000).round(0).astype(int),
            "投信賣出(張)": (df["InvestmentTrustSell"] / 1000).round(0).astype(int),
            "投信買賣超(張)": (df["InvestmentTrustDiff"] / 1000).round(0).astype(int),
            "日期": df["Date"].iloc[0] if "Date" in df.columns else ""
        })
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_tpex_openapi() -> pd.DataFrame:
    """使用櫃買中心 OpenAPI 取得最新上櫃三大法人買賣超"""
    url = "https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading"
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15, verify=False)
        if res.status_code != 200:
            return pd.DataFrame()
        data = res.json()
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        df["代號"] = df["SecuritiesCompanyCode"].astype(str).str.strip()
        df["名稱"] = df["CompanyName"].astype(str).str.strip()
        df = df[df["代號"].str.match(r"^[1-9]\d{3}$")].copy()

        for col in ["InvestmentTrustBuy", "InvestmentTrustSell", "InvestmentTrustDiff"]:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce").fillna(0)

        return pd.DataFrame({
            "市場": "上櫃",
            "代號": df["代號"],
            "名稱": df["名稱"],
            "投信買進(張)": (df["InvestmentTrustBuy"] / 1000).round(0).astype(int),
            "投信賣出(張)": (df["InvestmentTrustSell"] / 1000).round(0).astype(int),
            "投信買賣超(張)": (df["InvestmentTrustDiff"] / 1000).round(0).astype(int),
            "日期": df["Date"].iloc[0] if "Date" in df.columns else ""
        })
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_prices_openapi() -> pd.DataFrame:
    """透過 OpenAPI 抓取全市場最新收盤價與成交量"""
    frames = []
    # 上市每日收盤行情
    try:
        r1 = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=15, verify=False).json()
        df1 = pd.DataFrame(r1)
        df1["代號"] = df1["Code"].astype(str).str.strip()
        df1["收盤價"] = pd.to_numeric(df1["ClosingPrice"].astype(str).str.replace(",", ""), errors="coerce")
        df1["成交張數"] = pd.to_numeric(df1["TradeVolume"].astype(str).str.replace(",", ""), errors="coerce") / 1000
        frames.append(df1[["代號", "收盤價", "成交張數"]])
    except Exception:
        pass

    # 上櫃每日收盤行情
    try:
        r2 = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", timeout=15, verify=False).json()
        df2 = pd.DataFrame(r2)
        df2["代號"] = df2["SecuritiesCompanyCode"].astype(str).str.strip()
        df2["收盤價"] = pd.to_numeric(df2["Close"].astype(str).str.replace(",", ""), errors="coerce")
        df2["成交張數"] = pd.to_numeric(df2["TradingShares"].astype(str).str.replace(",", ""), errors="coerce") / 1000
        frames.append(df2[["代號", "收盤價", "成交張數"]])
    except Exception:
        pass

    if not frames:
        return pd.DataFrame(columns=["代號", "收盤價", "成交張數"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("代號")


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_finmind_fallback() -> tuple[pd.DataFrame, str]:
    """備援方案：若官方 OpenAPI 維護中，自動改從 FinMind 抓取最近交易日"""
    tw_tz = timezone(timedelta(hours=8))
    now_tw = datetime.now(tw_tz)
    start_str = (now_tw - timedelta(days=5)).strftime("%Y-%m-%d")

    try:
        info = requests.get("https://api.finmindtrade.com/api/v4/data", params={"dataset": "TaiwanStockInfo"}, timeout=15).json()
        df_info = pd.DataFrame(info.get("data", []))
        df_info = df_info[df_info["type"].isin(["twse", "tpex"]) & df_info["stock_id"].str.match(r"^[1-9]\d{3}$")][
            ["stock_id", "stock_name", "type"]
        ].drop_duplicates("stock_id")

        inst = requests.get(
            "https://api.finmindtrade.com/api/v4/data",
            params={"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "start_date": start_str},
            timeout=20
        ).json()
        df_inst = pd.DataFrame(inst.get("data", []))
        if df_inst.empty:
            return pd.DataFrame(), ""

        latest_d = df_inst["date"].max()
        df_t = df_inst[(df_inst["date"] == latest_d) & (df_inst["name"] == "Investment_Trust")].copy()
        df_t["投信買進(張)"] = (df_t["buy"] / 1000).round(0).astype(int)
        df_t["投信賣出(張)"] = (df_t["sell"] / 1000).round(0).astype(int)
        df_t["投信買賣超(張)"] = df_t["投信買進(張)"] - df_t["投信賣出(張)"]

        price = requests.get(
            "https://api.finmindtrade.com/api/v4/data",
            params={"dataset": "TaiwanStockPrice", "start_date": latest_d},
            timeout=20
        ).json()
        df_p = pd.DataFrame(price.get("data", []))
        df_p["成交張數"] = df_p["Trading_Volume"] / 1000

        merged = df_t.merge(df_info, on="stock_id", how="inner").merge(
            df_p[["stock_id", "close", "成交張數"]], on="stock_id", how="left"
        )
        merged["市場"] = merged["type"].map({"twse": "上市", "tpex": "上櫃"})
        merged = merged.rename(columns={"stock_id": "代號", "stock_name": "名稱", "close": "收盤價"})
        return merged[["市場", "代號", "名稱", "收盤價", "成交張數", "投信買進(張)", "投信賣出(張)", "投信買賣超(張)"]], latest_d
    except Exception:
        return pd.DataFrame(), ""


# --- 2. 整合資料載入與手動重整按鈕 ---
with st.sidebar:
    if st.button("🔄 清除快取並重新抓取最新資料", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

with st.spinner("正在連線載入全台股最新投信籌碼..."):
    df_twse = fetch_twse_openapi()
    df_tpex = fetch_tpex_openapi()

    if not df_twse.empty or not df_tpex.empty:
        df_today = pd.concat([df_twse, df_tpex], ignore_index=True)
        raw_date = df_today["日期"].dropna().iloc[0] if "日期" in df_today.columns and not df_today["日期"].dropna().empty else "最新交易日"
        trade_date = str(raw_date)
        df_price = fetch_prices_openapi()
        df_today = df_today.merge(df_price, on="代號", how="left")
    else:
        # 啟動 FinMind 雲端備援
        df_today, trade_date = fetch_finmind_fallback()

if df_today.empty:
    st.error("⚠️ 暫時無法從證交所、櫃買中心或 FinMind 取得資料（可能正在例行系統維護）。請點擊左側「清除快取並重新抓取」。")
    st.stop()

df_today["買賣超金額(萬)"] = ((df_today["投信買賣超(張)"] * df_today["收盤價"] * 1000) / 10_000).round(0)
df_today["買超佔量比(%)"] = ((df_today["投信買賣超(張)"] / df_today["成交張數"].replace(0, pd.NA)) * 100).round(2)

# --- 3. 側邊欄篩選條件 ---
with st.sidebar:
    st.header("🔍 盤後篩選條件")
    market_filter = st.multiselect("市場別", ["上市", "上櫃"], default=["上市", "上櫃"])
    min_net_lots = st.number_input("最小買超張數 (張)", min_value=1, max_value=5000, value=50, step=50)
    min_amount_wan = st.number_input("最小買超金額 (萬元)", min_value=0, max_value=50000, value=1000, step=500)
    min_vol_ratio = st.slider("買超佔當日成交量比下限 (%)", 0.0, 30.0, 2.0, step=0.5)
    sort_by = st.selectbox("排序依據", ["買賣超金額(萬)", "投信買賣超(張)", "買超佔量比(%)"])

buy_df = df_today[
    (df_today["市場"].isin(market_filter)) &
    (df_today["投信買賣超(張)"] >= min_net_lots) &
    (df_today["買賣超金額(萬)"].fillna(0) >= min_amount_wan) &
    (df_today["買超佔量比(%)"].fillna(0) >= min_vol_ratio)
].sort_values(by=sort_by, ascending=False).reset_index(drop=True)

# --- 4. 頂部統計指標與排行表格 ---
total_buy_amt = df_today[df_today["投信買賣超(張)"] > 0]["買賣超金額(萬)"].sum() / 10_000
total_sell_amt = df_today[df_today["投信買賣超(張)"] < 0]["買賣超金額(萬)"].sum() / 10_000
net_amt = total_buy_amt + total_sell_amt

c1, c2, c3, c4 = st.columns(4)
c1.metric("資料交易日", trade_date)
c2.metric("投信全市場淨買賣", f"{net_amt:+.2f} 億", f"買 {total_buy_amt:.1f}億 / 賣 {abs(total_sell_amt):.1f}億")
c3.metric("符合篩選買超檔數", f"{len(buy_df)} 檔")
c4.metric(
    "今日買超金額冠軍",
    f"{buy_df.iloc[0]['代號']} {buy_df.iloc[0]['名稱']}" if not buy_df.empty else "無",
    f"{int(buy_df.iloc[0]['買賣超金額(萬)']):,} 萬" if not buy_df.empty else ""
)

st.divider()

tab1, tab2 = st.tabs(["📈 今日投信買超排行", "📉 今日投信賣超排行 (避開結帳股)"])

with tab1:
    if buy_df.empty:
        st.info("目前條件下無符合個股，可調低左側欄的買超金額或佔量比門檻。")
    else:
        st.dataframe(
            buy_df[["市場", "代號", "名稱", "收盤價", "投信買賣超(張)", "買賣超金額(萬)", "買超佔量比(%)", "投信買進(張)", "投信賣出(張)"]],
            use_container_width=True,
            hide_index=True
        )
        csv_buy = buy_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ 下載今日投信買超名單 (CSV)", data=csv_buy, file_name=f"trust_buy_{trade_date}.csv", mime="text/csv")

with tab2:
    sell_df = df_today[
        (df_today["市場"].isin(market_filter)) &
        (df_today["投信買賣超(張)"] <= -min_net_lots)
    ].sort_values(by="買賣超金額(萬)", ascending=True).reset_index(drop=True)

    st.dataframe(
        sell_df[["市場", "代號", "名稱", "收盤價", "投信買賣超(張)", "買賣超金額(萬)", "買超佔量比(%)", "投信買進(張)", "投信賣出(張)"]],
        use_container_width=True,
        hide_index=True
    )
