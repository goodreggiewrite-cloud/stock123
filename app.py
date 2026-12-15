import streamlit as st
import pandas as pd
import requests
from datetime import datetime, timedelta, timezone

st.set_page_config(
    page_title="今日投信買超即時排行 | TWSE & TPEx",
    page_icon="🔥",
    layout="wide"
)

st.title("🔥 全台股上市櫃｜今日投信買超排行榜")
st.caption("資料來源：臺灣證券交易所 (TWSE) & 證券櫃買中心 (TPEx) 官方盤後三大法人買賣超日報")


# --- 1. 抓取上市 (TWSE) 與上櫃 (TPEx) 官方投信買賣超 ---
@st.cache_data(ttl=1800)
def fetch_twse_trust(date_str_yyyymmdd: str) -> pd.DataFrame:
    """抓取證交所(上市)三大法人買賣超日報"""
    url = f"https://www.twse.com.tw/rwd/zh/fund/T86?date={date_str_yyyymmdd}&selectType=ALLBUT0999&response=json"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(url, headers=headers, timeout=15).json()
        if res.get("stat") != "OK" or "data" not in res:
            return pd.DataFrame()

        fields = res["fields"]
        df = pd.DataFrame(res["data"], columns=fields)

        # 篩選 4 碼普通股（排除 ETF 00開頭與權證）
        df["證券代號"] = df["證券代號"].str.strip()
        df["證券名稱"] = df["證券名稱"].str.strip()
        df = df[df["證券代號"].str.match(r"^[1-9]\d{3}$")].copy()

        # 尋找投信買進、賣出、買賣超欄位
        buy_col = [c for c in fields if "投信買進" in c][0]
        sell_col = [c for c in fields if "投信賣出" in c][0]
        net_col = [c for c in fields if "投信買賣超" in c][0]

        for col in [buy_col, sell_col, net_col]:
            df[col] = df[col].astype(str).str.replace(",", "").astype(float)

        out = pd.DataFrame({
            "市場": "上市",
            "代號": df["證券代號"],
            "名稱": df["證券名稱"],
            "投信買進(張)": (df[buy_col] / 1000).round(0).astype(int),
            "投信賣出(張)": (df[sell_col] / 1000).round(0).astype(int),
            "投信買賣超(張)": (df[net_col] / 1000).round(0).astype(int),
        })
        return out
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800)
def fetch_tpex_trust(roc_date_str: str) -> pd.DataFrame:
    """抓取櫃買中心(上櫃)三大法人買賣超日報 (民國年格式: 115/12/15)"""
    url = f"https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php?l=zh-tw&o=json&se=EW&t=D&d={roc_date_str}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(url, headers=headers, timeout=15).json()
        tables = res.get("tables", [])
        if not tables or not tables[0].get("data"):
            return pd.DataFrame()

        data = tables[0]["data"]
        # 櫃買中心欄位索引: 0=代號, 1=名稱, 11=投信買進股數, 12=投信賣出股數, 13=投信買賣超股數
        records = []
        for row in data:
            sid = str(row[0]).strip()
            if not pd.Series([sid]).str.match(r"^[1-9]\d{3}$").iloc[0]:
                continue
            sname = str(row[1]).strip()
            t_buy = int(round(float(str(row[11]).replace(",", "")) / 1000))
            t_sell = int(round(float(str(row[12]).replace(",", "")) / 1000))
            t_net = int(round(float(str(row[13]).replace(",", "")) / 1000))
            records.append({
                "市場": "上櫃",
                "代號": sid,
                "名稱": sname,
                "投信買進(張)": t_buy,
                "投信賣出(張)": t_sell,
                "投信買賣超(張)": t_net,
            })
        return pd.DataFrame(records)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800)
def fetch_daily_prices(date_str_yyyymmdd: str, roc_date_str: str) -> pd.DataFrame:
    """抓取當日全市場收盤價與成交量，用來計算買超金額與佔成交量比重"""
    price_list = []

    # 1. 上市收盤價 (MI_INDEX)
    try:
        twse_url = f"https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={date_str_yyyymmdd}&type=ALLBUT0999&response=json"
        res = requests.get(twse_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).json()
        for tbl in res.get("tables", []):
            if "證券代號" in tbl.get("fields", []) and "收盤價" in tbl.get("fields", []):
                df_p = pd.DataFrame(tbl["data"], columns=tbl["fields"])
                df_p["代號"] = df_p["證券代號"].str.strip()
                df_p["收盤價"] = pd.to_numeric(df_p["收盤價"].astype(str).str.replace(",", ""), errors="coerce")
                df_p["成交張數"] = pd.to_numeric(df_p["成交股數"].astype(str).str.replace(",", ""), errors="coerce") / 1000
                price_list.append(df_p[["代號", "收盤價", "成交張數"]])
                break
    except Exception:
        pass

    # 2. 上櫃收盤價
    try:
        tpex_url = f"https://www.tpex.org.tw/web/stock/aftertrading/daily_close_quotes/stk_quote_result.php?l=zh-tw&o=json&d={roc_date_str}"
        res = requests.get(tpex_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).json()
        tables = res.get("tables", [])
        if tables and tables[0].get("data"):
            rows = []
            for r in tables[0]["data"]:
                sid = str(r[0]).strip()
                close_v = pd.to_numeric(str(r[2]).replace(",", ""), errors="coerce")
                vol_v = pd.to_numeric(str(r[8]).replace(",", ""), errors="coerce") / 1000
                rows.append({"代號": sid, "收盤價": close_v, "成交張數": vol_v})
            price_list.append(pd.DataFrame(rows))
    except Exception:
        pass

    if not price_list:
        return pd.DataFrame(columns=["代號", "收盤價", "成交張數"])
    return pd.concat(price_list, ignore_index=True).drop_duplicates("代號")


# --- 2. 自動尋找最近一個有資料的交易日（解決週末、假日或盤中尚未公布問題） ---
def get_latest_available_data():
    tw_tz = timezone(timedelta(hours=8))
    now_tw = datetime.now(tw_tz)

    # 往前最多回溯 7 天尋找最近有盤後籌碼的交易日
    for offset in range(7):
        target_dt = now_tw - timedelta(days=offset)
        if target_dt.weekday() >= 5:  # 跳過週六、週日
            continue

        ymd = target_dt.strftime("%Y%m%d")
        roc_y = target_dt.year - 1911
        roc_ymd = f"{roc_y}/{target_dt.strftime('%m/%d')}"

        df_twse = fetch_twse_trust(ymd)
        df_tpex = fetch_tpex_trust(roc_ymd)

        if not df_twse.empty or not df_tpex.empty:
            df_all = pd.concat([df_twse, df_tpex], ignore_index=True)
            df_price = fetch_daily_prices(ymd, roc_ymd)
            df_all = df_all.merge(df_price, on="代號", how="left")

            df_all["買賣超金額(萬)"] = ((df_all["投信買賣超(張)"] * df_all["收盤價"] * 1000) / 10_000).round(0)
            df_all["買超佔量比(%)"] = ((df_all["投信買賣超(張)"] / df_all["成交張數"]) * 100).round(2)
            return df_all, target_dt.strftime("%Y-%m-%d")

    return pd.DataFrame(), ""


# --- 3. 畫面控制與渲染 ---
with st.spinner("正在連線證交所與櫃買中心抓取最新投信籌碼..."):
    df_today, trade_date = get_latest_available_data()

if df_today.empty:
    st.error("目前無法取得近期交易日資料（可能為連續假期或官方伺服器維護中），請稍後再試。")
    st.stop()

# 側邊欄篩選條件
with st.sidebar:
    st.header("🔍 盤後篩選條件")
    market_filter = st.multiselect("市場別", ["上市", "上櫃"], default=["上市", "上櫃"])
    min_net_lots = st.number_input("最小買超張數 (張)", min_value=1, max_value=5000, value=50, step=50)
    min_amount_wan = st.number_input("最小買超金額 (萬元)", min_value=0, max_value=50000, value=1000, step=500)
    min_vol_ratio = st.slider("買超佔當日成交量比下限 (%)", 0.0, 30.0, 2.0, step=0.5)
    sort_by = st.selectbox("排序依據", ["買賣超金額(萬)", "投信買賣超(張)", "買超佔量比(%)"])

# 篩選今日買超名單
buy_df = df_today[
    (df_today["市場"].isin(market_filter)) &
    (df_today["投信買賣超(張)"] >= min_net_lots) &
    (df_today["買賣超金額(萬)"].fillna(0) >= min_amount_wan) &
    (df_today["買超佔量比(%)"].fillna(0) >= min_vol_ratio)
].sort_values(by=sort_by, ascending=False).reset_index(drop=True)

# 頂部統計指標
total_buy_amt = df_today[df_today["投信買賣超(張)"] > 0]["買賣超金額(萬)"].sum() / 10_000
total_sell_amt = df_today[df_today["投信買賣超(張)"] < 0]["買賣超金額(萬)"].sum() / 10_000
net_amt = total_buy_amt + total_sell_amt

c1, c2, c3, c4 = st.columns(4)
c1.metric("資料交易日", trade_date)
c2.metric("投信全市場淨買賣", f"{net_amt:+.2f} 億", f"買 {total_buy_amt:.1f}億 / 賣 {abs(total_sell_amt):.1f}億")
c3.metric("符合篩選買超檔數", f"{len(buy_df)} 檔")
c4.metric("今日買超金額冠軍", f"{buy_df.iloc[0]['代號']} {buy_df.iloc[0]['名稱']}" if not buy_df.empty else "無",
          f"{int(buy_df.iloc[0]['買賣超金額(萬)']):,} 萬" if not buy_df.empty else "")

st.divider()

# 雙分頁檢視：今日買超榜 vs 今日賣超榜
tab1, tab2 = st.tabs(["📈 今日投信買超排行", "📉 今日投信賣超排行 (避開結帳股)"])

with tab1:
    if buy_df.empty:
        st.info("目前條件下無符合個股，可嘗試調低左側欄的買超金額或佔量比門檻。")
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
