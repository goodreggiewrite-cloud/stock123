# --- 2. 資料讀取與模擬機制 (防止無資料檔時畫面報錯) ---
@st.cache_data(ttl=3600)
def load_or_simulate_data(parquet_path: str = "./tw_stock_data/tw_stocks_3y.parquet") -> tuple[pd.DataFrame, bool]:
    """
    優先讀取本機 tw_stocks_3y.parquet；
    若部署在 Streamlit Cloud 且尚未上傳資料檔，自動產生模擬示範資料確保介面可正常運作。
    """
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        return df, True

    # 產生模擬資料（供 UI 測試與雲端展示）
    np.random.seed(42)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=250).strftime("%Y-%m-%d").tolist()
    sample_stocks = [
        ("2330", "台積電"), ("2317", "鴻海"), ("2454", "聯發科"),
        ("3715", "定穎投控"), ("6488", "環球晶"), ("4931", "新盛力"),
        ("2374", "佳能"), ("3017", "奇鋐"), ("3231", "緯創"), ("2382", "廣達")
    ]
    records = []
    for sid, sname in sample_stocks:
        base_price = np.random.uniform(60, 500)
        prices = base_price * np.cumprod(1 + np.random.normal(0.001, 0.022, len(dates)))
        holding_ratio = np.random.uniform(1.0, 8.0)
        for i, d in enumerate(dates):
            close_p = round(prices[i], 2)
            open_p = round(close_p * (1 + np.random.uniform(-0.015, 0.015)), 2)
            high_p = round(max(open_p, close_p) * (1 + np.random.uniform(0, 0.02)), 2)
            low_p = round(min(open_p, close_p) * (1 - np.random.uniform(0, 0.02)), 2)
            vol = int(np.random.uniform(1500, 18000))
            # 模擬偶發投信突襲大買
            if i > 20 and np.random.rand() < 0.03:
                trust_net = int(vol * np.random.uniform(0.08, 0.22))
            else:
                trust_net = int(np.random.normal(0, vol * 0.01))
            holding_ratio = max(0.0, min(14.0, holding_ratio + trust_net * 0.0005))
            records.append({
                "date": d, "stock_id": sid, "stock_name": sname,
                "open": open_p, "high": high_p, "low": low_p, "close": close_p,
                "volume": vol, "trust_net_shares": trust_net,
                "trust_holding_ratio": round(holding_ratio, 2)
            })
    return pd.DataFrame(records), False


# --- 3. 投信高勝率策略計算引擎 ---
@st.cache_data
def run_strategy_engine(
    df: pd.DataFrame,
    min_amount_wan: int,
    min_vol_ratio: float,
    max_holding_ratio: float,
    max_bias_20d: float,
    hold_days: int,
    stop_loss_pct: float
):
    df = df.sort_values(["stock_id", "date"]).reset_index(drop=True)
    g = df.groupby("stock_id", group_keys=False)

    # 籌碼與技術指標
    df["trust_amount"] = df["trust_net_shares"] * df["close"] * 1000
    df["trust_vol_ratio"] = df["trust_net_shares"] / df["volume"].replace(0, np.nan)
    df["past_20d_trust_sum"] = g["trust_net_shares"].apply(lambda s: s.rolling(20).sum().shift(1))
    df["trust_3d_buy_days"] = g["trust_net_shares"].apply(lambda s: (s > 0).rolling(3).sum())
    df["trust_3d_sum_amount"] = g["trust_amount"].apply(lambda s: s.rolling(3).sum())

    df["ma20"] = g["close"].apply(lambda s: s.rolling(20).mean())
    df["ma20_prev5"] = df["ma20"].shift(5)
    df["vol_ma5"] = g["volume"].apply(lambda s: s.rolling(5).mean().shift(1))
    df["bias_20d"] = (df["close"] - df["ma20"]) / df["ma20"]

    # 策略濾網
    cond_holder = (df["trust_holding_ratio"] >= 0.3) & (df["trust_holding_ratio"] <= max_holding_ratio)
    cond_vol_ratio = (df["trust_vol_ratio"] >= min_vol_ratio / 100.0) & (df["trust_vol_ratio"] <= 0.35)
    cond_sudden = (df["past_20d_trust_sum"].abs() <= 50) & (df["trust_amount"] >= min_amount_wan * 10_000)
    cond_streak = (df["trust_3d_buy_days"] >= 2) & (df["trust_net_shares"] > 0) & (df["trust_3d_sum_amount"] >= min_amount_wan * 15_000)
    cond_trend = (df["close"] > df["ma20"]) & (df["ma20"] > df["ma20_prev5"]) & (df["bias_20d"] <= max_bias_20d / 100.0)
    cond_price_vol = (df["volume"] >= df["vol_ma5"] * 1.1) & (df["close"] >= df["open"])

    df["signal"] = cond_holder & cond_vol_ratio & (cond_sudden | cond_streak) & cond_trend & cond_price_vol
    df["signal_type"] = np.where(
        cond_sudden & cond_streak, "突襲+連買共振",
        np.where(cond_sudden, "沉寂後突襲", np.where(cond_streak, "連續認養", ""))
    )

    # 無前視偏誤回測 (T+1 開盤進場)
    df["entry_price"] = g["open"].shift(-1)
    df["gap_up"] = (df["entry_price"] - df["close"]) / df["close"]
    df["exit_price"] = g["close"].shift(-(1 + hold_days))
    df["min_low"] = g["low"].apply(lambda s: s.shift(-1).rolling(hold_days).min().shift(-(hold_days - 1)))

    valid_bt = df[df["signal"] & df["entry_price"].notna() & df["exit_price"].notna() & (df["gap_up"] <= 0.04)].copy()
    raw_ret = (valid_bt["exit_price"] - valid_bt["entry_price"]) / valid_bt["entry_price"]
    dd_ret = (valid_bt["min_low"] - valid_bt["entry_price"]) / valid_bt["entry_price"]
    sl = -abs(stop_loss_pct) / 100.0
    valid_bt["net_ret"] = np.where(dd_ret <= sl, sl, raw_ret) - 0.0045

    return df, valid_bt


# --- 4. 側邊欄參數控制 ---
df_raw, is_real_data = load_or_simulate_data()

with st.sidebar:
    st.header("⚙️ 投信選股濾網參數")
    if is_real_data:
        st.success("✅ 已載入本機全台股真實資料庫")
    else:
        st.warning("⚠️ 未偵測到 parquet 檔，目前為模擬展示模式")

    min_amount_wan = st.slider("單日投信買超門檻 (萬元)", 500, 10000, 2000, step=500)
    min_vol_ratio = st.slider("買超佔成交量比下限 (%)", 1.0, 20.0, 5.0, step=0.5)
    max_holding_ratio = st.slider("投信持股比上限 (% 避開ETF)", 5.0, 25.0, 12.0, step=1.0)
    max_bias_20d = st.slider("月線最大乖離率 (% 防追高)", 3.0, 20.0, 10.0, step=1.0)

    st.divider()
    st.subheader("📊 回測驗證設定")
    hold_days = st.selectbox("持有交易日數", [3, 5, 10, 20], index=2)
    stop_loss_pct = st.slider("停損防線 (%)", 3.0, 15.0, 7.0, step=0.5)

df_processed, valid_bt = run_strategy_engine(
    df_raw, min_amount_wan, min_vol_ratio, max_holding_ratio, max_bias_20d, hold_days, stop_loss_pct
)

# --- 5. 主畫面 KPI 與今日選股 ---
st.title("📈 台股投信高勝率波段選股與回測觀測站")
latest_date = df_processed["date"].max()
today_picks = df_processed[(df_processed["date"] == latest_date) & df_processed["signal"]].copy()

# 頂部 4 項核心指標
win_rate = (valid_bt["net_ret"] > 0).mean() * 100 if len(valid_bt) > 0 else 0.0
avg_ret = valid_bt["net_ret"].mean() * 100 if len(valid_bt) > 0 else 0.0
pf = (
    valid_bt[valid_bt["net_ret"] > 0]["net_ret"].sum() / abs(valid_bt[valid_bt["net_ret"] < 0]["net_ret"].sum())
    if len(valid_bt) > 0 and (valid_bt["net_ret"] < 0).any() else 0.0
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("最新資料日期", latest_date)
c2.metric("今日符合選股檔數", f"{len(today_picks)} 檔")
c3.metric(f"歷史 {hold_days} 日勝率", f"{win_rate:.1f}%", f"樣本 {len(valid_bt)} 次")
c4.metric(f"平均淨報酬 / 獲利因子", f"{avg_ret:.2f}%", f"PF: {pf:.2f}")

st.divider()

# 今日選股清單表格
st.subheader(f"🎯 {latest_date} 投信高勝率觀察名單")
if today_picks.empty:
    st.info("今日無符合嚴格濾網的個股，可嘗試在左側欄微調「買超門檻」或「佔量比」。")
else:
    today_picks["買超金額(萬)"] = (today_picks["trust_amount"] / 10_000).round(0).astype(int)
    today_picks["買超佔量比(%)"] = (today_picks["trust_vol_ratio"] * 100).round(2)
    today_picks["月線乖離(%)"] = (today_picks["bias_20d"] * 100).round(2)
    cols = [c for c in ["stock_id", "stock_name", "signal_type", "close", "trust_net_shares", "買超金額(萬)", "買超佔量比(%)", "trust_holding_ratio", "月線乖離(%)"] if c in today_picks.columns]
    st.dataframe(today_picks.sort_values("買超佔量比(%)", ascending=False)[cols], use_container_width=True, hide_index=True)

# --- 6. 個股 K 線與投信籌碼連動圖表 ---
st.divider()
st.subheader("🔍 個股 K 線與投信買賣超籌碼透視")
stock_options = (
    today_picks["stock_id"].tolist()
    if not today_picks.empty
    else df_processed["stock_id"].unique()[:20].tolist()
)
selected_sid = st.selectbox("選擇欲檢視的股票代號", stock_options)

sub_df = df_processed[df_processed["stock_id"] == selected_sid].tail(90)
if not sub_df.empty:
    sname = sub_df["stock_name"].iloc[-1] if "stock_name" in sub_df.columns else ""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.68, 0.32], subplot_titles=(f"{selected_sid} {sname} 日K線與月線", "投信每日買賣超 (張)")
    )
    # K 線（台股紅漲綠跌）
    fig.add_trace(go.Candlestick(
        x=sub_df["date"], open=sub_df["open"], high=sub_df["high"],
        low=sub_df["low"], close=sub_df["close"],
        increasing_line_color="#E53935", decreasing_line_color="#43A047", name="K線"
    ), row=1, col=1)
    # 20日均線
    fig.add_trace(go.Scatter(
        x=sub_df["date"], y=sub_df["ma20"],
        line=dict(color="#1E88E5", width=1.8), name="20MA"
    ), row=1, col=1)
    # 投信買賣超柱狀圖
    bar_colors = ["#E53935" if v >= 0 else "#43A047" for v in sub_df["trust_net_shares"]]
    fig.add_trace(go.Bar(
        x=sub_df["date"], y=sub_df["trust_net_shares"],
        marker_color=bar_colors, name="投信買賣超"
    ), row=2, col=1)

    fig.update_layout(height=560, xaxis_rangeslider_visible=False, showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)
