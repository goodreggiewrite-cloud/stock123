import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="台股投信勝率回測系統", page_icon="📊", layout="wide")


# --- 1. 資料載入（對接你的 tw_stocks_3y.parquet） ---
@st.cache_data
def load_data(parquet_path: str = "./tw_stock_data/tw_stocks_3y.parquet") -> tuple[pd.DataFrame, bool]:
    if os.path.exists(parquet_path):
        return pd.read_parquet(parquet_path), True

    # 若尚未放入真實資料，產生 3 年模擬資料供測試回測引擎
    np.random.seed(123)
    dates = pd.bdate_range(end="2026-12-15", periods=730).strftime("%Y-%m-%d").tolist()
    stocks = [
        ("2330", "台積電"), ("3715", "定穎投控"), ("6488", "環球晶"), ("4931", "新盛力"),
        ("2374", "佳能"), ("3017", "奇鋐"), ("3231", "緯創"), ("2382", "廣達"),
        ("2301", "光寶科"), ("2313", "華通"), ("2345", "智邦"), ("3491", "昇達科")
    ]
    rows = []
    for sid, sname in stocks:
        price = np.random.uniform(50, 400)
        rets = np.random.normal(0.0008, 0.024, len(dates))
        closes = price * np.cumprod(1 + rets)
        hold_r = np.random.uniform(1.0, 6.0)
        for i, d in enumerate(dates):
            c = round(closes[i], 2)
            o = round(c * (1 + np.random.uniform(-0.015, 0.015)), 2)
            h = round(max(o, c) * (1 + np.random.uniform(0, 0.025)), 2)
            l = round(min(o, c) * (1 - np.random.uniform(0, 0.025)), 2)
            v = int(np.random.uniform(1200, 20000))
            t_net = int(v * np.random.uniform(0.07, 0.25)) if (i > 20 and np.random.rand() < 0.025) else int(np.random.normal(0, v * 0.008))
            hold_r = max(0.0, min(14.0, hold_r + t_net * 0.0004))
            rows.append({
                "date": d, "stock_id": sid, "stock_name": sname,
                "open": o, "high": h, "low": l, "close": c,
                "volume": v, "trust_net_shares": t_net, "trust_holding_ratio": round(hold_r, 2)
            })
    return pd.DataFrame(rows), False


# --- 2. 核心回測引擎 ---
@st.cache_data
def run_backtest(
    df: pd.DataFrame,
    strategy_mode: str,
    min_amount_wan: int,
    min_vol_ratio: float,
    max_holding_ratio: float,
    hold_days: int,
    max_gap_up: float,
    stop_loss: float,
    take_profit: float,
    use_ma20_filter: bool
) -> tuple[pd.DataFrame, dict]:
    df = df.sort_values(["stock_id", "date"]).reset_index(drop=True)
    g = df.groupby("stock_id", group_keys=False)

    # 計算基礎籌碼與技術特徵
    df["trust_amount"] = df["trust_net_shares"] * df["close"] * 1000
    df["trust_vol_ratio"] = df["trust_net_shares"] / df["volume"].replace(0, np.nan)
    df["past_20d_trust_sum"] = g["trust_net_shares"].apply(lambda s: s.rolling(20).sum().shift(1))
    df["trust_3d_buy_days"] = g["trust_net_shares"].apply(lambda s: (s > 0).rolling(3).sum())
    df["trust_3d_sum_amount"] = g["trust_amount"].apply(lambda s: s.rolling(3).sum())
    df["ma20"] = g["close"].apply(lambda s: s.rolling(20).mean())
    df["month"] = pd.to_datetime(df["date"]).dt.month

    # 基礎過濾（排除高持股 ETF 與盤後鉅額配對）
    cond_base = (
        (df["trust_holding_ratio"] >= 0.2) &
        (df["trust_holding_ratio"] <= max_holding_ratio) &
        (df["trust_vol_ratio"] >= min_vol_ratio / 100.0) &
        (df["trust_vol_ratio"] <= 0.35)
    )
    if use_ma20_filter:
        cond_base = cond_base & (df["close"] > df["ma20"])

    # 依據選擇的策略模式定義進場訊號
    cond_sudden = (df["past_20d_trust_sum"].abs() <= 50) & (df["trust_amount"] >= min_amount_wan * 10_000)
    cond_streak = (df["trust_3d_buy_days"] >= 2) & (df["trust_net_shares"] > 0) & (df["trust_3d_sum_amount"] >= min_amount_wan * 15_000)

    if strategy_mode == "沉寂後首次突襲大買":
        df["signal"] = cond_base & cond_sudden
    elif strategy_mode == "連續認養建倉 (近3日買>=2天)":
        df["signal"] = cond_base & cond_streak
    else:  # 雙引擎聯集
        df["signal"] = cond_base & (cond_sudden | cond_streak)

    # 無前視偏誤交易模擬（T+1 開盤進場）
    df["entry_date"] = g["date"].shift(-1)
    df["entry_price"] = g["open"].shift(-1)
    df["gap_up"] = (df["entry_price"] - df["close"]) / df["close"]
    df["exit_date"] = g["date"].shift(-(1 + hold_days))
    df["exit_price"] = g["close"].shift(-(1 + hold_days))

    # 持有期間盤中最高價與最低價（用於判斷停利與停損）
    df["period_min_low"] = g["low"].apply(lambda s: s.shift(-1).rolling(hold_days).min().shift(-(hold_days - 1)))
    df["period_max_high"] = g["high"].apply(lambda s: s.shift(-1).rolling(hold_days).max().shift(-(hold_days - 1)))

    trades = df[
        df["signal"] &
        df["entry_price"].notna() &
        df["exit_price"].notna() &
        (df["gap_up"] <= max_gap_up / 100.0)
    ].copy()

    if trades.empty:
        return trades, {}

    raw_ret = (trades["exit_price"] - trades["entry_price"]) / trades["entry_price"]
    worst_ret = (trades["period_min_low"] - trades["entry_price"]) / trades["entry_price"]
    best_ret = (trades["period_max_high"] - trades["entry_price"]) / trades["entry_price"]

    sl = -abs(stop_loss) / 100.0
    tp = abs(take_profit) / 100.0

    # 出場判定：先檢查是否觸及停損，再檢查是否觸及停利，否則到期收盤出場
    gross_ret = np.where(worst_ret <= sl, sl, np.where(best_ret >= tp, tp, raw_ret))
    trades["exit_reason"] = np.where(worst_ret <= sl, "觸及停損", np.where(best_ret >= tp, "觸及停利", f"持有滿{hold_days}日"))
    trades["net_ret"] = gross_ret - 0.0045  # 扣除手續費與證交稅 0.45%

    # 分層標籤（供交叉統計）
    trades["買超佔量區間"] = pd.cut(
        trades["trust_vol_ratio"] * 100,
        bins=[0, 8, 15, 35],
        labels=["5%~8% (溫和介入)", "8%~15% (主力鎖碼)", "15%~35% (強勢包場)"]
    )
    trades["作帳月份屬性"] = np.where(trades["month"].isin([3, 6, 9, 12]), "季底作帳月 (3/6/9/12月)", "一般月份")

    # 計算總體績效指標
    wins = trades[trades["net_ret"] > 0]["net_ret"]
    losses = trades[trades["net_ret"] <= 0]["net_ret"]

    # 計算按時間排序的累積報酬曲線與最大回撤 (MDD)
    trades = trades.sort_values("entry_date").reset_index(drop=True)
    # 假設每次投入固定資金的 20% 倉位計算組合淨值曲線
    trades["portfolio_ret"] = trades["net_ret"] * 0.20
    trades["equity_curve"] = (1 + trades["portfolio_ret"]).cumprod()
    trades["peak"] = trades["equity_curve"].cummax()
    trades["drawdown"] = (trades["equity_curve"] - trades["peak"]) / trades["peak"]

    metrics = {
        "total_trades": len(trades),
        "win_rate": (trades["net_ret"] > 0).mean() * 100,
        "avg_ret": trades["net_ret"].mean() * 100,
        "median_ret": trades["net_ret"].median() * 100,
        "avg_win": wins.mean() * 100 if len(wins) > 0 else 0.0,
        "avg_loss": losses.mean() * 100 if len(losses) > 0 else 0.0,
        "payoff_ratio": (wins.mean() / abs(losses.mean())) if (len(wins) > 0 and len(losses) > 0) else np.nan,
        "profit_factor": (wins.sum() / abs(losses.sum())) if len(losses) > 0 else np.nan,
        "mdd": trades["drawdown"].min() * 100,
        "final_equity": trades["equity_curve"].iloc[-1]
    }
    return trades, metrics


# --- 3. 介面與互動控制 ---
df_raw, is_real = load_data()

st.title("📊 台股投信勝率全方位回測系統")
if not is_real:
    st.info("💡 目前使用內建模擬資料展示；將 `tw_stocks_3y.parquet` 放入 `./tw_stock_data/` 即可自動切換為全台股 3 年真實回測。")

with st.sidebar:
    st.header("1️⃣ 進場訊號條件")
    strategy_mode = st.selectbox(
        "投信買盤模式",
        ["雙引擎聯集 (突襲 OR 連買)", "沉寂後首次突襲大買", "連續認養建倉 (近3日買>=2天)"]
    )
    min_amount_wan = st.slider("單日投信買超金額下限 (萬元)", 500, 10000, 2000, step=500)
    min_vol_ratio = st.slider("買超佔當日成交量下限 (%)", 2.0, 20.0, 5.0, step=0.5)
    max_holding_ratio = st.slider("投信持股比上限 (% 避開ETF)", 5.0, 25.0, 12.0, step=1.0)
    use_ma20_filter = st.checkbox("濾網：收盤價須站上 20 日均線", value=True)

    st.divider()
    st.header("2️⃣ 交易紀律與風控")
    hold_days = st.selectbox("最大持有交易日數", [3, 5, 10, 15, 20], index=2)
    max_gap_up = st.slider("隔日開盤最大允許跳空 (%)", 1.0, 9.5, 4.0, step=0.5)
    stop_loss = st.slider("固定停損點 (%)", 3.0, 15.0, 7.0, step=0.5)
    take_profit = st.slider("移動/固定停利點 (%)", 5.0, 30.0, 15.0, step=1.0)

trades_df, m = run_backtest(
    df_raw, strategy_mode, min_amount_wan, min_vol_ratio,
    max_holding_ratio, hold_days, max_gap_up, stop_loss, take_profit, use_ma20_filter
)

if trades_df.empty:
    st.warning("在目前嚴格條件下無任何歷史觸發樣本，請嘗試放寬左側欄參數。")
    st.stop()

# --- 4. 核心績效儀表板 ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("總觸發交易次數", f"{m['total_trades']:,} 筆")
c2.metric("策略勝率", f"{m['win_rate']:.2f}%")
c3.metric("單筆平均淨報酬", f"{m['avg_ret']:.2f}%", f"中位數 {m['median_ret']:.2f}%")
c4.metric("賺賠比 / 獲利因子", f"{m['payoff_ratio']:.2f}", f"PF: {m['profit_factor']:.2f}")
c5.metric("組合最大回撤 (MDD)", f"{m['mdd']:.2f}%", f"淨值 {m['final_equity']:.2f}x")

st.divider()

# --- 5. 分層交叉統計（找出高勝率甜蜜點） ---
st.subheader("🔬 分層勝率深度分析（尋找參數甜蜜點）")
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**按「投信買超佔成交量比」分層**")
    vol_group = trades_df.groupby("買超佔量區間", observed=False).agg(
        樣本數=("net_ret", "count"),
        勝率_pct=("net_ret", lambda s: round((s > 0).mean() * 100, 2)),
        平均淨報酬_pct=("net_ret", lambda s: round(s.mean() * 100, 2))
    ).reset_index()
    st.dataframe(vol_group, use_container_width=True, hide_index=True)

with col_right:
    st.markdown("**按「季底作帳效應」分層**")
    month_group = trades_df.groupby("作帳月份屬性").agg(
        樣本數=("net_ret", "count"),
        勝率_pct=("net_ret", lambda s: round((s > 0).mean() * 100, 2)),
        平均淨報酬_pct=("net_ret", lambda s: round(s.mean() * 100, 2))
    ).reset_index()
    st.dataframe(month_group, use_container_width=True, hide_index=True)

# --- 6. 資金淨值曲線與回撤圖表 ---
st.divider()
st.subheader("📈 模擬資金淨值曲線與回撤走勢 (假設單筆 20% 倉位)")
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.7, 0.3])
fig.add_trace(go.Scatter(
    x=trades_df["entry_date"], y=trades_df["equity_curve"],
    line=dict(color="#1E88E5", width=2), name="累積淨值"
), row=1, col=1)
fig.add_trace(go.Scatter(
    x=trades_df["entry_date"], y=trades_df["drawdown"] * 100,
    fill="tozeroy", line=dict(color="#E53935", width=1), name="回撤 (%)"
), row=2, col=1)
fig.update_layout(height=460, showlegend=False, margin=dict(l=20, r=20, t=20, b=20))
st.plotly_chart(fig, use_container_width=True)

# --- 7. 逐筆回測交易明細與匯出 ---
st.divider()
st.subheader("📋 歷史回測逐筆交易明細")
show_cols = [c for c in [
    "date", "stock_id", "stock_name", "entry_date", "entry_price",
    "exit_date", "exit_price", "exit_reason", "net_ret"
] if c in trades_df.columns]

display_trades = trades_df[show_cols].copy()
display_trades["net_ret"] = (display_trades["net_ret"] * 100).round(2)
display_trades = display_trades.rename(columns={"net_ret": "淨報酬(%)"})

st.dataframe(display_trades.sort_values("date", ascending=False), use_container_width=True, hide_index=True)
csv_data = display_trades.to_csv(index=False).encode("utf-8-sig")
st.download_button("⬇️ 下載完整回測明細 (CSV)", data=csv_data, file_name="trust_backtest_trades.csv", mime="text/csv")
