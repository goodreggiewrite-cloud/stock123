import numpy as np
import pandas as pd


def screen_and_backtest_trust_window(
    df: pd.DataFrame,
    min_trust_days: int = 3,
    min_trust_shares: float = 300,
    min_capital_b: float = 5.0,
    max_capital_b: float = 80.0,
    min_turnover: float = 1.5,
    max_turnover: float = 12.0,
    min_vol_ma5: float = 2000,
    max_dist_high_pct: float = 5.0,
) -> tuple[pd.DataFrame, dict]:
  """針對台股日線與籌碼資料，加入股本上下限篩選季底投信作帳候選股並回測。"""
  data = df.copy()
  data["date"] = pd.to_datetime(data["date"])
  data = data.sort_values(["stock_id", "date"]).reset_index(drop=True)

  g = data.groupby("stock_id", group_keys=False)

  # 1. 均線、量能、週轉率（volume 單位：張；capital_billion 單位：億元）
  data["vol_ma5"] = g["volume"].transform(
      lambda s: s.rolling(5, min_periods=5).mean()
  )
  data["ma5"] = g["close"].transform(
      lambda s: s.rolling(5, min_periods=5).mean()
  )
  data["ma10"] = g["close"].transform(
      lambda s: s.rolling(10, min_periods=10).mean()
  )
  data["ma20"] = g["close"].transform(
      lambda s: s.rolling(20, min_periods=20).mean()
  )

  data["turnover_pct"] = np.where(
      data["capital_billion"] > 0,
      (data["volume"] / (data["capital_billion"] * 100_000)) * 100,
      np.nan,
  )

  # 2. 投信連續買超天數與近 3 日累計買超
  trust_buy_flag = (data["trust_net"] > min_trust_shares).astype(int)
  data["trust_consec_days"] = trust_buy_flag.groupby(data["stock_id"]).apply(
      lambda s: s.groupby((s == 0).cumsum()).cumsum()
  )
  data["trust_3d"] = g["trust_net"].transform(
      lambda s: s.rolling(3, min_periods=3).sum()
  )
  data["foreign_3d"] = g["foreign_net"].transform(
      lambda s: s.rolling(3, min_periods=3).sum()
  )

  # 3. 距近 20 日高點距離（%）
  data["high_20d_prev"] = g["high"].transform(
      lambda s: s.shift(1).rolling(20, min_periods=20).max()
  )
  data["dist_high_pct"] = np.where(
      data["high_20d_prev"] > 0,
      (data["high_20d_prev"] - data["close"]) / data["high_20d_prev"] * 100,
      np.nan,
  )

  # 4. 篩選條件（含股本上下限）
  cond = (
      data["capital_billion"].between(min_capital_b, max_capital_b)
      & (data["vol_ma5"] >= min_vol_ma5)
      & (data["turnover_pct"].between(min_turnover, max_turnover))
      & (data["trust_consec_days"] >= min_trust_days)
      & (data["trust_3d"] > 0)
      & (data["foreign_3d"] >= -data["trust_3d"] * 0.5)
      & (data["close"] >= data["ma5"])
      & (data["close"] >= data["ma10"])
      & (data["close"] >= data["ma20"])
      & (data["ma5"] >= data["ma10"])
      & (data["volume"] >= data["vol_ma5"] * 0.8)
      & (data["dist_high_pct"] <= max_dist_high_pct)
  )

  # 5. 未來 3 日 / 5 日報酬與最大上漲空間
  data["ret_3d_pct"] = g["close"].transform(lambda s: (s.shift(-3) / s - 1) * 100)
  data["ret_5d_pct"] = g["close"].transform(lambda s: (s.shift(-5) / s - 1) * 100)
  data["max_up_5d_pct"] = g["high"].transform(
      lambda s: (
          pd.concat([s.shift(-i) for i in range(1, 6)], axis=1).max(axis=1)
          / data.loc[s.index, "close"]
          - 1
      )
      * 100
  )

  cols_out = [
      "date",
      "stock_id",
      "close",
      "capital_billion",
      "turnover_pct",
      "trust_consec_days",
      "trust_3d",
      "dist_high_pct",
      "ret_3d_pct",
      "ret_5d_pct",
      "max_up_5d_pct",
  ]
  signals = data.loc[cond, cols_out].copy()

  summary = {
      "total_signals": int(len(signals)),
      "avg_capital_b": (
          round(float(signals["capital_billion"].mean()), 2)
          if len(signals)
          else np.nan
      ),
      "win_rate_3d_pct": (
          round(float((signals["ret_3d_pct"] > 0).mean() * 100), 2)
          if len(signals)
          else np.nan
      ),
      "avg_ret_3d_pct": (
          round(float(signals["ret_3d_pct"].mean()), 2)
          if len(signals)
          else np.nan
      ),
      "win_rate_5d_pct": (
          round(float((signals["ret_5d_pct"] > 0).mean() * 100), 2)
          if len(signals)
          else np.nan
      ),
      "avg_ret_5d_pct": (
          round(float(signals["ret_5d_pct"].mean()), 2)
          if len(signals)
          else np.nan
      ),
      "avg_max_up_5d_pct": (
          round(float(signals["max_up_5d_pct"].mean()), 2)
          if len(signals)
          else np.nan
      ),
  }

  return signals, summary
