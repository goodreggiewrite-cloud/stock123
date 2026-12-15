import numpy as np
import pandas as pd


def add_capital_ratio_to_ranking(
    df: pd.DataFrame,
    net_col: str = "trust_net",
    amt_wan_col: str = "buy_amt_wan",
    capital_b_col: str = "capital_billion",
    min_capital_ratio: float = 0.0,
    sort_by: str = "ratio",  # "ratio" | "capital_ratio" | "shares" | "amount"
) -> pd.DataFrame:
  """為投信或外資排行 DataFrame 加上「股本比(%)」，並支援依股本比篩選與排序。"""
  if df is None or df.empty:
    return pd.DataFrame()

  out = df.copy()
  if capital_b_col not in out.columns:
    out["股本比(%)"] = np.nan
    out["金額股本比(%)"] = np.nan
    return out

  cap_b = pd.to_numeric(out[capital_b_col], errors="coerce")
  net_sh = pd.to_numeric(out[net_col], errors="coerce").fillna(0.0)

  # 1. 買超張數佔股本比(%)：1 億股本 = 100,000 張
  out["股本比(%)"] = np.where(
      (cap_b > 0) & (net_sh > 0),
      (net_sh / (cap_b * 100_000)) * 100,
      0.0,
  )

  # 2. 買超金額佔股本比(%)：1 億股本 = 10,000 萬元
  if amt_wan_col in out.columns:
    amt_wan = pd.to_numeric(out[amt_wan_col], errors="coerce").fillna(0.0)
    out["金額股本比(%)"] = np.where(
        (cap_b > 0) & (amt_wan > 0),
        (amt_wan / (cap_b * 10_000)) * 100,
        0.0,
    )

  # 篩選最小股本比（%）
  if min_capital_ratio > 0:
    out = out[out["股本比(%)"] >= min_capital_ratio].copy()

  if out.empty:
    return out

  # 依指定欄位排序
  if sort_by == "capital_ratio":
    out = out.sort_values(by="股本比(%)", ascending=False)
  elif sort_by == "amount" and amt_wan_col in out.columns:
    out = out.sort_values(by=amt_wan_col, ascending=False)
  elif sort_by == "shares":
    out = out.sort_values(by=net_col, ascending=False)

  out = out.reset_index(drop=True)
  if "rank" in out.columns:
    out["rank"] = out.index + 1
  else:
    out.insert(0, "rank", out.index + 1)

  return out
