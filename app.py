import pandas as pd
import requests
import streamlit as st

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
}


def _clean_num(series: pd.Series) -> pd.Series:
  return pd.to_numeric(
      series.astype(str).str.replace(",", "", regex=False).str.strip(),
      errors="coerce",
  )


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_twse_t86(date_yyyymmdd: str) -> pd.DataFrame:
  """抓取證交所指定日期（YYYYMMDD）上市三大法人買賣超（T86），回傳買賣超單位為「張」。"""
  url = "https://www.twse.com.tw/rwd/zh/fund/T86"
  params = {
      "response": "json",
      "date": date_yyyymmdd,
      "selectType": "ALLBUT0999",
  }
  try:
    resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
  except Exception:
    return pd.DataFrame()

  if payload.get("stat") != "OK" or not payload.get("data"):
    return pd.DataFrame()

  fields = payload.get("fields", [])
  df = pd.DataFrame(payload["data"], columns=fields)
  if df.empty or "證券代號" not in df.columns:
    return pd.DataFrame()

  df["stock_id"] = df["證券代號"].astype(str).str.strip()
  df["stock_name"] = (
      df["證券名稱"].astype(str).str.strip() if "證券名稱" in df.columns else ""
  )

  # 證交所 T86 欄位單位通常為「股」，轉為「張」方便與量能、股本張數對齊
  trust_col = next((c for c in fields if "投信買賣超" in c), None)
  foreign_col = next(
      (c for c in fields if "外陸資買賣超" in c or "外資買賣超" in c), None
  )

  df["trust_net"] = (
      _clean_num(df[trust_col]).fillna(0) / 1000.0 if trust_col else 0.0
  )
  df["foreign_net"] = (
      _clean_num(df[foreign_col]).fillna(0) / 1000.0 if foreign_col else 0.0
  )
  df["date"] = pd.to_datetime(date_yyyymmdd, format="%Y%m%d")
  df["market"] = "上市"

  return df[[
      "date",
      "market",
      "stock_id",
      "stock_name",
      "trust_net",
      "foreign_net",
  ]]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_twse_close_and_vol(date_yyyymmdd: str) -> pd.DataFrame:
  """抓取證交所指定日期（YYYYMMDD）上市個股收盤價與成交量（張）。"""
  url = "https://www.twse.com.tw/exchangeReport/MI_INDEX"
  params = {
      "response": "json",
      "date": date_yyyymmdd,
      "type": "ALLBUT0999",
  }
  try:
    resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
  except Exception:
    return pd.DataFrame()

  if payload.get("stat") != "OK":
    return pd.DataFrame()

  # MI_INDEX 有多個 tables，尋找包含「證券代號」與「收盤價」的表格
  target_table = None
  for tbl in payload.get("tables", []):
    cols = tbl.get("fields", [])
    rows = tbl.get("data", [])
    if "證券代號" in cols and "收盤價" in cols and rows:
      target_table = pd.DataFrame(rows, columns=cols
