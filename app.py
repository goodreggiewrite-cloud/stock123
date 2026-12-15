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

  target_table = None
  for tbl in payload.get("tables", []):
    cols = tbl.get("fields", [])
    rows = tbl.get("data", [])
    if "證券代號" in cols and "收盤價" in cols and rows:
      valid_rows = [r for r in rows if len(r) == len(cols)]
      if valid_rows:
        target_table = pd.DataFrame(valid_rows, columns=cols)
        break

  if target_table is None or target_table.empty:
    return pd.DataFrame()

  target_table["stock_id"] = target_table["證券代號"].astype(str).str.strip()
  target_table["close"] = _clean_num(target_table["收盤價"])

  vol_col = next(
      (c for c in target_table.columns if "成交股數" in c),
      None,
  )
  target_table["volume"] = (
      _clean_num(target_table[vol_col]).fillna(0) / 1000.0 if vol_col else 0.0
  )

  return target_table[["stock_id", "close", "volume"]].dropna(subset=["close"])
