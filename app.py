import streamlit as st

lookback = st.selectbox("統計區間（交易日）", [1, 3, 5], index=0)
top_n = st.slider("顯示前幾名", min_value=5, max_value=50, value=20, step=5)

trust_rank, foreign_rank = get_institutional_buy_rankings(
    df, lookback_days=lookback, top_n=top_n
)

tab1, tab2 = st.tabs(["投信買超排行", "外資買超排行"])

with tab1:
  if trust_rank.empty:
    st.info("目前無符合條件的投信買超資料。")
  else:
    st.dataframe(trust_rank, use_container_width=True)

with tab2:
  if foreign_rank.empty:
    st.info("目前無符合條件的外資買超資料。")
  else:
    st.dataframe(foreign_rank, use_container_width=True)
