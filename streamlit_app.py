"""ESG Wealth Managers: interactive 60/40 simulator (2270 Financial Modeling, Nova SBE).
The calculation functions below are identical to Section 4 of the group notebook."""
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

START_DATE = "2017-01-01"
END_DATE = "2026-11-28"
ESG = ["IESE.AS", "KLMH.DE"]
CONV = ["IMAE.AS", "EUNA.DE"]

# ---------------- core functions (same as the notebook) ----------------
def rebalance_dates(returns, frequency):
    # first trading day of every month ("M"), quarter ("Q") or year ("Y");
    # frequency=None means buy-and-hold (never rebalance after day one)
    if frequency is None:
        return set()
    period_codes = {"M": "M", "Q": "Q", "Y": "Y"}
    periods = returns.index.to_period(period_codes[frequency])
    first_days = returns.groupby(periods).head(1).index
    return set(first_days[1:])          # day one is the initial purchase, not a rebalance


def min_variance_equity_weight(history, low=0.30, high=0.60):
    # two-asset minimum-variance weight (closed form), kept inside the mandate limits
    var_e = history.iloc[:, 0].var()
    var_b = history.iloc[:, 1].var()
    cov_eb = history.iloc[:, 0].cov(history.iloc[:, 1])
    w = (var_b - cov_eb) / (var_e + var_b - 2 * cov_eb)
    return float(np.clip(w, low, high))


def backtest(asset_returns, equity_weight=0.60, frequency="Q", cost=0.001,
             rule="fixed", lookback=252, bounds=(0.30, 0.60)):
    # asset_returns: daily simple returns, column 0 = equity ETF, column 1 = bond ETF
    # returns a DataFrame with the daily portfolio return, value, equity weight and costs
    dates_to_rebalance = rebalance_dates(asset_returns, frequency)
    w = np.array([equity_weight, 1 - equity_weight])   # weights at the start of day one
    value = 1.0
    rows = []

    for date, r in asset_returns.iterrows():
        cost_today = 0.0
        if date in dates_to_rebalance:
            target_equity = equity_weight
            if rule == "min_variance":
                # only returns dated BEFORE today -> no look-ahead bias
                history = asset_returns.loc[asset_returns.index < date].tail(lookback)
                if len(history) == lookback:
                    target_equity = min_variance_equity_weight(history, *bounds)
            target = np.array([target_equity, 1 - target_equity])
            turnover = np.abs(target - w).sum()          # share of the portfolio traded
            cost_today = turnover * cost
            value = value * (1 - cost_today)
            w = target

        gross = float(w @ r.to_numpy())                  # today's return with today's weights
        value = value * (1 + gross)
        rows.append({"date": date, "equity_weight": w[0], "cost": cost_today,
                     "value": value})
        w = w * (1 + r.to_numpy()) / (1 + gross)         # weights drift with prices overnight

    out = pd.DataFrame(rows).set_index("date")
    previous_value = out["value"].shift(1).fillna(1.0)
    out["return"] = out["value"] / previous_value - 1    # net of transaction costs
    return out


def max_drawdown(values):
    hwm = values.cummax()                                 # high-water mark
    return float((values / hwm - 1).min())


def performance(p, b, rf, days=252):
    # p, b: daily simple returns of portfolio and benchmark; rf: daily risk-free return
    p_ex, b_ex = p - rf, b - rf
    beta = p_ex.cov(b_ex) / b_ex.var()                    # not annualized
    alpha = (p_ex.mean() - beta * b_ex.mean()) * days     # annualized
    active = p - b
    tracking_error = active.std() * np.sqrt(days)
    values = (1 + p).cumprod()
    years = len(p) / days
    return {
        "Annualized average return": p.mean() * days,
        "Compound annual growth rate": values.iloc[-1] ** (1 / years) - 1,
        "Annualized volatility": p.std() * np.sqrt(days),
        "Sharpe ratio": p_ex.mean() * days / (p_ex.std() * np.sqrt(days)),
        "Maximum drawdown": max_drawdown(values),
        "Beta": beta,
        "Alpha (annualized)": alpha,
        "Tracking error": tracking_error,
        "Information ratio": active.mean() * days / tracking_error if tracking_error > 0 else np.nan,
    }
# ------------------------------------------------------------------------


DATA_FILE = Path(__file__).parent / "data_snapshot.csv"   # saved from the notebook (same API, same fixed dates)


@st.cache_data(show_spinner="Loading prices and the ECB rate...")
def load_data():
    # Yahoo Finance often blocks cloud servers, so the app reads a snapshot of the
    # notebook's own download (fixed dates -> identical numbers). Live download is the fallback.
    if DATA_FILE.exists():
        snap = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True, float_precision="round_trip")
        return snap[ESG + CONV], snap["rf"]

    data = yf.download(ESG + CONV, start=START_DATE, end=END_DATE,
                       interval="1d", auto_adjust=True, progress=False)
    prices = data["Close"][ESG + CONV]
    prices.index = prices.index.tz_localize(None)
    prices = prices.dropna()
    returns = prices.pct_change().dropna()
    if returns.empty:
        raise RuntimeError("Yahoo Finance returned no data. Please try again in a few minutes.")

    url = "https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV"
    response = requests.get(url, params={"startPeriod": START_DATE, "format": "csvdata"},
                            timeout=60)
    response.raise_for_status()
    ecb = pd.read_csv(StringIO(response.text))
    rf_annual = ecb.set_index(pd.to_datetime(ecb["TIME_PERIOD"]))["OBS_VALUE"] / 100
    rf_annual = rf_annual.reindex(rf_annual.index.union(returns.index)).ffill()
    rf = (1 + rf_annual.reindex(returns.index)) ** (1 / 252) - 1
    return returns, rf


st.set_page_config(page_title="ESG 60/40 simulator", layout="wide")
st.title("ESG Wealth Managers: sustainable 60/40 simulator")
st.caption("Strategy: European SRI equity ETF (IESE) + EUR-hedged green bond ETF (KLMH). "
           "Benchmark: the same rule with conventional ETFs (IMAE + EUNA). "
           "Default settings reproduce the base case in our prospectus and notebook.")

returns, rf = load_data()

with st.sidebar:
    st.header("Assumptions")
    equity = st.slider("Equity weight (%)", 20, 80, 60, 5) / 100
    freq_label = st.selectbox("Rebalancing", ["Quarterly", "Monthly", "Yearly", "Never (buy-and-hold)"])
    frequency = {"Monthly": "M", "Quarterly": "Q", "Yearly": "Y", "Never (buy-and-hold)": None}[freq_label]
    cost_bp = st.slider("Transaction cost (basis points per unit traded)", 0, 50, 10, 5)
    rule_label = st.radio("Allocation rule", ["Fixed weights", "Minimum variance (30-60% equity)"])
    rule = "fixed" if rule_label == "Fixed weights" else "min_variance"
    start = st.date_input("Start date", value=returns.index[0].date(),
                          min_value=returns.index[0].date(),
                          max_value=(returns.index[-1] - pd.Timedelta(days=400)).date())
    st.caption("Each change reruns both the ESG strategy and the conventional benchmark "
               "with the same assumption.")

r = returns.loc[returns.index >= pd.Timestamp(start)]
rf_s = rf.loc[r.index]
esg = backtest(r[ESG], equity, frequency, cost_bp / 10000, rule=rule)
conv = backtest(r[CONV], equity, frequency, cost_bp / 10000, rule=rule)
p, b = esg["return"], conv["return"]

s = performance(p, b, rf_s)
sb = performance(b, b, rf_s)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Annualized return", f"{s['Annualized average return']:.2%}",
          f"{s['Annualized average return'] - sb['Annualized average return']:+.2%} vs benchmark")
c2.metric("Volatility", f"{s['Annualized volatility']:.2%}",
          f"{s['Annualized volatility'] - sb['Annualized volatility']:+.2%} vs benchmark",
          delta_color="inverse")
c3.metric("Sharpe ratio", f"{s['Sharpe ratio']:.2f}",
          f"{s['Sharpe ratio'] - sb['Sharpe ratio']:+.2f} vs benchmark")
c4.metric("Information ratio", f"{s['Information ratio']:.2f}")

chart = pd.DataFrame({"ESG strategy": esg["value"], "Conventional benchmark": conv["value"]})
start_row = pd.DataFrame(1.0, index=[chart.index[0] - pd.Timedelta(days=1)], columns=chart.columns)
st.subheader("Growth of EUR 1, net of transaction costs")
st.line_chart(pd.concat([start_row, chart]))

st.subheader("Performance measures")
pct = ["Annualized average return", "Compound annual growth rate", "Annualized volatility",
       "Maximum drawdown", "Alpha (annualized)", "Tracking error"]
table = pd.DataFrame({"ESG strategy": s, "Conventional benchmark": sb})
table.loc["Total transaction costs"] = [esg["cost"].sum(), conv["cost"].sum()]
table.loc[pct + ["Total transaction costs"]] *= 100
table.index = [i + " (%)" if i in pct + ["Total transaction costs"] else i for i in table.index]
st.dataframe(table.round(2), width="stretch")

st.subheader("Stress periods (period return, %)")
periods = {"COVID-19 crash (19 Feb - 23 Mar 2020)": ("2020-02-19", "2020-03-23"),
           "2022 rate shock (calendar 2022)": ("2022-01-01", "2022-12-31")}
stress = {}
for name, (a, z) in periods.items():
    if pd.Timestamp(a) >= r.index[0]:
        stress[name] = {"ESG strategy": ((1 + p.loc[a:z]).prod() - 1) * 100,
                        "Conventional benchmark": ((1 + b.loc[a:z]).prod() - 1) * 100}
if stress:
    st.dataframe(pd.DataFrame(stress).T.round(2), width="stretch")
else:
    st.write("No stress period falls inside the selected sample.")

st.subheader("Equity weight over time (ESG strategy)")
st.line_chart(esg["equity_weight"] * 100)

st.caption("Data: Yahoo Finance adjusted prices (yfinance) and the ECB deposit facility rate "
           "(ECB Data Portal), 2017-2026. Beta is not annualized. Historical results do not "
           "guarantee future performance. Educational project, not investment advice.")
