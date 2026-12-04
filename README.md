# ESG 60/40 simulator

Interactive companion to our 2270 Financial Modeling (Nova SBE) group prospectus.
It backtests a 60/40 portfolio of a European SRI equity ETF and a EUR-hedged green bond ETF
against the same rule with conventional ETFs. The user can change the equity weight,
rebalancing frequency, transaction costs, allocation rule and start date, and sees the effect on
performance and on the benchmark comparison. The calculation functions are identical to the
group notebook, and the default settings reproduce the prospectus base case.

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Data
The app reads `data_snapshot.csv`: the daily ETF returns (Yahoo Finance via `yfinance`) and the
ECB deposit facility rate (ECB Data Portal), saved from the group notebook's own API download with
the same fixed dates (22 Nov 2017 to 27 Nov 2026). Yahoo Finance often blocks downloads from cloud
servers, so the snapshot keeps the app reliable and its numbers identical to the notebook. If the
file is missing, the app downloads the data live instead.
