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
Downloaded at start-up through APIs: Yahoo Finance (`yfinance`) and the ECB Data Portal.
No data files are needed.
