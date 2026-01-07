# pandas-datareader
Your Gateway to Many Free Data Sources

Best for: Macroeconomic data, indices, Fama-French factors, some stock data

`pandas-datareader` used to be part of pandas. Now it’s a separate project that plugs into sources like:
- FRED (Federal Reserve)
- Fama/French datasets
- World Bank
- OECD
…and more, depending on configuration.

## Install
```text
pip install pandas-datareader
```

## Example: Download macro data from FRED
```python
import pandas_datareader.data as web
import datetime as dt

start = dt.datetime(2015, 1, 1)
end = dt.datetime(2025, 1, 1)
# US GDP (quarterly)
gdp = web.DataReader("GDP", "fred", start, end)
print(gdp.tail())
```

This is perfect if you’re building macro-driven strategies or just exploring relationships between economic variables and markets.