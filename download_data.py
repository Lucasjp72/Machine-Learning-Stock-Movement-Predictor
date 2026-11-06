from pathlib import Path
import yfinance as yf

# Save data inside this project's data folder
data_folder = Path(__file__).resolve().parent / "data"
data_folder.mkdir(exist_ok=True)

# Five example stocks, plus SPY for the benchmark
tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "JPM", "SPY"]

for ticker in tickers:
    prices = yf.download(
        ticker,
        start="2016-01-01",
        interval="1d",
        auto_adjust=False,
        actions=True,
        multi_level_index=False,
        progress=False,
    )

    if prices is None or prices.empty:
        print(f"FAILED: No data received for {ticker}")
        continue

    prices.index.name = "date"
    prices.to_csv(data_folder / f"{ticker}.csv")

    print(f"Saved {ticker}: {len(prices)} rows")