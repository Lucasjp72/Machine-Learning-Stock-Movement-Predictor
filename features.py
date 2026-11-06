from pathlib import Path
import pandas as pd

# Locate the folder containing the downloaded stock CSV files.
data_folder = Path(__file__).resolve().parent / "data"

tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "JPM"]
tables = []

for ticker in tickers:
    # Load this stock's data, ordered from oldest to newest.
    df = pd.read_csv(
        data_folder / f"{ticker}.csv",
        parse_dates=["date"],
    ).sort_values("date")

    price = df["Adj Close"]

    # FEATURES: information available at that day's close.

    # Price change over the previous five trading days.
    df["return_5d"] = price.pct_change(5, fill_method=None)

    # Distance above or below the 20-day average price.
    df["above_ma20"] = price / price.rolling(20).mean() - 1

    # How much daily returns fluctuated over the past 20 days.
    daily_return = price.pct_change(fill_method=None)
    df["volatility_20d"] = daily_return.rolling(20).std()

    # TARGET: the future return we want the model to predict.
    # This column must never be used as a model input.
    df["target_5d"] = price.shift(-5) / price - 1

    # Record when that future return becomes known.
    df["target_date"] = df["date"].shift(-5)

    df["ticker"] = ticker

    columns = [
        "date",
        "ticker",
        "return_5d",
        "above_ma20",
        "volatility_20d",
        "target_5d",
        "target_date",
    ]

    # Keep complete training examples for this stock.
    tables.append(df[columns].dropna())

# Combine the stocks into one table.
training_data = (
    pd.concat(tables, ignore_index=True)
    .sort_values(["date", "ticker"])
)

# Save the table for the model-training step.
output_path = data_folder / "training_data.csv"
training_data.to_csv(output_path, index=False)

print(training_data.head(10).to_string(index=False))
print(f"\nSaved {len(training_data):,} training examples.")
print(f"File: {output_path}")