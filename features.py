from pathlib import Path
import pandas as pd
data_folder = Path(__file__).resolve().parent / "data"
stocks = ["AAPL", "MSFT", "AMZN", "GOOGL", "JPM"]
tables = []
for stock in stocks: 
    prices = pd.read_csv(data_folder / f"{stock}.csv", parse_dates = ["date"],).sort_values("date")
    price = prices["Adj Close"]
    prices["return_5d"]= price.pct_change(5, fill_method=None)
    prices["above_ma20"] = price / price.rolling(20).mean() -1 
    daily_return = price.pct_change(fill_method=None)
    prices["Volatility_20d"] = daily_return.rolling(20).std()
    prices["target_5d"] = price.shift(-5) / price -1 
    prices["target_date"] = prices["date"].shift(-5)
    prices["stock"] = stock
    volume = prices["Volume"]
    average_volume = volume.rolling(20).mean()
    prices["relative_volume"] = volume / average_volume -1 
    columns = [ "date","stock","return_5d","above_ma20","Volatility_20d","relative_volume","target_5d","target_date",]
    clean_rows = prices [columns].dropna()
    tables.append(clean_rows)
Training_data=pd.concat(tables, ignore_index = True,)
Training_data = Training_data.sort_values(["date","stock"])
Training_data.to_csv(data_folder / "training_data.csv", index= False)
print(f"Saved {len(Training_data):,} Training Examples.") 