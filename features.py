from pathlib import Path
import pandas as pd
data_folder = Path(__file__).resolve().parent / "data"
stocks = ["AAPL", "MSFT", "AMZN", "GOOGL", "JPM"]
tables = []
marketData = pd.read_csv(data_folder / "SPY.csv", parse_dates = ["date"],).sort_values("date")
MarketPrice = marketData["Adj Close"]
marketData["Market_return_5d"] = MarketPrice.pct_change(5, fill_method=None)

marketData["marketVolatility"] = MarketPrice.pct_change(fill_method=None).rolling(20).std()
marketFeatures = marketData[["date","Market_return_5d","marketVolatility"]]




for stock in stocks: 
    prices = pd.read_csv(data_folder / f"{stock}.csv", parse_dates = ["date"],).sort_values("date")
    prices = pd.merge(prices, marketFeatures, on="date", how="left")
    price = prices["Adj Close"]
    prices["return_5d"]= price.pct_change(5, fill_method=None)
    prices["return_30d"] = price.pct_change(30, fill_method=None)
    prices["return_10d"] = price.pct_change(10, fill_method=None)
    prices["Relative_return_5d"] = prices["return_5d"] - prices["Market_return_5d"]
    prices["above_ma20"] = price / price.rolling(20).mean() -1 
    daily_return = price.pct_change(fill_method=None)
    prices["Volatility_20d"] = daily_return.rolling(20).std()
    prices["Volatility_5d"] = daily_return.rolling(5).std()
    prices["target_date"] = prices["date"].shift(-1)
    prices["tomorrow_price"] = price.shift(-1)
    prices["next_return"] = prices["tomorrow_price"] / price - 1
    prices["target"]= (prices["tomorrow_price"] > price).astype(int)
    prices["return_1d"] = price.pct_change(1, fill_method=None)
    prices["stock"] = stock
    volume = prices["Volume"]
    average_volume = volume.rolling(20).mean()
    prices["relative_volume"] = volume / average_volume -1 
    columns = [ "date","stock","return_5d","above_ma20","Volatility_20d","relative_volume","target_date","Market_return_5d" , 
               "Relative_return_5d", "marketVolatility","return_1d", "target", "tomorrow_price", "next_return","return_30d", "return_10d", "Volatility_5d"]
    clean_rows = prices [columns].dropna()
    tables.append(clean_rows)
Training_data=pd.concat(tables, ignore_index = True,)
day = Training_data.groupby("date")
Training_data["group_avg_return"] = day["next_return"].transform("mean")
Training_data["beats_group"] = (Training_data["next_return"] > Training_data["group_avg_return"]).astype(int)
Training_data["return_5d_rank"] = day["return_5d"].rank(pct=True)
Training_data["return_5d_vs_group"] = Training_data["return_5d"] - day["return_5d"].transform("mean")
Training_data["return_30d_rank"] = day["return_30d"].rank(pct=True)
Training_data["return_10d_rank"] = day["return_10d"].rank(pct=True)
Training_data["return_30d_vs_group"] = Training_data["return_30d"] - day["return_30d"].transform("mean")
Training_data["return_10d_vs_group"] = Training_data["return_10d"] - day["return_10d"].transform("mean")
Training_data["Volatility_group"]= Training_data["Volatility_20d"] - day["Volatility_20d"].transform("mean")
Training_data["Volatility_5d_group"]= Training_data["Volatility_5d"] - day["Volatility_5d"].transform("mean")
Training_data = Training_data.sort_values(["date","stock"])
Training_data.to_csv(data_folder / "training_data.csv", index= False)
print(f"Saved {len(Training_data):,} Training Examples.") 