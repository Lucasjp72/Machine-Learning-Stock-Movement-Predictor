from pathlib import Path
import yfinance as yf

data_folder = Path(__file__).resolve().parent / "data"
data_folder.mkdir(exist_ok=True)
stocks = ["AAPL", "MSFT", "GOOGL","AMZN","JPM","SPY"]  
start_date ="2016-01-01"
for stock in stocks: 
    prices =yf.download(stock,start=start_date,interval="1d",auto_adjust=False,actions=True,multi_level_index=False)
    if prices is None or prices.empty: 
        print(f"No data found for {stock}")
        continue
    print(prices.head())
    prices.index.name="date"
    prices.to_csv(data_folder/f"{stock}.csv")
    
    
    
    

