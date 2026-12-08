from pathlib import Path
import pandas as pd 
import random
data_folder = Path(__file__).resolve().parent / "data"
predictions = pd.read_csv(data_folder / "predictions.csv", parse_dates=["date"]).sort_values("date")
stocks = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"]
starting_cash = 10_000.00
cash = starting_cash
holdings = {stock: 0 for stock in stocks}
transactions = []
history = []
Threshold = 0.5
Transaction_cost = 0.001
current = None
print(f"Starting cash: ${starting_cash:.2f}")
for date, day in predictions.groupby("date"):
    best_row = day["prob"].idxmax()
    bestProb = day.loc[best_row, "prob"]
    bestStock = day.loc[best_row, "stock"]
    if current is not None:
        held = day.loc[day["stock"]==current, "return_1d"].iloc[0]
        cash *= held + 1
    if bestProb > Threshold:
        if current != bestStock:
            cash -= cash * Transaction_cost
            transactions.append((date, bestStock))
        current = bestStock
        holdings[bestStock] += 1
    else: 
        choice = random.choice(stocks)
        if current != choice:
            cash -= cash * Transaction_cost
            transactions.append((date, choice))
        current = choice
        holdings[choice] += 1
    history.append({"date": date, "stock": current, "cash": cash})
history = pd.DataFrame(history).set_index("date")
print(f"Cash: ${cash:.2f}")
print(f"Holdings: {holdings}")
print(history.tail())
    