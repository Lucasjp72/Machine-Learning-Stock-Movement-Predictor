from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
data_folder = Path(__file__).parent / "data"
examples = pd.read_csv(data_folder / "training_data.csv", parse_dates=["date", "target_date"]).sort_values("date")
results = []
test_date = pd.Timestamp("2024-01-01")
validation_date = pd.Timestamp("2022-01-01")
train = examples[examples["target_date"] < validation_date]
validationperiod = examples[(examples["date"] >= validation_date) & (examples["target_date"] < test_date)]

columns = ["return_5d", "above_ma20", "Volatility_20d", "relative_volume","return_1d"]
columns_expanded = ["return_5d", "above_ma20", "Volatility_20d", "relative_volume", "Market_return_5d" , "Relative_return_5d", "marketVolatility"]

x_train = train[columns]
y_train = train["target_5d"]
x_train_expanded = train[columns_expanded]

validation = validationperiod[columns]
validationexpanded = validationperiod[columns_expanded]
validation_y = validationperiod["target_5d"]
model = HistGradientBoostingRegressor(early_stopping=False, random_state=42)
modelexpanded = HistGradientBoostingRegressor(max_leaf_nodes=2, early_stopping=False, random_state=20,max_iter=10)
modelexpanded.fit(x_train_expanded, y_train)
model.fit(x_train, y_train)
mae = mean_absolute_error(validation_y, model.predict(validation))
expanded_mae = mean_absolute_error(validation_y, modelexpanded.predict(validationexpanded))
baseline_mae = mean_absolute_error(validation_y, [y_train.median()] * len(validation_y))
print(f"MAE: {mae:.4f} for HistGradientBoostingRegressor model on training data.")
print(f"Expanded MAE: {expanded_mae:.4f} for HistGradientBoostingRegressor model with expanded features.")
print(f"Baseline MAE: {baseline_mae:.4f}")
results.append({"model": "HistGradientBoostingRegressor", "mae": mae})
results.append({"model": "HistGradientBoostingRegressor (Expanded)", "mae": expanded_mae})
print(pd.DataFrame(results).to_string(index=False))
predict = model.predict(x_train)
predictMAE = mean_absolute_error(y_train, predict)
print(f"MAE: {predictMAE:.4f} for HistGradientBoostingRegressor model on training data predictions.")





