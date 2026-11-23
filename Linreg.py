from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
data_folder = Path(__file__).parent / "data"
examples = pd.read_csv(data_folder / "training_data.csv", parse_dates=["date", "target_date"]).sort_values("date")
results = []
test_date = pd.Timestamp("2024-01-01")
validation_date = pd.Timestamp("2022-01-01")
train = examples[examples["target_date"] < validation_date]
validationperiod = examples[(examples["date"] >= validation_date) & (examples["target_date"] < test_date)]
x_train = train[["return_5d", "above_ma20", "Volatility_20d", "relative_volume"]]
y_train = train["target_5d"]
validation = validationperiod[["return_5d", "above_ma20", "Volatility_20d", "relative_volume"]]
validation_y = validationperiod["target_5d"]
model = LinearRegression()
model.fit(x_train, y_train)
mae = mean_absolute_error(validation_y, model.predict(validation))
print(f"MAE: {mae:.4f} for Linear Regression model on training data.")
results.append({"model": "Linear Regression", "mae": mae})
print(pd.DataFrame(results).to_string(index=False))







