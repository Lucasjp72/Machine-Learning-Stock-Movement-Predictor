from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import mean_absolute_error 
data_folder = Path(__file__).resolve().parent/ "data"
examples = pd.read_csv(data_folder / "training_data.csv", parse_dates = ["date","target_date"],).sort_values("date")
print(examples.columns.tolist())
print(f"Loaded {len(examples):,} Training Examples.")
results = []

validation_date = pd.Timestamp("2022-01-01")
cutoff_test = pd.Timestamp("2024-01-01")

train = examples[examples["target_date"]< validation_date]
test = examples[examples["date"]>= cutoff_test]
validation = examples[(examples["date"] >= validation_date) & (examples["target_date"] < cutoff_test)]

x_train = train[["return_5d","above_ma20","Volatility_20d","relative_volume"]]
y_train = train["target_5d"]

x_validation = validation[["return_5d","above_ma20","Volatility_20d","relative_volume"]]
y_validation = validation["target_5d"]

x_test = test[["return_5d","above_ma20","Volatility_20d","relative_volume"]]
y_test = test["target_5d"]

param_grid ={
    "n_estimators": [100, 200, 700],
    "max_depth": [None, 8, 10],
    "min_samples_leaf": [5, 20, 30]
}
for settings in ParameterGrid(param_grid):
    model = RandomForestRegressor(**settings, random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_validation)
    mae = mean_absolute_error(y_validation, y_pred)
    results.append({"settings": settings, "mae": mae})
    print(f"MAE: {mae:.4f} for settings: {settings}")
results = pd.DataFrame(results).sort_values("mae")
print(results.to_string(index=False))  
