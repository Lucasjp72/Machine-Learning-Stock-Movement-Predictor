from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import precision_score 
import matplotlib.pyplot as plt
from sklearn.svm import SVC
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
expandedColumns = ["return_5d", "above_ma20", "Volatility_20d", "relative_volume" , "Relative_return_5d", "marketVolatility", "return_1d", "return_5d_rank","return_5d_vs_group", "beats_group"]


x_train = train[expandedColumns]
y_train = train["beats_group"]


x_validation = validation[expandedColumns]
y_validation = validation["beats_group"]"]

x_test = test[expandedColumns]
y_test = test["beats_group"]

#param_grid ={
  #  "n_estimators": [100, 200, 700],
  #  "max_depth": [None, 8, 10],
    #"min_samples_leaf": [5, 20, 30], 
    #"min_samples_split": [2, 50]
#}

#for settings in ParameterGrid(param_grid):
model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=1, n_jobs=-1)
model.fit(x_train, y_train)
y_pred = model.predict_proba(x_validation)[:,1]
preds = y_pred
preds[preds>=.6]=1
preds[preds<.6]=0
preds = pd.Series(y_pred,index=y_validation.index)
precision = precision_score(y_validation, y_pred.round())
#results.append({"settings": settings, "precision": precision})
#print(f"Precision: {precision:.4f} for settings: {settings}")
results = pd.DataFrame(results).sort_values("precision", ascending=False)
print(results.to_string(index=False))  
combined = pd.concat([test["beats_group"], y_pred], axis=1)
#combined.plot()
#plt.show()
print(f"Precision: {precision:.4f}")
print(f"Predicted Positive: {preds.sum()}")
print(f"Baseline: {y_validation.mean()}")