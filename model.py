from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score 
from sklearn.svm import SVC

data_folder = Path(__file__).resolve().parent/ "data"
examples = pd.read_csv(data_folder / "training_data.csv", parse_dates = ["date","target_date"],).sort_values("date")
print(examples.columns.tolist())
print(f"Loaded {len(examples):,} Training Examples.")
#results = []

validation_date = pd.Timestamp("2022-01-01")
cutoff_test = pd.Timestamp("2024-01-01")

train = examples[examples["target_date"]< validation_date]
test = examples[examples["date"]>= cutoff_test]
validation = examples[(examples["date"] >= validation_date) & (examples["target_date"] < cutoff_test)]
expandedColumns = ["return_5d", "above_ma20", "Volatility_20d", "relative_volume" , "Relative_return_5d", "marketVolatility", "return_1d", "return_5d_rank", "return_5d_vs_group", "return_30d_rank", "return_10d_rank", "Volatility_5d_group", "Volatility_group"]


x_train = train[expandedColumns]
y_train = train["beats_group"]


x_validation = validation[expandedColumns]
y_validation = validation["beats_group"]

x_test = test[expandedColumns]
y_test = test["beats_group"]

model = RandomForestClassifier(n_estimators=200, min_samples_split=500, random_state=1, n_jobs=-1, max_depth=10)
model.fit(x_train, y_train)
preds = model.predict_proba(x_validation)[:,1]
probabilities = model.predict_proba(x_validation)[:,1]
preds[preds>=.5]=1
preds[preds<.5]=0
preds = pd.Series(preds,index=y_validation.index)
precision = precision_score(y_validation, preds)
#results = pd.DataFrame(results).sort_values("precision", ascending=False)
#print(results.to_string(index=False))  
#combined = pd.concat([test["target"], preds], axis=1)
#combined.plot()
#plt.show()
print(f"Predicted Positive: {preds.sum()}")
print(f"Precision: {precision:.4f}")
print(f" baseline: {y_validation.mean():.4f}")
df = validation[["date", "stock", "return_1d", "beats_group"]].copy()
df["prob"] = probabilities
df.to_csv(data_folder / "predictions.csv", index=False)
