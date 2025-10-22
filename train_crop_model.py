import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.preprocessing import LabelEncoder
import joblib



data = pd.read_csv("crop_data.csv")
X = data[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
y = data["label"]



le = LabelEncoder()
y_encoded = le.fit_transform(y)



X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)



models = {
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        use_label_encoder=False,
        random_state=42,
    ),
    "CatBoost": CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        verbose=0,
        random_seed=42,
    ),
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
}



accuracy_results = {}
reports = {}
best_model = None
best_acc = 0

for name, model in models.items():
    print(f"\n🔹 Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracy_results[name] = acc

   
    y_test_labels = le.inverse_transform(y_test)
    y_pred_labels = le.inverse_transform(y_pred)
    reports[name] = classification_report(y_test_labels, y_pred_labels, zero_division=0)

    print(f" {name} Accuracy: {acc*100:.2f}%")

    if acc > best_acc:
        best_acc = acc
        best_model = model


print("\n Detailed Classification Reports:\n")
for name, report in reports.items():
    print(f"---- {name} ----")
    print(report)


plt.figure(figsize=(8, 5))
sns.barplot(x=list(accuracy_results.keys()), y=list(accuracy_results.values()), palette="viridis")
plt.title(" Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
for i, acc in enumerate(accuracy_results.values()):
    plt.text(i, acc + 0.01, f"{acc*100:.2f}%", ha="center", fontsize=10)
plt.tight_layout()
plt.show()


print(f"\n Best Model: {type(best_model).__name__} with Accuracy = {best_acc*100:.2f}%")
y_pred_best = best_model.predict(X_test)
y_pred_best_labels = le.inverse_transform(y_pred_best)
y_test_labels = le.inverse_transform(y_test)

cm = confusion_matrix(y_test_labels, y_pred_best_labels, labels=le.classes_)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f"Confusion Matrix ({type(best_model).__name__})")
plt.xlabel("Predicted Crop")
plt.ylabel("True Crop")
plt.tight_layout()
plt.show()


if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    feat_imp = pd.DataFrame({"Feature": X.columns, "Importance": importances})
    feat_imp = feat_imp.sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(x="Importance", y="Feature", data=feat_imp, palette="mako")
    plt.title(f" Feature Importance ({type(best_model).__name__})")
    plt.tight_layout()
    plt.show()


joblib.dump(best_model, "crop_model.pkl")
joblib.dump(le, "label_encoder.pkl")
print("\n Best model saved as crop_model.pkl and label_encoder.pkl")
