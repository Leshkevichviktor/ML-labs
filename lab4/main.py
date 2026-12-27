import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

# 1 Датасет с 1 лабы
df = pd.read_csv("../lab1/processed_train.csv")

assert "Transported" in df.columns, \
    "В processed_train.csv нет колонки Transported — перезапустите lab1/main.py"

print("Форма датасета:", df.shape)
print("Колонки:", df.columns.tolist())

X = df.drop(columns=["Transported"])
y = df["Transported"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
# Вспомогательная функция для метрик и вероятностей
def evaluate_model(model, name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(f"\n--- {name} ---")
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(precision_score(y_test, y_pred), 4))
    print("Recall   :", round(recall_score(y_test, y_pred), 4))
    print("F1-score :", round(f1_score(y_test, y_pred), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, y_proba), 4))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    return y_pred, y_proba

# 2 Случайный лес + оценка через OOB
print("\n" + "=" * 60)
print("СЛУЧАЙНЫЙ ЛЕС (RandomForestClassifier)")
print("=" * 60)

rf_model = RandomForestClassifier(
    n_estimators=100,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

print("OOB Accuracy:", round(rf_model.oob_score_, 4))
print("OOB Error (OOBE):", round(1 - rf_model.oob_score_, 4))

# OOB-предсказания для обучающей выборки
# Для классификатора это вероятности классов, а не готовые метки
oob_proba = rf_model.oob_decision_function_
print("Форма oob_decision_function_:", oob_proba.shape)

# Приводим вероятности к меткам классов (argmax)
# Учитываем возможные NaN, если дерево ни разу не оставило объект вне bootstrap
oob_preds = np.argmax(oob_proba, axis=1)

print("Первые 10 OOB-предсказаний:", oob_preds[:10])
print("Accuracy по OOB-предсказаниям:",
      round(accuracy_score(y_train, oob_preds), 4))
rf_pred, rf_proba = evaluate_model(rf_model, "RandomForest на тесте")
#3 AdaBoost и Gradient Boosting
print("\n" + "=" * 60)
print("AdaBoostClassifier")
print("=" * 60)

ada_model = AdaBoostClassifier(
    n_estimators=100,
    random_state=42
)
ada_model.fit(X_train, y_train)
ada_pred, ada_proba = evaluate_model(ada_model, "AdaBoost на тесте")

print("\n" + "=" * 60)
print("GradientBoostingClassifier")
print("=" * 60)

gb_model = GradientBoostingClassifier(
    n_estimators=100,
    random_state=42
)
gb_model.fit(X_train, y_train)
gb_pred, gb_proba = evaluate_model(gb_model, "GradientBoosting на тесте")

# 4 Сравнение и ROC-кривые
print("\n" + "=" * 60)
print("СВОДНОЕ СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 60)

summary = pd.DataFrame({
    "Модель": ["RandomForest", "AdaBoost", "GradientBoosting"],
    "Accuracy": [
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, ada_pred),
        accuracy_score(y_test, gb_pred),
    ],
    "F1": [
        f1_score(y_test, rf_pred),
        f1_score(y_test, ada_pred),
        f1_score(y_test, gb_pred),
    ],
    "ROC-AUC": [
        roc_auc_score(y_test, rf_proba),
        roc_auc_score(y_test, ada_proba),
        roc_auc_score(y_test, gb_proba),
    ],
})
print(summary.to_string(index=False))

# Построение ROC-кривых
plt.figure(figsize=(8, 6))

for name, proba in [
    ("RandomForest", rf_proba),
    ("AdaBoost", ada_proba),
    ("GradientBoosting", gb_proba),
]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC-кривые ансамблевых моделей")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.close()

print("\nГрафик ROC-кривых сохранён в lab4/roc_curves.png")