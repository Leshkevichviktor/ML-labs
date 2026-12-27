import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

# 1Датасет из первой лабы

df = pd.read_csv("../lab1/processed_train.csv")

assert "Transported" in df.columns, \
    "В processed_train.csv нет колонки Transported — перезапустите lab1/main.py"

print("Форма датасета:", df.shape)
print("Колонки:", df.columns.tolist())


# 2. РЕГРЕССИЯ: предсказываем непрерывный признак Age
# Модель — дерево решений (DecisionTreeRegressor)
print("\n" + "=" * 60)
print("ЗАДАЧА РЕГРЕССИИ: предсказание Age")
print("=" * 60)

X_reg = df.drop(columns=["Age", "Transported"])
y_reg = df["Age"]

X_train_r, X_temp_r, y_train_r, y_temp_r = train_test_split(
    X_reg, y_reg, test_size=0.4, random_state=42
)
X_val_r, X_test_r, y_val_r, y_test_r = train_test_split(
    X_temp_r, y_temp_r, test_size=0.5, random_state=42
)

def regression_metrics(y_true, y_pred, name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{name}: MSE={mse:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}")

for depth in [3, 5, 10, None]:
    reg_model = DecisionTreeRegressor(max_depth=depth, random_state=42)
    reg_model.fit(X_train_r, y_train_r)

    print(f"\nDecisionTreeRegressor, max_depth={depth}")
    regression_metrics(y_train_r, reg_model.predict(X_train_r), "  Train")
    regression_metrics(y_val_r, reg_model.predict(X_val_r), "  Val  ")
    regression_metrics(y_test_r, reg_model.predict(X_test_r), "  Test ")

# 3 КЛАССИФИКАЦИЯ: предсказываем Transported
# Оценка с помощью ROC-кривой
print("\n" + "=" * 60)
print("ЗАДАЧА КЛАССИФИКАЦИИ: предсказание Transported")
print("=" * 60)

X_cls = df.drop(columns=["Transported"])
y_cls = df["Transported"].astype(int)

X_train_c, X_temp_c, y_train_c, y_temp_c = train_test_split(
    X_cls, y_cls, test_size=0.4, random_state=42, stratify=y_cls
)
X_val_c, X_test_c, y_val_c, y_test_c = train_test_split(
    X_temp_c, y_temp_c, test_size=0.5, random_state=42, stratify=y_temp_c
)

# Дерево без ограничений — склонно к переобучению
dt_full = DecisionTreeClassifier(random_state=42)
dt_full.fit(X_train_c, y_train_c)

# Дерево с ограничениями (pre-pruning)
dt_pruned = DecisionTreeClassifier(
    max_depth=5,
    max_leaf_nodes=20,
    min_samples_leaf=10,
    random_state=42
)
dt_pruned.fit(X_train_c, y_train_c)

for name, model in [("Без ограничений", dt_full), ("С ограничениями", dt_pruned)]:
    print(f"\n{name}: depth={model.get_depth()}, leaves={model.get_n_leaves()}")
    print("  Train accuracy:", round(accuracy_score(y_train_c, model.predict(X_train_c)), 4))
    print("  Val   accuracy:", round(accuracy_score(y_val_c, model.predict(X_val_c)), 4))
    print("  Test  accuracy:", round(accuracy_score(y_test_c, model.predict(X_test_c)), 4))

# Метрики лучшего (ограниченного) дерева на тесте
y_pred = dt_pruned.predict(X_test_c)
y_proba = dt_pruned.predict_proba(X_test_c)[:, 1]

print("\nМетрики DecisionTreeClassifier (с ограничениями) на тесте:")
print("Accuracy :", round(accuracy_score(y_test_c, y_pred), 4))
print("Precision:", round(precision_score(y_test_c, y_pred), 4))
print("Recall   :", round(recall_score(y_test_c, y_pred), 4))
print("F1-score :", round(f1_score(y_test_c, y_pred), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test_c, y_proba), 4))
print("Confusion matrix:\n", confusion_matrix(y_test_c, y_pred))

print("\nКлассы модели:", dt_pruned.classes_)
print("Пример вероятностей predict_proba:", y_proba[:5])

# ROC-кривая
fpr, tpr, thresholds = roc_curve(y_test_c, y_proba)
roc_auc = roc_auc_score(y_test_c, y_proba)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Случайный классификатор")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC-кривая DecisionTreeClassifier")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()

print("\nROC-кривая сохранена в lab3/roc_curve.png")