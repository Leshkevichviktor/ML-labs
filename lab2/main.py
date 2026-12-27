import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    LogisticRegression,
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# ============================================================
# Загрузка и простая предобработка данных (Spaceship Titanic)
# ============================================================
df = pd.read_csv("../lab1/train.csv")

df = df.drop(columns=["Name", "PassengerId", "Cabin"], errors="ignore")

# Заполнение пропусков
for col in df.columns:
    if col == "Transported":
        continue
    if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

# One-hot кодирование категориальных признаков
cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and c != "Transported"]
df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

# Bool -> int
for col in df.columns:
    if df[col].dtype == bool:
        df[col] = df[col].astype(int)

# ============================================================
# 1. РЕГРЕССИЯ: предсказываем Age
# ============================================================
print("=" * 60)
print("ЗАДАЧА РЕГРЕССИИ: предсказание Age")
print("=" * 60)

reg_df = df.dropna(subset=["Age"]).copy()
X_reg = reg_df.drop(columns=["Age", "Transported"])
y_reg = reg_df["Age"]

# Разделение 60% / 20% / 20%
X_train_r, X_temp_r, y_train_r, y_temp_r = train_test_split(
    X_reg, y_reg, test_size=0.4, random_state=42
)
X_val_r, X_test_r, y_val_r, y_test_r = train_test_split(
    X_temp_r, y_temp_r, test_size=0.5, random_state=42
)

print(f"Train: {X_train_r.shape}, Val: {X_val_r.shape}, Test: {X_test_r.shape}")

# --- Линейная регрессия ---
linear_model = LinearRegression()
linear_model.fit(X_train_r, y_train_r)

y_pred_train_r = linear_model.predict(X_train_r)
y_pred_val_r = linear_model.predict(X_val_r)
y_pred_test_r = linear_model.predict(X_test_r)

def regression_metrics(y_true, y_pred, name=""):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{name}: MSE={mse:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}")

print("\nЛинейная регрессия:")
regression_metrics(y_train_r, y_pred_train_r, "Train")
regression_metrics(y_val_r, y_pred_val_r, "Val  ")
regression_metrics(y_test_r, y_pred_test_r, "Test ")

# ============================================================
# 2. ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ И ПЕРЕОБУЧЕНИЕ
#    Для наглядности берём 2 числовых признака
# ============================================================
print("\n" + "=" * 60)
print("ПОЛИНОМИАЛЬНАЯ РЕГРЕССИЯ (2 признака)")
print("=" * 60)

poly_cols = ["RoomService", "VRDeck"]
X_poly = reg_df[poly_cols]
y_poly = reg_df["Age"]

Xp_train, Xp_temp, yp_train, yp_temp = train_test_split(
    X_poly, y_poly, test_size=0.4, random_state=42
)
Xp_val, Xp_test, yp_val, yp_test = train_test_split(
    Xp_temp, yp_temp, test_size=0.5, random_state=42
)

for degree in [1, 2, 5, 9]:
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    Xtr_p = poly.fit_transform(Xp_train)
    Xte_p = poly.transform(Xp_test)

    model = LinearRegression()
    model.fit(Xtr_p, yp_train)

    pred_tr = model.predict(Xtr_p)
    pred_te = model.predict(Xte_p)

    mse_tr = mean_squared_error(yp_train, pred_tr)
    mse_te = mean_squared_error(yp_test, pred_te)
    print(f"degree={degree}: Train MSE={mse_tr:.4f}, Test MSE={mse_te:.4f}")

# ============================================================
# 3. РЕГУЛЯРИЗАЦИЯ: Ridge, Lasso, ElasticNet
# ============================================================
print("\n" + "=" * 60)
print("РЕГУЛЯРИЗАЦИЯ ЛИНЕЙНОЙ РЕГРЕССИИ")
print("=" * 60)

models = {
    "Ridge (L2)": Ridge(alpha=1.0),
    "Lasso (L1)": Lasso(alpha=0.1, max_iter=5000),
    "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
}

for name, model in models.items():
    model.fit(X_train_r, y_train_r)
    pred = model.predict(X_test_r)
    mse = mean_squared_error(y_test_r, pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_r, pred)
    print(f"{name}: Test MSE={mse:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}")

# ============================================================
# 4. КЛАССИФИКАЦИЯ: предсказываем Transported
# ============================================================
print("\n" + "=" * 60)
print("ЗАДАЧА КЛАССИФИКАЦИИ: предсказание Transported")
print("=" * 60)

X_cls = df.drop(columns=["Transported", "Age"], errors="ignore")
y_cls = df["Transported"].astype(int)

X_train_c, X_temp_c, y_train_c, y_temp_c = train_test_split(
    X_cls, y_cls, test_size=0.4, random_state=42, stratify=y_cls
)
X_val_c, X_test_c, y_val_c, y_test_c = train_test_split(
    X_temp_c, y_temp_c, test_size=0.5, random_state=42, stratify=y_temp_c
)

print(f"Train: {X_train_c.shape}, Val: {X_val_c.shape}, Test: {X_test_c.shape}")

log_model = LogisticRegression(max_iter=2000)
log_model.fit(X_train_c, y_train_c)

y_pred_c = log_model.predict(X_test_c)
y_prob_c = log_model.predict_proba(X_test_c)[:, 1]

print("\nЛогистическая регрессия на тесте:")
print("Accuracy :", round(accuracy_score(y_test_c, y_pred_c), 4))
print("Precision:", round(precision_score(y_test_c, y_pred_c), 4))
print("Recall   :", round(recall_score(y_test_c, y_pred_c), 4))
print("F1-score :", round(f1_score(y_test_c, y_pred_c), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test_c, y_prob_c), 4))
print("\nConfusion matrix:")
print(confusion_matrix(y_test_c, y_pred_c))
