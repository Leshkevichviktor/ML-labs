import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype
from sklearn.preprocessing import MinMaxScaler

#1
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample_submission = pd.read_csv("sample_submission.csv")

#2
print("TRAIN HEAD:")
print(train.head())
print("\nTEST HEAD:")
print(test.head())
print("\nINFO TRAIN:")
train.info()
print("\nINFO TEST:")
test.info()

# 3.
print("\nПропуски в train до обработки:")
print(train.isnull().sum())
print("\nПропуски в test до обработки:")
print(test.isnull().sum())

train = train.drop(columns=["Name"], errors="ignore")
test = test.drop(columns=["Name"], errors="ignore")

def split_cabin(df):
    df[["CabinDeck", "CabinNum", "CabinSide"]] = df["Cabin"].str.split(
        "/", expand=True
    )
    df["CabinNum"] = pd.to_numeric(df["CabinNum"], errors="coerce")
    return df.drop(columns=["Cabin"])

train = split_cabin(train)
test = split_cabin(test)

# 4. Заполнение пропусков
#    категориальные — модой, числовые — медианой
for col in train.columns:
    if col in ["PassengerId", "Transported"]:
        continue

    if train[col].isnull().any() or test[col].isnull().any():
        if is_numeric_dtype(train[col]) and not is_bool_dtype(train[col]):
            fill_value = train[col].median()
        else:
            fill_value = train[col].mode()[0]

        train[col] = train[col].fillna(fill_value)
        test[col] = test[col].fillna(fill_value)

print("\nПропуски в train после заполнения:")
print(train.isnull().sum())
print("\nПропуски в test после заполнения:")
print(test.isnull().sum())
print("\nВсего пропусков после заполнения:")
print("train:", train.isnull().sum().sum())
print("test:", test.isnull().sum().sum())

# 5. Нормализация числовых данных
#    MinMaxScaler: приводит значения к диапазону [0, 1]
numeric_cols = [
    "Age",
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck",
    "CabinNum",
]
numeric_cols = [c for c in numeric_cols if c in train.columns]

scaler = MinMaxScaler()

train[numeric_cols] = scaler.fit_transform(train[numeric_cols])
test[numeric_cols] = scaler.transform(test[numeric_cols])

print("\nПосле нормализации train:")
print(train[numeric_cols].head())

# 6. Преобразование категориальных данных
#    One-hot encoding + drop_first=True
#    Одинаковый набор колонок для train и test
categorical_cols = [
    "HomePlanet",
    "Destination",
    "CabinDeck",
    "CabinSide",
    "CryoSleep",
    "VIP",
]
categorical_cols = [c for c in categorical_cols if c in train.columns]

y = train["Transported"].astype(int)
X_train = train.drop(columns=["Transported"])
X_test = test.copy()

X_train = pd.get_dummies(
    X_train,
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

X_test = pd.get_dummies(
    X_test,
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

# Выравниваем колонки test по train
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

print("\nРазмер X_train:", X_train.shape)
print("Размер X_test:", X_test.shape)

# Сохранение обработанных данных
X_train.to_csv("processed_train.csv", index=False)
X_test.to_csv("processed_test.csv", index=False)

# Заготовка submission в формате sample_submission
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Transported": False
})
submission.to_csv("submission.csv", index=False)

print("\nФайлы сохранены:")
print("processed_train.csv")
print("processed_test.csv")
print("submission.csv")