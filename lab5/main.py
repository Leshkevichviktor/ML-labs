import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_in_path = os.path.join(BASE_DIR, "dataIn.txt")
data_out_path = os.path.join(BASE_DIR, "dataOut.txt")

FORCE_REGENERATE = False  # поставьте True, чтобы перезаписать файлы

if FORCE_REGENERATE or not os.path.exists(data_in_path) or not os.path.exists(data_out_path):
    np.random.seed(42)

    # 100 примеров, 12 бинарных признаков
    X_gen = np.random.randint(0, 2, size=(100, 12))

    # Корректный one-hot: 0 -> [1, 0], 1 -> [0, 1]
    # (в исходном скрипте был randint(0, 2, size=(100, 2)),
    #  что допускало строки [0, 0] и [1, 1])
    y_bin = np.random.randint(0, 2, size=100)
    Y_gen = np.eye(2, dtype=int)[y_bin]

    np.savetxt(data_in_path, X_gen, fmt="%d")
    np.savetxt(data_out_path, Y_gen, fmt="%d")

    print("dataIn.txt и dataOut.txt сгенерированы автоматически.")
else:
    print("dataIn.txt и dataOut.txt уже существуют, используются они.")

# 1 Подготовка данных для обучения модели
X = np.loadtxt(data_in_path, dtype=float)
Y = np.loadtxt(data_out_path, dtype=float)

# Приводим к (N, 12) и (N, 2), если файлы записаны как (12, N) / (2, N)
if X.shape[1] != 12 and X.shape[0] == 12:
    X = X.T
if Y.shape[1] != 2 and Y.shape[0] == 2:
    Y = Y.T

print("\nФорма X:", X.shape)
print("Форма Y:", Y.shape)

# One-hot -> метки классов 0/1
y = np.argmax(Y, axis=1)

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# 2 Создание нейросети:
#    один скрытый слой + функция активации logsig ('logistic')
mlp = MLPClassifier(
    hidden_layer_sizes=(16,),   # один скрытый слой из 16 нейронов
    activation="logistic",      # logsig — логистическая сигмоида
    solver="lbfgs",             # хорошо работает на малых выборках с logistic
    max_iter=1000,
    random_state=42,
)

# 3. Обучение модели
mlp.fit(X_train, y_train)

print("\nОбучение завершено.")
print("Итераций выполнено:", mlp.n_iter_)

# 4 Проверка точности на тестовых примерах
y_train_pred = mlp.predict(X_train)
y_test_pred = mlp.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print("\nТочность на обучающей выборке:", round(train_acc, 4))
print("Точность на тестовой выборке :", round(test_acc, 4))

print("\nConfusion matrix (test):")
print(confusion_matrix(y_test, y_test_pred))

print("\nClassification report (test):")
print(classification_report(y_test, y_test_pred, digits=4))

# 5 Визуализация результатов предсказаний
n_show = min(30, len(y_test))
idx = np.arange(n_show)

# 5.1 Сравнение истинных и предсказанных классов на тесте
plt.figure(figsize=(10, 4))
plt.plot(idx, y_test[:n_show], "o", label="Истинный класс", markersize=8)
plt.plot(idx, y_test_pred[:n_show], "x", label="Предсказанный класс", markersize=10)
plt.yticks([0, 1], ["Оппозиция [0,1]", "Правящая [1,0]"])
plt.xlabel("Номер примера (тест)")
plt.ylabel("Класс")
plt.title("Сравнение истинных и предсказанных классов")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "predictions_comparison.png"), dpi=150)
plt.close()

# 5.2. Вероятности предсказаний для тестовой выборки
proba = mlp.predict_proba(X_test)[:, 1]

plt.figure(figsize=(10, 4))
plt.bar(
    idx,
    proba[:n_show],
    color=["green" if p >= 0.5 else "orange" for p in proba[:n_show]],
)
plt.axhline(0.5, color="red", linestyle="--", label="Порог 0.5")
plt.xlabel("Номер примера (тест)")
plt.ylabel("Вероятность класса 1")
plt.title("Вероятности предсказаний MLP")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "predictions_probabilities.png"), dpi=150)
plt.close()

# 5.3. Кривая обучения
if hasattr(mlp, "loss_curve_") and len(mlp.loss_curve_) > 0:
    plt.figure(figsize=(7, 4))
    plt.plot(mlp.loss_curve_)
    plt.xlabel("Итерация")
    plt.ylabel("Loss")
    plt.title("Кривая обучения MLP")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "loss_curve.png"), dpi=150)
    plt.close()
    print("\nСохранён график loss_curve.png")

print("\nГрафики сохранены в папке lab5:")
print("  predictions_comparison.png")
print("  predictions_probabilities.png")