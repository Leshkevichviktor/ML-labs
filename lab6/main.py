import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models

# НАСТРОЙКИ
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TEST_IMAGE = os.path.join(BASE_DIR, "my_hand.jpg")

IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 10
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


# 1 Загрузка train / validation / test

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR   = os.path.join(DATASET_DIR, "validation")
TEST_DIR  = os.path.join(DATASET_DIR, "test")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)

print("Классы train:", class_names)
print("Классы val  :", val_ds.class_names)
print("Классы test :", test_ds.class_names)

assert val_ds.class_names == class_names, "Классы val не совпадают с train"
assert test_ds.class_names == class_names, "Классы test не совпадают с train"

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)
test_ds  = test_ds.cache().prefetch(AUTOTUNE)


# Аугментация данных (используется в improved CNN и MobileNetV2)

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.15),
], name="augmentation")

# 2. Базовая CNN
def build_basic_cnn():
    model = models.Sequential([
        layers.Rescaling(1.0 / 255, input_shape=(64, 64, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="basic_cnn")
    return model

# 3 Улучшенная CNN (Доп. задание 1 + аугментация)
def build_improved_cnn():
    model = models.Sequential([
        layers.Input(shape=(64, 64, 3)),
        data_augmentation,
        layers.Rescaling(1.0 / 255),

        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.3),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="improved_cnn")
    return model

# 4 MobileNetV2 transfer learning (Доп. задание 3)
def build_mobilenet():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(64, 64, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = layers.Input(shape=(64, 64, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="mobilenetv2_transfer")
    return model

# 5 Обучение и оценка на тестовой выборке
def train_and_evaluate(model, name):
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(f"\n=== Обучение {name} ===")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        verbose=1,
    )

    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"{name}: test_loss={loss:.4f}, test_accuracy={acc * 100:.2f}%")
    return history, acc

basic_model = build_basic_cnn()
hist_basic, acc_basic = train_and_evaluate(basic_model, "Basic CNN")

improved_model = build_improved_cnn()
hist_improved, acc_improved = train_and_evaluate(improved_model, "Improved CNN")

mobilenet_model = build_mobilenet()
hist_mobilenet, acc_mobilenet = train_and_evaluate(mobilenet_model, "MobileNetV2")

# 6 Графики обучения
def plot_history(histories):
    plt.figure(figsize=(10, 5))

    for name, hist in histories.items():
        plt.plot(hist.history["accuracy"], label=f"{name} train")
        plt.plot(hist.history["val_accuracy"], linestyle="--", label=f"{name} val")

    plt.xlabel("Эпоха")
    plt.ylabel("Accuracy")
    plt.title("Сравнение моделей")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "training_comparison.png"), dpi=150)
    plt.close()

plot_history({
    "Basic CNN": hist_basic,
    "Improved CNN": hist_improved,
    "MobileNetV2": hist_mobilenet,
})

# 7 Предсказание для фотографии руки
best_model = improved_model  # можно заменить на mobilenet_model после сравнения

def predict_image(path):
    if not os.path.exists(path):
        print(f"\nФайл {path} не найден.")
        print("Положите фотографию своей руки в lab6/my_hand.jpg и перезапустите.")
        return

    img = tf.keras.utils.load_img(path, target_size=IMG_SIZE)
    arr = tf.keras.utils.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)

    pred = best_model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(pred))
    print(f"\nПредсказанный класс для {os.path.basename(path)}: {class_names[idx]}")
    print("Вероятности:")
    for cls, p in zip(class_names, pred):
        print(f"  {cls}: {p:.4f}")

predict_image(TEST_IMAGE)

print("\nГотово. График сохранён: training_comparison.png")