import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    Activation,
    MaxPooling2D,
    Dropout,
    GlobalAveragePooling2D,
    Dense,
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from PIL import Image

gpus = tf.config.list_physical_devices("GPU")
print("GPUs found:", gpus)
if len(gpus) > 0:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

img_size = 128
labels = ["other", "peugeot_206"]
images_dir = os.path.join("..", "images")
model_path = os.path.join("..", "models", "peugeot_206_model.keras")
os.makedirs(os.path.join("..", "models"), exist_ok=True)
os.makedirs(os.path.join("..", "outputs"), exist_ok=True)

x_list = []
y_list = []

for label, folder in enumerate(["other", "peugeot_206"]):
    folder_path = os.path.join(images_dir, folder)
    for name in os.listdir(folder_path):
        if not name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        path = os.path.join(folder_path, name)
        try:
            img = Image.open(path).convert("RGB")
            img = img.resize((img_size, img_size))
            x_list.append(np.array(img))
            y_list.append(label)
        except Exception:
            print("skip:", path)

x = np.array(x_list, dtype="float32") / 255.0
y = np.array(y_list)

print("images:", x.shape)
print("peugeot_206:", np.sum(y == 1))
print("other:", np.sum(y == 0))

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

x_tr, x_val, y_tr, y_val = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

y_tr_cat = to_categorical(y_tr, 2)
y_val_cat = to_categorical(y_val, 2)
y_test_cat = to_categorical(y_test, 2)
number_of_classes = 2

batch_size = 32
datagen = ImageDataGenerator(
    rotation_range=12,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    fill_mode="nearest",
)
train_gen = datagen.flow(x_tr, y_tr_cat, batch_size=batch_size, shuffle=True)
steps_per_epoch = max(1, len(x_tr) // batch_size)

model = Sequential()
model.add(Input(shape=x_tr.shape[1:]))

model.add(Conv2D(32, (3, 3), padding="same"))
model.add(BatchNormalization())
model.add(Activation("relu"))
model.add(Conv2D(32, (3, 3), padding="same"))
model.add(BatchNormalization())
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.2))

model.add(Conv2D(64, (3, 3), padding="same"))
model.add(BatchNormalization())
model.add(Activation("relu"))
model.add(Conv2D(64, (3, 3), padding="same"))
model.add(BatchNormalization())
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(128, (3, 3), padding="same"))
model.add(BatchNormalization())
model.add(Activation("relu"))
model.add(Conv2D(128, (3, 3), padding="same"))
model.add(BatchNormalization())
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.3))

model.add(GlobalAveragePooling2D())
model.add(Dense(128))
model.add(BatchNormalization())
model.add(Activation("relu"))
model.add(Dropout(0.4))

model.add(Dense(number_of_classes))
model.add(Activation("softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer=Adam(learning_rate=0.001),
    metrics=["accuracy"],
)

model.summary()

early_stop = EarlyStopping(
    monitor="val_accuracy",
    mode="max",
    patience=15,
    restore_best_weights=True,
)
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=1e-5,
    verbose=1,
)
checkpoint = ModelCheckpoint(
    model_path,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1,
)

device = "/GPU:0" if len(gpus) > 0 else "/CPU:0"
with tf.device(device):
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=(x_val, y_val_cat),
        epochs=80,
        callbacks=[early_stop, reduce_lr, checkpoint],
    )

pd.DataFrame(history.history).plot()
plt.savefig(os.path.join("..", "outputs", "history.png"))
plt.close()

plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Model Accuracy")
plt.legend(["train", "val"])
plt.savefig(os.path.join("..", "outputs", "accuracy.png"))
plt.close()

model = load_model(model_path)
print("saved best:", model_path)

loss, acc = model.evaluate(x_test, y_test_cat)
print("test loss:", loss)
print("test accuracy:", acc)
print("epochs run:", len(history.history["loss"]))
best_i = int(np.argmax(history.history["val_accuracy"]))
print(
    "best epoch:",
    best_i + 1,
    "train:",
    history.history["accuracy"][best_i],
    "val:",
    history.history["val_accuracy"][best_i],
)

prediction = model.predict(x_test)
y_pred = np.argmax(prediction, axis=1)
y_true = y_test

print(classification_report(y_true, y_pred, target_names=labels))

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
plt.savefig(os.path.join("..", "outputs", "confusion_matrix.png"))
plt.close()

for i in range(min(20, len(x_test))):
    predicted_class = np.argmax(prediction[i])
    print(i, "true:", labels[y_true[i]], "pred:", labels[predicted_class])
