"""Build (do not train) a small CNN for EuroSAT RGB and print its summary.

Run from the repo root:  python build_model.py
EuroSAT RGB tiles: 64x64 pixels, 3 channels (R, G, B), 10 classes.
"""
import keras
from keras import layers

INPUT_SHAPE = (64, 64, 3)   # height, width, channels
N_CLASSES = 10

model = keras.Sequential([
    keras.Input(shape=INPUT_SHAPE),
    layers.Rescaling(1 / 255),                                   # 0-255 -> 0-1
    layers.Conv2D(32, 3, padding="same", activation="relu"),     # block 1
    layers.MaxPooling2D(),                                       # 64 -> 32
    layers.Conv2D(64, 3, padding="same", activation="relu"),     # block 2
    layers.MaxPooling2D(),                                       # 32 -> 16
    layers.Conv2D(128, 3, padding="same", activation="relu"),    # block 3
    layers.MaxPooling2D(),                                       # 16 -> 8
    layers.Flatten(),                                            # 8 x 8 x 128 = 8192
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(N_CLASSES, activation="softmax"),
], name="eurosat_small_cnn")

model.summary()
