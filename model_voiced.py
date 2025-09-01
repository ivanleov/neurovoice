# класс для обучения модели распознавания голоса
from pathlib import Path
from typing import List, Tuple
import numpy as np
import librosa
import tensorflow as tf

SR = 16000          # частота
DUR = 2.5           # сек фиксируем длину
SAMPLES = int(SR * DUR)
N_MELS = 128
LOW_MELS = 40       # используем только низкие полосы
HOP_LENGTH = 256
MODEL_PATH = Path("voice_model.keras")
CLASSES_PATH = Path("voice_model_classes.txt")

_cache = {"model": None, "classes": None}


def _list_users(train_dir: Path) -> List[str]:
    return sorted([d.name for d in train_dir.iterdir() if d.is_dir()])


def _load_wav(path: Path) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR)
    if len(y) < SAMPLES:
        y = np.pad(y, (0, SAMPLES - len(y)))
    else:
        y = y[:SAMPLES]
    return y


def _extract_low_mels(y: np.ndarray) -> np.ndarray:
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_mels=N_MELS, hop_length=HOP_LENGTH, fmax=8000
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    low = S_db[:LOW_MELS, :]
    low = (low - low.mean()) / (low.std() + 1e-6)
    return low  # (LOW_MELS, T)


def _gather(root: Path, users: List[str]) -> List[Tuple[Path, int]]:
    items = []
    for idx, u in enumerate(users):
        for f in (root / u).glob("*.wav"):
            items.append((f, idx))
    return items


def _build(pairs: List[Tuple[Path, int]]):
    X, y = [], []
    for p, cls in pairs:
        try:
            y_sig = _load_wav(p)
            feat = _extract_low_mels(y_sig)
            X.append(feat)
            y.append(cls)
        except Exception:
            continue
    X = np.array(X)[..., np.newaxis]  # (N, LOW_MELS, T, 1)
    y = tf.keras.utils.to_categorical(y)
    return X, y


def build_model(input_shape, num_classes: int) -> tf.keras.Model:
    inp = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def train_voice_model(train_dir: Path = Path("dataset/train"),
                      val_dir: Path = Path("dataset/val"),
                      epochs: int = 12,
                      batch_size: int = 16):
    users = _list_users(train_dir)
    if not users:
        raise RuntimeError("Нет классов для обучения.")
    tr = _gather(train_dir, users)
    va = _gather(val_dir, users)
    if not tr or not va:
        raise RuntimeError("Недостаточно данных.")
    Xtr, ytr = _build(tr)
    Xva, yva = _build(va)
    model = build_model(Xtr.shape[1:], ytr.shape[1])
    model.fit(
        Xtr, ytr,
        validation_data=(Xva, yva),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
    )
    model.save(MODEL_PATH)
    CLASSES_PATH.write_text("\n".join(users), encoding="utf-8")
    _cache["model"] = model
    _cache["classes"] = users
    return model, users


def load_model_cached():
    if _cache["model"] is not None:
        return _cache["model"], _cache["classes"]
    if MODEL_PATH.exists() and CLASSES_PATH.exists():
        users = CLASSES_PATH.read_text(encoding="utf-8").strip().splitlines()
        model = tf.keras.models.load_model(MODEL_PATH)
        _cache["model"] = model
        _cache["classes"] = users
        return model, users
    return None, None


def predict_user(audio_path: Path):
    model, classes = load_model_cached()
    if model is None:
        return None, None
    y_sig = _load_wav(audio_path)
    feat = _extract_low_mels(y_sig)
    x = feat[np.newaxis, ..., np.newaxis]
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return classes[idx], float(probs[idx])