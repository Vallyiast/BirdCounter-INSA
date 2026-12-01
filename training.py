import os
import json
import numpy as np
import librosa
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import GroupShuffleSplit

from student_model import build_bird_student_cnn, distillation_loss_fn

# Paths and audio/spectrogram settings (must match ESP32 feature extraction later)
DATASET_DIR = "distilled_dataset"
MANIFEST_PATH = os.path.join(DATASET_DIR, "manifest.json")
CHECKPOINT_PATH = "best_student_model.keras"

CLASSES = ["blackbird", "blue_tit", "robin", "noise"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

SR = 16000
WIN_SEC = 3.0
N_FFT = 512
HOP_LENGTH = 512      # ~48,000 samples / 512 -> ~94 frames for 3.0s at 16 kHz
N_MELS = 40
FMIN = 300.0          # Focus above low-frequency rumble/wind; bird songs sit higher
FMAX = 8000.0

BATCH_SIZE = 32
EPOCHS = 35
LEARNING_RATE = 1e-3
ALPHA = 0.7           # Weight on BirdNET soft targets (1 - ALPHA on hard labels)
TEMPERATURE = 2.0


def audio_to_log_mel(wav_path: str) -> np.ndarray:
    """Load 3s audio at 16 kHz and return normalized log-mel spectrogram of shape (40, 94, 1)."""
    y, _ = librosa.load(wav_path, sr=SR, mono=True)
    target_len = int(SR * WIN_SEC)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Normalize per spectrogram to zero mean, unit variance
    mean = np.mean(log_mel)
    std = np.std(log_mel) + 1e-6
    norm_mel = ((log_mel - mean) / std).astype(np.float32)
    return norm_mel[..., np.newaxis]


def build_teacher_vector(entry: dict, hard_idx: int) -> np.ndarray:
    """Build a 4-element teacher probability distribution aligned with CLASSES."""
    soft = entry.get("soft_targets") or {}
    vec = np.zeros(len(CLASSES), dtype=np.float32)

    if entry["label"] == "noise":
        noise_score = float(soft.get("noise", 0.9))
        vec[CLASS_TO_IDX["noise"]] = np.clip(noise_score, 0.0, 1.0)
        rem = max(0.0, 1.0 - vec[CLASS_TO_IDX["noise"]])
        for c in ["blackbird", "blue_tit", "robin"]:
            vec[CLASS_TO_IDX[c]] = rem / 3.0
    else:
        for c in ["blackbird", "blue_tit", "robin"]:
            vec[CLASS_TO_IDX[c]] = float(soft.get(c, 0.0))
        # Assign remaining mass to noise or hard label if soft scores are sparse
        total = float(np.sum(vec))
        if total <= 1e-6:
            vec[hard_idx] = 1.0
        elif total < 1.0:
            vec[CLASS_TO_IDX["noise"]] = max(0.0, 1.0 - total)

    s = float(np.sum(vec))
    return vec / s if s > 0 else np.eye(len(CLASSES), dtype=np.float32)[hard_idx]


def load_dataset(manifest_path: str):
    with open(manifest_path, "r") as f:
        records = json.load(f)

    valid = [r for r in records if r.get("label") in CLASS_TO_IDX]
    if not valid:
        raise RuntimeError(f"No valid records found in {manifest_path}")

    X, y_hard, y_soft, groups = [], [], [], []
    for r in valid:
        full_wav = os.path.join(DATASET_DIR, r["file"])
        if not os.path.exists(full_wav):
            continue
        idx = CLASS_TO_IDX[r["label"]]
        X.append(audio_to_log_mel(full_wav))
        y_hard.append(keras.utils.to_categorical(idx, num_classes=len(CLASSES)))
        y_soft.append(build_teacher_vector(r, idx))
        groups.append(r.get("source_file", r["file"]))

    return (
        np.stack(X).astype(np.float32),
        np.stack(y_hard).astype(np.float32),
        np.stack(y_soft).astype(np.float32),
        np.array(groups),
    )


def make_tf_dataset(X, y_hard, y_soft, batch_size: int, shuffle: bool):
    ds = tf.data.Dataset.from_tensor_slices((X, (y_hard, y_soft)))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main():
    X, y_hard, y_soft, groups = load_dataset(MANIFEST_PATH)
    print(f"Loaded {len(X)} clips | Input shape: {X.shape[1:]}")

    # Split 1: hold out 15% of recordings for final test
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    trainval_idx, test_idx = next(gss_test.split(X, y_hard, groups=groups))

    # Split 2: split remaining into ~85% train / ~15% validation (grouped by source_file)
    val_ratio = 0.15 / 0.85
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=42)
    tr_rel, va_rel = next(
        gss_val.split(X[trainval_idx], y_hard[trainval_idx], groups=groups[trainval_idx])
    )
    train_idx = trainval_idx[tr_rel]
    val_idx = trainval_idx[va_rel]

    train_ds = make_tf_dataset(X[train_idx], y_hard[train_idx], y_soft[train_idx], BATCH_SIZE, shuffle=True)
    val_ds = make_tf_dataset(X[val_idx], y_hard[val_idx], y_soft[val_idx], BATCH_SIZE, shuffle=False)

    student = build_bird_student_cnn(
        input_shape=X.shape[1:],
        num_classes=len(CLASSES),
        width_multiplier=1.0,
        dropout_rate=0.2,
    )
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    @tf.function
    def train_step(x_batch, y_hard_batch, y_soft_batch):
        with tf.GradientTape() as tape:
            preds = student(x_batch, training=True)
            loss = distillation_loss_fn(
                hard_labels=y_hard_batch,
                student_probs=preds,
                teacher_probs=y_soft_batch,
                alpha=ALPHA,
                temperature=TEMPERATURE,
            )
        grads = tape.gradient(loss, student.trainable_variables)
        optimizer.apply_gradients(zip(grads, student.trainable_variables))
        acc = tf.reduce_mean(
            tf.cast(tf.equal(tf.argmax(preds, axis=-1), tf.argmax(y_hard_batch, axis=-1)), tf.float32)
        )
        return loss, acc

    @tf.function
    def val_step(x_batch, y_hard_batch, y_soft_batch):
        preds = student(x_batch, training=False)
        loss = distillation_loss_fn(
            hard_labels=y_hard_batch,
            student_probs=preds,
            teacher_probs=y_soft_batch,
            alpha=ALPHA,
            temperature=TEMPERATURE,
        )
        acc = tf.reduce_mean(
            tf.cast(tf.equal(tf.argmax(preds, axis=-1), tf.argmax(y_hard_batch, axis=-1)), tf.float32)
        )
        return loss, acc

    best_val_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        tr_losses, tr_accs = [], []
        for x_b, (yh_b, ys_b) in train_ds:
            l, a = train_step(x_b, yh_b, ys_b)
            tr_losses.append(l.numpy())
            tr_accs.append(a.numpy())

        va_losses, va_accs = [], []
        for x_b, (yh_b, ys_b) in val_ds:
            l, a = val_step(x_b, yh_b, ys_b)
            va_losses.append(l.numpy())
            va_accs.append(a.numpy())

        tr_loss, tr_acc = float(np.mean(tr_losses)), float(np.mean(tr_accs))
        va_loss, va_acc = float(np.mean(va_losses)), float(np.mean(va_accs))

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} | "
            f"train_loss: {tr_loss:.4f} acc: {tr_acc:.3f} | "
            f"val_loss: {va_loss:.4f} acc: {va_acc:.3f}"
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            student.save(CHECKPOINT_PATH)

    # Evaluate best checkpoint on held-out test set
    best_model = keras.models.load_model(CHECKPOINT_PATH, compile=False)
    test_preds = best_model.predict(X[test_idx], batch_size=BATCH_SIZE, verbose=0)
    test_acc = np.mean(np.argmax(test_preds, axis=-1) == np.argmax(y_hard[test_idx], axis=-1))
    print(f"Held-out test accuracy ({len(test_idx)} clips): {test_acc:.3f}")
    print(f"Saved best model to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()