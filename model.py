import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def _ds_conv_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: tuple[int, int] = (3, 3),
    pool_size: tuple[int, int] | None = (2, 2),
    name_prefix: str = "ds_block",
) -> tf.Tensor:
    """
    Depthwise-separable conv block built strictly from TFLite Micro-friendly ops:
    DepthwiseConv2D -> BatchNormalization -> ReLU -> Pointwise Conv2D (1x1)
    -> BatchNormalization -> ReLU -> optional MaxPooling2D.
    """
    x = layers.DepthwiseConv2D(
        kernel_size=kernel_size,
        padding="same",
        use_bias=False,
        name=f"{name_prefix}_dw",
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_dw_bn")(x)
    x = layers.ReLU(name=f"{name_prefix}_dw_relu")(x)

    x = layers.Conv2D(
        filters=filters,
        kernel_size=(1, 1),
        padding="same",
        use_bias=False,
        name=f"{name_prefix}_pw",
    )(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_pw_bn")(x)
    x = layers.ReLU(name=f"{name_prefix}_pw_relu")(x)

    if pool_size is not None:
        x = layers.MaxPooling2D(
            pool_size=pool_size,
            strides=pool_size,
            padding="same",
            name=f"{name_prefix}_pool",
        )(x)

    return x


def build_bird_student_cnn(
    input_shape: tuple[int, int, int] = (40, 94, 1),
    num_classes: int = 4,
    width_multiplier: float = 1.0,
    dropout_rate: float = 0.2,
) -> keras.Model:
    """
    Compact 2D CNN for 3-second log-mel spectrograms (e.g. 40 mel bins x ~94 frames
    at 16 kHz audio, 32 ms hop) on ESP32 / TensorFlow Lite Micro.

    Classes default to 4:
      0: blackbird, 1: blue_tit, 2: robin, 3: noise
    """
    f1 = max(8, int(round(16 * width_multiplier)))
    f2 = max(16, int(round(32 * width_multiplier)))
    f3 = max(24, int(round(48 * width_multiplier)))

    inputs = keras.Input(shape=input_shape, name="mel_spectrogram")

    # Initial standard conv stem to capture low-level time-frequency edges
    x = layers.Conv2D(
        filters=f1,
        kernel_size=(3, 3),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        name="stem_conv",
    )(inputs)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding="same", name="stem_pool")(x)

    # Stacked depthwise-separable blocks to keep parameter count and SRAM low
    x = _ds_conv_block(x, filters=f2, kernel_size=(3, 3), pool_size=(2, 2), name_prefix="block1")
    x = _ds_conv_block(x, filters=f3, kernel_size=(3, 3), pool_size=None, name_prefix="block2")

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="dropout")(x)

    # Output logits/probabilities; during distillation you can also inspect pre-softmax logits
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="bird_student_ds_cnn")


def distillation_loss_fn(
    hard_labels: tf.Tensor,
    student_probs: tf.Tensor,
    teacher_probs: tf.Tensor,
    alpha: float = 0.7,
    temperature: float = 2.0,
) -> tf.Tensor:
    """
    Combines hard-label categorical cross-entropy with temperature-scaled
    KL-divergence against teacher (BirdNET) probability targets.
    """
    eps = 1e-7
    y_true = tf.cast(hard_labels, tf.float32)
    s_prob = tf.clip_by_value(tf.cast(student_probs, tf.float32), eps, 1.0 - eps)
    t_prob = tf.clip_by_value(tf.cast(teacher_probs, tf.float32), eps, 1.0 - eps)

    # Standard cross-entropy on ground-truth/filtered labels
    ce_loss = -tf.reduce_mean(tf.reduce_sum(y_true * tf.math.log(s_prob), axis=-1))

    # Temperature-scaled soft distributions
    t_scaled = tf.pow(t_prob, 1.0 / temperature)
    t_scaled /= tf.reduce_sum(t_scaled, axis=-1, keepdims=True)

    s_scaled = tf.pow(s_prob, 1.0 / temperature)
    s_scaled /= tf.reduce_sum(s_scaled, axis=-1, keepdims=True)

    kl_loss = tf.reduce_mean(
        tf.reduce_sum(t_scaled * (tf.math.log(t_scaled) - tf.math.log(s_scaled)), axis=-1)
    ) * (temperature ** 2)

    return (1.0 - alpha) * ce_loss + alpha * kl_loss


if __name__ == "__main__":
    model = build_bird_student_cnn(
        input_shape=(40, 94, 1),
        num_classes=4,
        width_multiplier=1.0,
    )
    model.summary()
    print(f"Total parameters: {model.count_params():,}")