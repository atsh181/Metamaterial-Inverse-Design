import numpy as np
import tensorflow as tf
import keras
from keras import layers, ops

from common import CHANNELS, IMG_SIZE

LATENT_DIM = 4
NOISE_DIM = 3
VAE_DROPOUT = 0.15
D_DROPOUT = 0.3


def build_encoder(latent_dim=LATENT_DIM, dropout=VAE_DROPOUT):
    x_in = keras.Input((IMG_SIZE, IMG_SIZE, CHANNELS), name="image")
    x = x_in
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, strides=2, padding="same", activation="relu")(x)
        x = layers.SpatialDropout2D(dropout)(x)
        x = layers.LayerNormalization()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    return keras.Model(x_in, [z_mean, z_log_var], name="encoder")


def build_decoder(latent_dim=LATENT_DIM, dropout=VAE_DROPOUT):
    s = IMG_SIZE // 8
    z_in = keras.Input((latent_dim,), name="z")
    y = layers.Dense(s * s * 128, activation="relu")(z_in)
    y = layers.Dropout(dropout)(y)
    y = layers.Reshape((s, s, 128))(y)
    for filters in (128, 64, 32):
        y = layers.Conv2DTranspose(filters, 3, strides=2, padding="same", activation="relu")(y)
        y = layers.SpatialDropout2D(dropout)(y)
        y = layers.LayerNormalization()(y)
    logits = layers.Conv2D(CHANNELS, 3, padding="same", name="logits")(y)
    return keras.Model(z_in, logits, name="decoder")


class VAE(keras.Model):
    """Loss (4)-(5): per-image summed BCE on decoder logits + KL, beta = 1."""

    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.trackers = {k: keras.metrics.Mean(name=k) for k in ("loss", "recon", "kl")}

    @property
    def metrics(self):
        return list(self.trackers.values())

    def train_step(self, x):
        with tf.GradientTape() as tape:
            mu, log_var = self.encoder(x, training=True)
            log_var = ops.clip(log_var, -10.0, 10.0)
            z = mu + ops.exp(0.5 * log_var) * keras.random.normal(ops.shape(mu))
            logits = self.decoder(z, training=True)
            bce = ops.maximum(logits, 0) - logits * x + ops.log1p(ops.exp(-ops.abs(logits)))
            recon = ops.mean(ops.sum(bce, axis=(1, 2, 3)))
            kl = -0.5 * ops.mean(ops.sum(1.0 + log_var - ops.square(mu) - ops.exp(log_var), axis=1))
            loss = recon + kl
        self.optimizer.apply(tape.gradient(loss, self.trainable_weights), self.trainable_weights)
        for k, v in zip(("loss", "recon", "kl"), (loss, recon, kl)):
            self.trackers[k].update_state(v)
        return {k: m.result() for k, m in self.trackers.items()}


def encode(encoder, x, batch_size=32):
    return np.concatenate([np.asarray(encoder(x[i:i + batch_size], training=False)[0])
                           for i in range(0, len(x), batch_size)])


def decode(decoder, z, training=False, batch_size=32):
    return np.concatenate([np.asarray(ops.sigmoid(decoder(z[i:i + batch_size], training=training)))
                           for i in range(0, len(z), batch_size)])


def mc_dropout(encoder, decoder, x, passes=30):
    """Mean reconstruction and voxel-wise epistemic variance; dropout active in the decoder."""
    mu = encode(encoder, x)
    preds = np.stack([decode(decoder, mu, training=True) for _ in range(passes)])
    return preds.mean(axis=0), preds.var(axis=0)


def build_generator(noise_dim=NOISE_DIM, latent_dim=LATENT_DIM):
    return keras.Sequential([
        keras.Input((noise_dim,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(latent_dim),
    ], name="generator")


def build_discriminator(latent_dim=LATENT_DIM, dropout=D_DROPOUT):
    return keras.Sequential([
        keras.Input((latent_dim,)),
        layers.Dense(256, activation="relu"), layers.Dropout(dropout),
        layers.Dense(128, activation="relu"), layers.Dropout(dropout),
        layers.Dense(64, activation="relu"), layers.Dropout(dropout),
        layers.Dense(1, activation="sigmoid"),
    ], name="discriminator")


class LatentGAN(keras.Model):
    """Losses (7)-(8) with binary cross-entropy."""

    def __init__(self, generator, discriminator, noise_dim=NOISE_DIM, **kwargs):
        super().__init__(**kwargs)
        self.generator = generator
        self.discriminator = discriminator
        self.noise_dim = noise_dim
        self.bce = keras.losses.BinaryCrossentropy()
        self.d_tracker = keras.metrics.Mean(name="loss_D")
        self.g_tracker = keras.metrics.Mean(name="loss_G")

    @property
    def metrics(self):
        return [self.d_tracker, self.g_tracker]

    def compile(self, d_optimizer, g_optimizer):
        super().compile()
        self.d_optimizer = d_optimizer
        self.g_optimizer = g_optimizer

    def train_step(self, z_real):
        n = ops.shape(z_real)[0]
        with tf.GradientTape() as tape:
            z_fake = self.generator(keras.random.normal((n, self.noise_dim)), training=True)
            p = self.discriminator(ops.concatenate([z_real, z_fake]), training=True)
            target = ops.concatenate([ops.ones((n, 1)), ops.zeros((n, 1))])
            loss_d = self.bce(target, p)
        w = self.discriminator.trainable_weights
        self.d_optimizer.apply(tape.gradient(loss_d, w), w)

        with tf.GradientTape() as tape:
            z_fake = self.generator(keras.random.normal((n, self.noise_dim)), training=True)
            loss_g = self.bce(ops.ones((n, 1)), self.discriminator(z_fake, training=True))
        w = self.generator.trainable_weights
        self.g_optimizer.apply(tape.gradient(loss_g, w), w)

        self.d_tracker.update_state(loss_d)
        self.g_tracker.update_state(loss_g)
        return {"loss_D": self.d_tracker.result(), "loss_G": self.g_tracker.result()}
