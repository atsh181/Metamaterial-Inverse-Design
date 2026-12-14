"""Train the latent-space GAN on the VAE-encoded dataset (Sec. II-D, II-I)."""
import argparse
import os

import keras
import numpy as np

from common import all_paths, load_images
from models import LatentGAN, build_discriminator, build_generator, encode

LEARNING_RATE = 1e-3
BATCH_SIZE = 1
EPOCHS = 100


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--vae", default="runs/vae", help="directory with encoder.keras")
    p.add_argument("--out", default="runs/gan")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    keras.utils.set_random_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    encoder = keras.models.load_model(os.path.join(a.vae, "encoder.keras"))
    z = encode(encoder, load_images(all_paths(a.data))).astype("float32")
    np.save(os.path.join(a.out, "latents.npy"), z)
    print(f"{len(z)} latent vectors of dimension {z.shape[1]}")

    gan = LatentGAN(build_generator(latent_dim=z.shape[1]), build_discriminator(latent_dim=z.shape[1]))
    gan.compile(d_optimizer=keras.optimizers.Adam(LEARNING_RATE),
                g_optimizer=keras.optimizers.Adam(LEARNING_RATE))
    gan.fit(z, epochs=a.epochs, batch_size=BATCH_SIZE, shuffle=True, verbose=2,
            callbacks=[keras.callbacks.CSVLogger(os.path.join(a.out, "history.csv"))])
    gan.generator.save(os.path.join(a.out, "generator.keras"))


if __name__ == "__main__":
    main()
