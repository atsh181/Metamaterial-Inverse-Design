"""Train the VAE on all images in --data and save the encoder and decoder."""
import argparse
import os

import keras

from common import all_paths, load_images
from models import LATENT_DIM, VAE, build_decoder, build_encoder

LEARNING_RATE = 1e-4
CLIPNORM = 1.0
BATCH_SIZE = 32
EPOCHS = 5000


def fit_vae(x, out_dir, epochs=EPOCHS, latent_dim=LATENT_DIM, verbose=2):
    os.makedirs(out_dir, exist_ok=True)
    encoder, decoder = build_encoder(latent_dim), build_decoder(latent_dim)
    vae = VAE(encoder, decoder)
    vae.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE, clipnorm=CLIPNORM))
    vae.fit(x, epochs=epochs, batch_size=BATCH_SIZE, shuffle=True, verbose=verbose,
            callbacks=[keras.callbacks.CSVLogger(os.path.join(out_dir, "history.csv"))])
    encoder.save(os.path.join(out_dir, "encoder.keras"))
    decoder.save(os.path.join(out_dir, "decoder.keras"))
    return encoder, decoder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="runs/vae")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    keras.utils.set_random_seed(a.seed)
    x = load_images(all_paths(a.data))
    print(f"{len(x)} images")
    fit_vae(x, a.out, a.epochs, a.latent_dim)


if __name__ == "__main__":
    main()
