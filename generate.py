"""Generate candidate geometries: noise -> generator -> latent vector -> VAE decoder (Algorithm 1, steps 7-9)."""
import argparse
import os

import keras
import numpy as np
from PIL import Image

from models import decode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gan", default="runs/gan", help="directory with generator.keras")
    p.add_argument("--vae", default="runs/vae", help="directory with decoder.keras")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--out", default="runs/generated")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    keras.utils.set_random_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    generator = keras.models.load_model(os.path.join(a.gan, "generator.keras"))
    decoder = keras.models.load_model(os.path.join(a.vae, "decoder.keras"))

    noise = np.random.default_rng(a.seed).standard_normal((a.n, generator.input_shape[-1])).astype("float32")
    z = np.asarray(generator(noise, training=False))
    images = decode(decoder, z)
    np.savetxt(os.path.join(a.out, "latents.csv"), z, delimiter=",")
    for i, img in enumerate(images, start=1):
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(os.path.join(a.out, f"design_{i:03d}.png"))
    print(f"saved {a.n} designs to {a.out}")


if __name__ == "__main__":
    main()
