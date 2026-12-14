"""Convert a generated geometry image to a DXF pixel outline for import into CST."""
import argparse

import ezdxf
import numpy as np
from PIL import Image


def image_to_dxf(image_path, out_path, period, threshold=128):
    gray = np.asarray(Image.open(image_path).convert("L"))
    h, w = gray.shape
    px = period / w
    doc = ezdxf.new(dxfversion="R2010")
    msp = doc.modelspace()
    for row, col in zip(*np.nonzero(gray < threshold)):
        x0, y0 = col * px, (h - 1 - row) * px
        msp.add_lwpolyline([(x0, y0), (x0 + px, y0), (x0 + px, y0 + px), (x0, y0 + px)], close=True)
    doc.saveas(out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("out")
    p.add_argument("--period", type=float, required=True, help="unit-cell period in the CST length unit")
    p.add_argument("--threshold", type=int, default=128, help="pixels darker than this are exported")
    a = p.parse_args()
    image_to_dxf(a.image, a.out, a.period, a.threshold)


if __name__ == "__main__":
    main()
