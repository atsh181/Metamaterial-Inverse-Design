"""Screen simulated absorption spectra against the design criteria (Sec. II-J).

Input: one CSV per design exported from CST. The first column is frequency in GHz;
each further column is one incidence angle, with the angle in degrees as its header
(e.g. freq,0,15,30,45). Values are absorption in [0, 1], or S11 in dB with --s11-db,
in which case A = 1 - |S11|^2 (grounded absorber, S21 = 0).
"""
import argparse
import csv

import numpy as np

F_MIN, F_MAX, SEGMENTS = 7.0, 12.0, 50
THRESHOLD = 0.8
MIN_BAND = 1.5
MAX_ANGLE = 45.0


def read_spectra(path, s11_db=False):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    angles = [float(h) for h in rows[0][1:]]
    data = np.array(rows[1:], dtype=float)
    values = data[:, 1:]
    if s11_db:
        values = 1.0 - 10.0 ** (values / 10.0)
    return data[:, 0], angles, values


def longest_band(freq, absorption, threshold=THRESHOLD):
    best, start = (0.0, None, None), None
    for i, ok in enumerate(np.append(absorption > threshold, False)):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            width = freq[i - 1] - freq[start]
            if width > best[0]:
                best = (width, freq[start], freq[i - 1])
            start = None
    return best


def screen(freq, angles, values):
    grid = np.linspace(F_MIN, F_MAX, SEGMENTS + 1)
    a = np.stack([np.interp(grid, freq, values[:, j]) for j in range(len(angles))], axis=1)
    normal = int(np.argmin(np.abs(angles)))
    width, lo, hi = longest_band(grid, a[:, normal])
    if width < MIN_BAND:
        return False, width, lo, hi
    band = (grid >= lo) & (grid <= hi)
    oblique = [j for j, t in enumerate(angles) if abs(t) <= MAX_ANGLE]
    return bool(np.all(a[band][:, oblique] > THRESHOLD)), width, lo, hi


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+")
    p.add_argument("--s11-db", action="store_true")
    a = p.parse_args()
    for path in a.csv:
        ok, width, lo, hi = screen(*read_spectra(path, a.s11_db))
        band = f"{lo:.2f}-{hi:.2f} GHz" if lo is not None else "none"
        print(f"{path}: {'ACCEPT' if ok else 'REJECT'} (band {band}, {width:.2f} GHz)")


if __name__ == "__main__":
    main()
