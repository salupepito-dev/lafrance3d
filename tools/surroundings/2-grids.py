# 50 cm grids: ground, buildings, vegetation, water, bridges, intensity.
import cv2
import numpy as np
from common import *

d = np.load(TMP + "pts.npz")
x, z, y, c, I, r = [d[k] for k in ("x", "z", "y", "c", "I", "r")]
i = np.clip(((x - X0) / P).astype(int), 0, N - 1)
j = np.clip(((z - Z0) / P).astype(int), 0, N - 1)
k = j * N + i


def avg(m, v):
    s = np.bincount(k[m], weights=v[m].astype(np.float64), minlength=N * N)
    n = np.bincount(k[m], minlength=N * N)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(N, N).astype(np.float32), n.reshape(N, N)


def maxi(m, v):
    o = np.full(N * N, -1e9, np.float32)
    np.maximum.at(o, k[m], v[m])
    o[o < -1e8] = np.nan
    return o.reshape(N, N)


ground, ns = avg(c == 2, y)
inten, _ = avg((c == 2) & (r == 1), np.minimum(I, 4000))
bat = maxi(c == 6, y)
batm, nb = avg(c == 6, y)
veg = maxi((c == 5) | (c == 4), y)
water, ne = avg(c == 9, y)
virt, nv = avg(c == 66, y)
bridge, np_ = avg(c == 17, y)
np.savez_compressed(
    TMP + "r.npz", ground=ground, inten=inten, bat=bat, batm=batm, nb=nb, veg=veg, water=water, virt=virt, bridge=bridge
)
print(
    "eau y", np.nanmin(water), np.nanmedian(water), np.nanmax(water), "virt", np.nanmin(virt), np.nanmedian(virt), np.nanmax(virt)
)


def im(a, lo, hi):
    b = np.clip((a - lo) / (hi - lo), 0, 1)
    b = np.where(np.isnan(b), 0, b)
    return (b * 255).astype(np.uint8)


g = im(inten, 60, 2600)
rr = np.dstack(
    [
        im(veg - np.nan_to_num(ground, nan=33), 0, 25) // 2 + g // 2,
        np.where(np.isnan(bat), g, g // 3),
        np.where(np.isnan(bat), g, im(bat, 30, 75)),
    ]
)
rr[~np.isnan(water)] = (255, 60, 0)
rr[~np.isnan(virt)] = (255, 120, 120)
rr[~np.isnan(bridge)] = (0, 255, 255)
p = lambda X, Z: (int((X - X0) / P), int((Z - Z0) / P))
cv2.rectangle(rr, p(-961, -44), p(-560, 357), (255, 255, 255), 4)
