"""Street furniture: meshes and material sheet from the free Webots objects (Cyberbotics, CC BY 4.0). English lettering erased.
Writes public/models/furniture.json and public/materials/furniture-{color,material,relief}.webp. Usage: python3 tools/materials/furniture.py PROTOS_FOLDER public
"""

import base64
import json
import re
import sys

import cv2
import numpy as np
from PIL import Image

P, O, N = sys.argv[1] + "/", sys.argv[2] + "/", 512
# name: file, image prefix, sheet cell, rotation around the vertical (the front of the object faces +x)
OBJ = dict(
    glass=("GlassRecyclingContainer", "glass_recycling_container", 0, 0),
    kiosk=("UndergroundContainer", "underground_trash_container", 1, 0),
    cabinet=("ElectricalCabinet", "electrical_cabinet", 2, 0),
    fence=("UrbanFence", "urban_fence", 3, 0),
    bench=("SimpleBench", "simple_bench", 4, 0),
    backrestBench=("OldBench", "old_bench", 5, 0),
    stoneBench=("StoneBench", "stone_bench", 6, 0),
    fountain=("DrinkingFountain", "drinking_fountain", 7, 0),
)
nb = lambda b, r: [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", (re.search(r, b) or [0, ""])[1])]
C, M, R = [np.zeros((N * 2, N * 4, 3), np.float32) for _ in range(3)]
res = {}
for name, (f, tx, k, rot) in OBJ.items():
    s = re.sub(r"#[^\n]*", "", open(P + f + ".proto").read())
    b = s[s.index("IndexedFaceSet") :]
    co = np.array(nb(b, r"Coordinate\s*\{\s*point\s*\[([^\]]*)\]")).reshape(-1, 3)
    uv = np.array(nb(b, r"TextureCoordinate\s*\{\s*point\s*\[([^\]]*)\]")).reshape(-1, 2)
    ci = [int(x) for x in nb(b, r"coordIndex\s*\[([^\]]*)\]")]
    ti = [int(x) for x in nb(b, r"texCoordIndex\s*\[([^\]]*)\]")]
    cr = nb(b, r"creaseAngle\s+([\d.]+)")
    an = cr[0] if cr else 0.6
    T, F = [], []
    for c, t in zip(ci, ti):
        if c < 0:
            T += [(F[0], F[q], F[q + 1]) for q in range(1, len(F) - 1)]
            F = []
        else:
            F.append((c, t))
    V = np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1)
    A = np.array([[c for c, _ in t] for t in T])
    n = np.cross(V[A[:, 1]] - V[A[:, 0]], V[A[:, 2]] - V[A[:, 0]])
    ar = np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    bare = n / ar
    by = {}
    for i, t in enumerate(A):
        [by.setdefault(int(v), []).append(i) for v in t]
    S, I = {}, []
    for i, t in enumerate(T):
        for c, u in t:
            vo = [j for j in by[c] if bare[j] @ bare[i] > np.cos(max(an, 0.7))]
            m = n[vo].sum(0)
            m /= np.linalg.norm(m) + 1e-12
            w = uv[u]
            col, li = k % 4, k // 4
            q = (
                *np.round(V[c], 4),
                *np.round(m, 2),
                round((col + float(w[0]) % 1.0001) / 4, 5),
                round((1 - li + float(w[1]) % 1.0001) / 2, 5),
            )
            I.append(S.setdefault(q, len(S)))
    X = np.array(list(S))
    y0 = X[:, 1].min()
    X[:, 1] -= y0
    e = float(np.abs(X[:, :3]).max())
    e64 = lambda a, t: base64.b64encode(np.round(a).astype(t).tobytes()).decode()
    res[name] = dict(
        e=e,
        m=1,
        p=e64(X[:, :3] / e * 32767, "<i2"),
        n=e64(np.clip(X[:, 3:6], -1, 1) * 127, "i1"),
        u=e64(X[:, 6:8] * 32767, "<i2"),
        i=e64(np.array(I), "<u2"),
        g=False,
    )
    print(name, len(I) // 3, "tri", X[:, :3].min(0).round(2), X[:, :3].max(0).round(2))
    im = lambda n, g=False: (
        np.asarray(
            Image.open(P + "textures/" + tx + "_" + n + ".jpg").convert("L" if g else "RGB").resize((N, N), Image.LANCZOS)
        ).astype(np.float32)
        / 255
    )
    c = im("base_color")
    if name == "glass":
        z = (c[..., 0] > 0.35) & (c[..., 1] > 0.45) & (c[..., 2] < 0.35)
        z[:, 140:] = False
        z[:170] = False
        z[270:] = False
        c = (
            cv2.inpaint((c * 255).astype(np.uint8), cv2.dilate(z.astype(np.uint8), np.ones((5, 5))), 5, cv2.INPAINT_TELEA).astype(
                np.float32
            )
            / 255
        )
    y, x = (k // 4) * N, (k % 4) * N
    C[y : y + N, x : x + N] = c
    M[y : y + N, x : x + N] = np.dstack([im("occlusion", True), im("roughness", True), im("metalness", True)])
    R[y : y + N, x : x + N] = im("normal")
json.dump(res, open(O + "models/furniture.json", "w"), separators=(",", ":"))
for a, n, q in ((C, "color", 84), (M, "material", 80), (R, "relief", 86)):
    Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).save(
        O + f"materials/furniture-{n}.webp", quality=q, method=6
    )
