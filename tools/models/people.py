"""People: bodies, clothes, hair and skins from MakeHuman (CC0 public domain, npm package ara3d-data), shapes drawn from its targets.
Skeleton reduced to 21 bones, fingers folded beforehand, one 1024 px sheet per person. Usage: python3 -I tools/models/people.py ASSETS_FOLDER public
"""

import base64
import gzip
import json
import struct
import sys

import cv2
import numpy as np
from PIL import Image

D, O = sys.argv[1] + "/", sys.argv[2] + "/"
TY = dict(Uint8Array="u1", Uint16Array="<u2", Uint32Array="<u4", Float32Array="<f4")


def package(f):
    b = (
        gzip.decompress(open(D + f + ".pack", "rb").read())
        if open(D + f + ".pack", "rb").read(2) == b"\x1f\x8b"
        else open(D + f + ".pack", "rb").read()
    )
    (n,) = struct.unpack("<I", b[4:8])
    m = json.loads(b[8 : 8 + n])
    e = (8 + n + 3) // 4 * 4
    return m["meta"], {a["name"]: np.frombuffer(b, TY[a["type"]], a["length"], e + a["offset"]) for a in m["arrays"]}


CM, CT = package("targets")
BM, BA = package("base")
P0 = BA["positions"].reshape(-1, 3).astype(float)
OS = {b["name"]: b for b in BM["bones"]}
NAMES = [b["name"] for b in BM["bones"]]
W0 = np.zeros((len(P0), len(NAMES)), np.float32)
[W0.__setitem__((np.repeat(np.arange(len(P0)), np.diff(BA["wOff"].astype(int))), BA["wBone"]), BA["wVal"])]
W0 /= W0.sum(1, keepdims=True)


def target(P, n, k):
    if abs(k) < 1e-3 or n not in CM["targets"]:
        return
    s, c, e = CM["targets"][n]
    if c:
        i = np.cumsum(CT["idx"][s : s + c].astype(np.int64))
        P[i] += (
            k
            * e
            * np.stack(
                [
                    np.cumsum(
                        (CT[a + "lo"][s : s + c].astype("<u2") | (CT[a + "hi"][s : s + c].astype("<u2") << 8))
                        .astype("<i2")
                        .astype(np.int64)
                    )
                    for a in "xyz"
                ],
                1,
            )
        )


def body(g, races, age=0, muscle=0, weight=0, size=0, seed=0):
    P = P0.copy()
    A = [("young", 1 - age), ("old", age)]
    M = [("averagemuscle", 1 - abs(muscle)), ("maxmuscle" if muscle > 0 else "minmuscle", abs(muscle))]
    K = [("averageweight", 1 - abs(weight)), ("maxweight" if weight > 0 else "minweight", abs(weight))]
    for r, x in races.items():
        for a, y in A:
            target(P, f"macrodetails/{r}-{g}-{a}", x * y)
    for a, x in A:
        for m, y in M:
            for k, w in K:
                q = x * y * w
                target(P, f"macrodetails/universal-{g}-{a}-{m}-{k}", q)
                target(P, f"macrodetails/proportions/{g}-{a}-{m}-{k}-idealproportions", q * 0.5)
                target(P, f"macrodetails/height/{g}-{a}-{m}-{k}-{'max' if size > 0 else 'min'}height", q * abs(size))
    R = np.random.default_rng(seed)
    for n in (
        "head/head-oval",
        "head/head-round",
        "head/head-rectangular",
        "head/head-square",
        "head/head-triangular",
        "head/head-diamond",
    ):
        target(P, n, float(R.random() ** 3) * 0.7)
    for n in (
        "nose/nose-scale-horiz",
        "nose/nose-scale-vert",
        "nose/nose-hump",
        "chin/chin-width",
        "chin/chin-height",
        "mouth/mouth-scale-horiz",
        "head/head-fat",
        "forehead/forehead-scale-vert",
    ):
        target(P, n + ("-incr" if R.random() < 0.5 else "-decr"), float(R.random()) * 0.5)
    return P


J = lambda P, n: P[BM["joints"][n]].mean(0)


def palm(P, s):
    po, ix, pt = J(P, OS[f"wrist.{s}"]["head"]), J(P, OS[f"finger2-1.{s}"]["head"]), J(P, OS[f"finger5-1.{s}"]["head"])
    n = np.cross(ix - po, pt - po) * (-1 if s == "L" else 1)
    return n / np.linalg.norm(n)


def turn(a, t):
    a = a / (np.linalg.norm(a) + 1e-9)
    c, s = np.cos(t), np.sin(t)
    x, y, z = a
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ]
    )


def pose(P, rot):
    """Deforms the full body from per-bone rotations, in the rest pose frame."""
    MT = {}

    def world(n):
        if n in MT:
            return MT[n]
        p = OS[n]["parent"]
        A = world(p) if p else (np.eye(3), np.zeros(3))
        h = J(P, OS[n]["head"])
        R = rot.get(n, np.eye(3))
        MT[n] = (A[0] @ R, A[0] @ (h - R @ h) + A[1])
        return MT[n]

    Q = np.zeros_like(P)
    for i, n in enumerate(NAMES):
        w = W0[:, i]
        k = w > 0
        if k.any():
            R, t = world(n)
            Q[k] += w[k, None] * (P[k] @ R.T + t)
    return Q


def fingers(P, a, b, c, thumb):
    r = {}
    for s in "LR":
        _po, ix, _pt = J(P, OS[f"wrist.{s}"]["head"]), J(P, OS[f"finger2-1.{s}"]["head"]), J(P, OS[f"finger5-1.{s}"]["head"])
        n = palm(P, s)
        for f in range(2, 6):
            for q, t in ((1, a), (2, b), (3, c)):
                o = OS[f"finger{f}-{q}.{s}"]
                d = J(P, o["tail"]) - J(P, o["head"])
                r[o["name"]] = turn(np.cross(d, n), t * (0.9 + 0.06 * f))
        for q, t in ((2, thumb), (3, thumb)):
            o = OS[f"finger1-{q}.{s}"]
            d = J(P, o["tail"]) - J(P, o["head"])
            m = ix - J(P, o["head"])
            r[o["name"]] = turn(np.cross(d, m), t)
    return r


RB = [
    "basin",
    "back",
    "torso",
    "neck",
    "head",
    "claviG",
    "armG",
    "frontG",
    "handG",
    "claviD",
    "armD",
    "frontD",
    "handD",
    "thighG",
    "legG",
    "footG",
    "orteilG",
    "thighD",
    "legD",
    "footD",
    "orteilD",
]


def reduced(n):
    b, _, s = n.partition(".")
    c = "G" if s == "L" else "D"
    for p, q in (
        ("root", "basin"),
        ("pelvis", "basin"),
        ("spine05", "basin"),
        ("spine04", "back"),
        ("spine03", "back"),
        ("spine0", "torso"),
        ("breast", "torso"),
        ("neck", "neck"),
    ):
        if b.startswith(p):
            return q
    for p, q in (
        ("clavicle", "clavi"),
        ("shoulder", "clavi"),
        ("upperarm", "arm"),
        ("lowerarm", "front"),
        ("wrist", "hand"),
        ("metacarpal", "hand"),
        ("finger", "hand"),
        ("upperleg", "thigh"),
        ("lowerleg", "leg"),
        ("foot", "foot"),
        ("toe", "orteil"),
    ):
        if b.startswith(p):
            return q + c
    return "head"


RD = np.zeros((len(NAMES), len(RB)), np.float32)
for i, n in enumerate(NAMES):
    RD[i, RB.index(reduced(n))] = 1
WR = W0 @ RD
HEADS = dict(
    basin="root",
    back="spine04",
    torso="spine02",
    neck="neck01",
    head="head",
    clavi="clavicle",
    arm="upperarm01",
    front="lowerarm01",
    hand="wrist",
    thigh="upperleg01",
    leg="lowerleg01",
    foot="foot",
    orteil="toe2-1",
)
scene = lambda V: np.stack([V[:, 2], V[:, 1], -V[:, 0]], 1) * 0.1


def garment(f, P):
    m, a = package("proxies/" + f)
    r, w = a["refs"].reshape(-1, 3).astype(int), a["weights"].reshape(-1, 3).astype(float)
    e = np.array([abs(P[i][k] - P[j][k]) / d for k, (i, j, d) in enumerate(m["scale"])])
    V = (P[r] * w[..., None]).sum(1) + a["offsets"].reshape(-1, 3) * e
    W = (WR[r] * w[..., None]).sum(1)
    W = np.clip(W, 0, None)
    W /= W.sum(1, keepdims=True) + 1e-9
    F, U, k, uv = [], [], 0, a["uvs"].reshape(-1, 2)
    for n in a["faceSizes"]:
        v, u = a["faceVerts"][k : k + 4], a["faceUVs"][k : k + 4]
        k += 4
        for t in ((0, 1, 2), (0, 2, 3))[: 2 if n == 4 and v[3] != v[2] else 1]:
            F.append(v[list(t)])
            U.append(uv[u[list(t)]])
    return V, W, np.array(F), np.array(U), set(a["deleteVerts"].tolist()), r, w, m.get("material", {})


img = lambda n, m="RGB": np.asarray(Image.open(D + "textures/" + n).convert("RGBA").convert(m)).astype(np.float32) / 255
size_ = lambda a, w, h: (
    np.asarray(Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS)).astype(
        np.float32
    )
    / 255
)
HT = dict(
    female_casualsuit01=[(0, 0, 1, 0.42), (0.71, 0.42, 1, 0.85)],
    female_casualsuit02=[(0, 0, 1, 0.42), (0.69, 0.42, 1, 0.9)],
    female_sportsuit01=[(0, 0, 1, 0.42), (0.71, 0.42, 1, 0.85)],
    male_casualsuit02=[(0, 0, 1, 0.405), (0.79, 0.39, 1, 1), (0.762, 0.53, 1, 1)],
    male_casualsuit04=[(0, 0, 1, 0.4)],
    male_casualsuit06=[(0, 0, 1, 0.435)],
)
hexa = lambda s: (np.array([int(s[i : i + 2], 16) for i in (1, 3, 5)]) / 255).astype(np.float32)


def print_design(c, x0, y0, l, enc):
    """Back print: stained-glass rosette and city name, original drawing."""
    from PIL import ImageDraw, ImageFont

    H, L = c.shape[:2]
    k = 4
    m = Image.new("L", (int(l * L) * k, int(l * L * 1.25) * k), 0)
    d = ImageDraw.Draw(m)
    W = m.width
    R = W * 0.36
    cx, cy = W / 2, W * 0.40
    w = max(2, int(W * 0.014))
    an = lambda q, n, r: (cx + np.cos(q * 2 * np.pi / n) * r, cy + np.sin(q * 2 * np.pi / n) * r)
    ce = lambda a, b, r, **z: d.ellipse([a - r, b - r, a + r, b + r], **z)
    for r in (R, R * 0.93, R * 0.30, R * 0.24):
        ce(cx, cy, r, outline=255, width=w)
    for q in range(12):
        d.line([an(q, 12, R * 0.30), an(q, 12, R * 0.70)], fill=255, width=w)
        ce(*an(q + 0.5, 12, R * 0.79), R * 0.125, outline=255, width=w)
        ce(*an(q, 12, R * 0.58), R * 0.07, fill=255)
    for q in range(6):
        ce(*an(q, 6, R * 0.13), R * 0.07, fill=255)
    f = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(s))
    d.text((cx, cy + R * 1.30), "SAINT-DENIS", font=f(W * 0.118), fill=255, anchor="mm")
    d.text((cx, cy + R * 1.62), "SEINE-SAINT-DENIS 93", font=f(W * 0.056), fill=255, anchor="mm")
    m = np.asarray(m.resize((m.width // k, m.height // k), Image.LANCZOS)).astype(np.float32) / 255 * 0.93
    a, b = int(x0 * L), int(y0 * H)
    c = c.copy()
    h_, l_ = m.shape
    c[b : b + h_, a : a + l_] = c[b : b + h_, a : a + l_] * (1 - m[..., None]) + hexa(enc) * m[..., None]
    return c


def fabric(o, top, bottom, pattern_back=None):
    c = img(f"outfit_{o}.jpg")
    H, L = c.shape[:2]
    lightmap = c @ np.array([0.3, 0.59, 0.11], np.float32)
    if o in HT and top:
        z = np.zeros((H, L), bool)
        [z.__setitem__((slice(int(y0 * H), int(y1 * H)), slice(int(x0 * L), int(x1 * L))), True) for x0, y0, x1, y1 in HT[o]]
        ref = np.median(c[int(0.12 * H) : int(0.3 * H), int(0.12 * L) : int(0.24 * L)].reshape(-1, 3), 0)
        ec = np.abs(c - ref).max(2)
        pattern = z & (ec > (0.12 if o == "male_casualsuit06" else 0.2))
        lr = float(ref @ np.array([0.3, 0.59, 0.11]))
        m = cv2.dilate(pattern.astype(np.uint8), np.ones((9, 9))) > 0
        g = lightmap.copy()
        g[m] = lr
        g = np.clip(g / lr, 0.55, 1.35)
        t = hexa(top) * g[..., None]
        c = np.where(z[..., None], t, c)
    if bottom:
        b = np.ones((H, L), bool)
        [
            b.__setitem__((slice(int(y0 * H), int(y1 * H)), slice(int(x0 * L), int(x1 * L))), False)
            for x0, y0, x1, y1 in HT.get(o, [])
        ]
        mo = float(np.median(lightmap[b & (lightmap > 0.08) & (lightmap < 0.75)]))
        c = np.where(b[..., None], np.clip(lightmap / mo, 0.3, 1.7)[..., None] * hexa(bottom), c)
    try:
        n = img(f"outfit_{o}_normal.jpg")
    except FileNotFoundError:
        n = np.zeros((1024, 1024, 3), np.float32) + [0.5, 0.5, 1]
    # Wear folds on tops, which come too smooth: slanted drape, stronger toward the waist.
    if o in HT:
        T = 1024
        n = cv2.resize(n, (T, T), interpolation=cv2.INTER_AREA)
        g = np.random.default_rng(12)
        b = lambda sx, sy: (lambda q: q / q.std())(
            cv2.GaussianBlur(g.standard_normal((T, T)).astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy)
        )
        yy, xx = np.mgrid[0:T, 0:T].astype(np.float32)
        w1, w2 = b(38, 38) * 26, b(38, 38) * 26
        h = np.zeros((T, T), np.float32)
        for a, sx, sy, k in ((0.55, 46, 9, 1.0), (-0.5, 40, 8, 0.9), (0.15, 60, 11, 0.8), (1.2, 34, 7, 0.45)):
            q = b(sx, sy)
            c_, s_ = np.cos(a), np.sin(a)
            m = cv2.remap(
                q,
                ((xx * c_ + yy * s_ + w1) % T).astype(np.float32),
                ((-xx * s_ + yy * c_ + w2) % T).astype(np.float32),
                cv2.INTER_LINEAR,
            )
            h += k * np.exp(-((m / 0.75) ** 2))
        z = np.zeros((T, T), np.float32)
        [z.__setitem__((slice(int(y0 * T), int(y1 * T)), slice(int(x0 * T), int(x1 * T))), 1) for x0, y0, x1, y1 in HT[o]]
        h = cv2.GaussianBlur(h, (0, 0), 4.5) * 8 * z
        gx, gy = np.gradient(h, axis=1), np.gradient(h, axis=0)
        n = n.copy()
        n[..., 0] = np.clip(n[..., 0] - gx * 0.30, 0, 1)
        n[..., 1] = np.clip(n[..., 1] + gy * 0.30, 0, 1)
        zg = cv2.resize(z, (L, H))
        shadow = cv2.resize(cv2.GaussianBlur(h, (0, 0), 1.5) - cv2.GaussianBlur(h, (0, 0), 14), (L, H))
        c = c * (1 + np.clip(shadow * 0.004, -0.04, 0.02) * zg)[..., None]
    if pattern_back:
        c = print_design(c, *pattern_back)
    return c, n


# Sheet cells, in pixels from the top: x, y, width, height
CELLS = dict(
    garment=(0, 0, 512, 512),
    skin=(512, 0, 512, 512),
    head=(0, 512, 640, 344),
    hair=(640, 512, 384, 384),
    shoes=(0, 856, 168, 168),
    eyes=(168, 856, 128, 128),
    sourcils=(296, 856, 256, 128),
    bare=(552, 856, 88, 168),
)
TU, TV = (0.632, 1.0), (0.14, 0.84)


def b64(a, t):
    return base64.b64encode(np.round(a).astype(t).tobytes()).decode()


def tuck(V, F, garments, margin=0.11):
    """Slides the skin under the clothes: where fabric covers it, it moves back to one centimeter below, so it never pokes through while walking."""
    from scipy.spatial import cKDTree

    n = np.zeros_like(V)
    f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    [np.add.at(n, F[:, i], f) for i in range(3)]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    pts = []
    for H in garments:
        T = H[0][H[2]]
        pts += [H[0]] + [
            T[:, 0] * a + T[:, 1] * b + T[:, 2] * (1 - a - b)
            for a, b in ((1 / 3, 1 / 3), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2), (0.5, 0.5), (0.5, 0), (0, 0.5))
        ]
    Q = np.concatenate(pts)
    d, i = cKDTree(Q).query(V, k=24, distance_upper_bound=0.55)
    standoff = np.zeros(len(V))
    ok = np.isfinite(d)
    i[~ok] = 0
    e = Q[i] - V[:, None]
    s = (e * n[:, None]).sum(2)
    lat = np.linalg.norm(e - s[..., None] * n[:, None], axis=2)
    k = ok & (s > -0.22) & (s < 0.5)
    weight = np.where(k, np.clip((0.26 - lat) / 0.16, 0, 1), 0)
    need = np.where(k, np.clip(margin - s, 0, 0.26), 0) * weight
    standoff = need.max(1)
    G = [[] for _ in V]
    [(G[a].extend((b, c)), G[b].extend((a, c)), G[c].extend((a, b))) for a, b, c in F]
    for _ in range(2):
        standoff = np.maximum(standoff, np.array([standoff[q].mean() if q else 0.0 for q in G]) * 0.8)
    covered = weight.max(1) > 0.85
    for _ in range(2):
        covered = covered & np.array([covered[q].all() if q else False for q in G])
    return V - n * standoff[:, None], covered


def person(
    name,
    g,
    races,
    outfit,
    skin,
    hair,
    shoes,
    eyes="brown",
    top=None,
    bottom=None,
    tcheveux="#241a14",
    tchauss=None,
    hands=(0.22, 0.3, 0.22, 0.12),
    back=None,
    **k,
):
    P = body(g, races, **k)
    P = pose(P, fingers(P, *hands))
    parts = []
    H = garment(f"outfit_{outfit}", P)
    S = garment(f"shoes_{shoes}", P) if shoes else None
    cache = H[4] | (S[4] if S else set())
    B = garment("body_male1591" if g == "male" else "body_female1605", P)
    S = (tuck(S[0], S[2], [H], 0.06)[0], *S[1:]) if S else S
    Vr, under = tuck(B[0], B[2], [q for q in (H, S) if q])
    B = (Vr, *B[1:])
    dv = np.zeros(len(P0), bool)
    dv[list(cache)] = True
    vh = ((dv[B[5]] * B[6]).sum(1) > 0.5) | under
    ok = ~vh[B[2]].all(1)
    head = (B[3][..., 0].min(1) > TU[0]) & (B[3][..., 1].min(1) > TV[0]) & (B[3][..., 1].max(1) < TV[1])

    def cell(n, u):
        x, y, w, h = CELLS[n]
        e = 1.2
        return np.stack([(x + e + u[..., 0] * (w - 2 * e)) / 1024, 1 - (y + e + (1 - u[..., 1]) * (h - 2 * e)) / 1024], -1)

    ut = np.stack([(B[3][..., 1] - TV[0]) / (TV[1] - TV[0]), (B[3][..., 0] - TU[0]) / (TU[1] - TU[0])], -1)
    parts += [(B, ok & ~head, cell("skin", B[3])), (B, ok & head, cell("head", ut)), (H, None, cell("garment", H[3] % 1.00001))]
    if S:
        parts.append((S, None, cell("shoes", S[3])))
    if hair:
        C = garment(f"hair_{hair}", P)
        parts.append((C, None, cell("hair", C[3])))
    E = garment("eyes_low-poly", P)
    parts.append((E, None, cell("eyes", E[3])))
    K = garment("eyebrows_eyebrow%03d" % (1 + k.get("seed", 0) % 8), P)
    parts.append((K, None, cell("sourcils", K[3])))
    ground = min(q[0][0][:, 1].min() for q in parts)
    pos, normals, uvs, osI, osW, ind, seen = [], [], [], [], [], [], {}
    for q, (X, keep, U) in enumerate(parts):
        V, W, F = X[0], X[1], X[2]
        n = np.zeros_like(V)
        f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        [np.add.at(n, F[:, i], f) for i in range(3)]
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        Vs, ns = scene(V - [0, ground, 0]), scene(n) * 10
        sel = np.arange(len(F)) if keep is None else np.nonzero(keep)[0]
        o4 = np.argsort(-W, 1)[:, :4]
        w4 = np.take_along_axis(W, o4, 1)
        w4 /= w4.sum(1, keepdims=True)
        for t in sel:
            for i in range(3):
                v = int(F[t, i])
                u = U[t, i]
                c = (q, v, int(u[0] * 8192), int(u[1] * 8192))
                if c not in seen:
                    seen[c] = len(pos)
                    pos.append(Vs[v])
                    normals.append(ns[v])
                    uvs.append(u)
                    osI.append(o4[v])
                    osW.append(w4[v])
                ind.append(seen[c])
    pos, e = np.array(pos), float(np.abs(pos).max())
    w = np.round(np.array(osW) * 255)
    w[:, 0] += 255 - w.sum(1)
    js = [
        J(P, OS[HEADS[n.rstrip("GD")] + ("" if n in HEADS else ".L" if n.endswith("G") else ".R")]["head"])
        if n in HEADS or n[:-1] in HEADS
        else None
        for n in RB
    ]
    js = scene(np.array(js) - [0, ground, 0])
    ends = scene(
        np.array(
            [
                J(P, OS["finger3-1.L"]["head"]),
                J(P, OS["finger3-1.R"]["head"]),
                J(P, OS["toe1-2.L"]["tail"]),
                J(P, OS["toe1-2.R"]["tail"]),
            ]
        )
        - [0, ground, 0]
    )
    # Sheet
    A, R = np.zeros((1024, 1024, 4), np.float32), np.zeros((1024, 1024, 3), np.float32) + [0.5, 0.5, 1]
    A[..., 3] = 1

    def met(n, c, a=None, r=None):
        x, y, l, h = CELLS[n]
        A[y : y + h, x : x + l, :3] = size_(c, l, h)
        A[y : y + h, x : x + l, 3] = 1 if a is None else size_(a, l, h)
        R[y : y + h, x : x + l] = R[y : y + h, x : x + l] if r is None else size_(r, l, h)

    c, r = fabric(outfit, top, bottom, back)
    met("garment", c, r=r)
    sk = img(f"skin_{skin}.jpg").copy()
    hs, ls = sk.shape[:2]
    mq = np.zeros((hs, ls), np.float32)
    mq[int(0.235 * hs) : int(0.655 * hs), int(0.12 * ls) : int(0.655 * ls)] = 1
    mq = cv2.GaussianBlur(mq, (0, 0), 26)[..., None]
    sk = sk * (1 - mq) + np.median(sk[int(0.1 * hs) : int(0.2 * hs), int(0.25 * ls) : int(0.5 * ls)].reshape(-1, 3), 0) * mq
    met("skin", sk)  # plain torso: always covered, so never detailed
    h_, l_ = sk.shape[:2]
    tt = sk[int((1 - TV[1]) * h_) : int((1 - TV[0]) * h_), int(TU[0] * l_) : int(TU[1] * l_)]
    met("head", tt[::-1].transpose(1, 0, 2)[::-1])
    if S:
        c = img(f"outfit_{shoes}.jpg")
        met(
            "shoes",
            np.clip(c @ np.array([0.3, 0.59, 0.11], np.float32) * 1.6, 0, 1.4)[..., None] * hexa(tchauss) if tchauss else c,
        )
    if hair:
        import os

        c = img(f"hair_{hair}.png" if os.path.exists(D + f"textures/hair_{hair}.png") else f"hair_{hair}.jpg", "RGBA")
        lu = c[..., :3] @ np.array([0.3, 0.59, 0.11], np.float32)
        mo = float(np.median(lu[c[..., 3] > 0.6]))
        al = c[..., 3]
        end = lu - cv2.GaussianBlur(lu, (0, 0), 5 * c.shape[0] / 1024)
        lu = np.clip(lu / mo, 0.4, 1.8) + np.clip(end / (end[al > 0.6].std() + 1e-6), -2.2, 2.6) * 0.24
        met("hair", np.clip(lu, 0.3, 2.4)[..., None] * (hexa(tcheveux) * 0.82 + 0.034), al)
    c = img(f"eyes_{eyes}.png")
    met("eyes", c)
    c = img("eyebrows_eyebrow%03d.png" % (1 + k.get("seed", 0) % 8), "RGBA")
    met("sourcils", np.zeros_like(c[..., :3]) + hexa(tcheveux) * 0.8, c[..., 3])
    Image.fromarray(np.round(np.clip(A, 0, 1) * 255).astype(np.uint8)).save(
        O + f"materials/people/{name}.webp", quality=84, alpha_quality=80, method=6, exact=False
    )
    Image.fromarray(np.round(np.clip(R[:512, :512], 0, 1) * 255).astype(np.uint8)).save(
        O + f"materials/people/{name}-relief.webp", quality=80, method=6
    )
    print(name, len(ind) // 3, "tri", len(pos), "vertices, size", round(float(pos[:, 1].max()), 2))
    return dict(
        e=e,
        m=1,
        p=b64(pos / e * 32767, "<i2"),
        n=b64(np.clip(np.array(normals), -1, 1) * 127, "i1"),
        u=b64(np.array(uvs) * 32767, "<i2"),
        i=b64(np.array(ind), "<u2"),
        g=False,
        oi=b64(np.array(osI), "u1"),
        ow=b64(w, "u1"),
        bones=np.round(js, 4).tolist(),
        ends=np.round(ends, 4).tolist(),
        palms=np.round(scene(np.array([palm(P, "L"), palm(P, "R")])) * 10, 4).tolist(),
    )


import os

os.makedirs(O + "materials/people", exist_ok=True)
af, eu, asi = dict(african=1.0), dict(caucasian=1.0), dict(asian=1.0)
me = dict(african=0.45, caucasian=0.55)
PEOPLE = [
    dict(
        name="cyclist",
        g="male",
        races=dict(african=0.6, caucasian=0.4),
        outfit="male_casualsuit02",
        skin="young_african_male",
        hair=None,
        shoes="shoes05",
        top="#dedbd2",
        back=(0.088, 0.085, 0.17, "#1d3f63"),
        muscle=0.15,
        size=0.03,
        seed=3,
        hands=(0.75, 1.0, 0.7, 0.5),
    ),
    dict(
        name="walker",
        g="male",
        races=dict(african=0.6, caucasian=0.4),
        outfit="male_casualsuit02",
        skin="young_african_male",
        hair="short01",
        shoes="shoes05",
        top="#dedbd2",
        back=(0.088, 0.085, 0.17, "#1d3f63"),
        muscle=0.15,
        size=0.03,
        seed=3,
    ),
    dict(
        name="man1",
        g="male",
        races=af,
        outfit="male_casualsuit05",
        skin="young_african_male",
        hair="afro01",
        shoes="shoes02",
        tcheveux="#15100d",
        size=0.08,
        seed=5,
    ),
    dict(
        name="man2",
        g="male",
        races=eu,
        outfit="male_casualsuit03",
        skin="middleage_caucasian_male",
        hair="short02",
        shoes="shoes01",
        tcheveux="#4a4038",
        age=0.45,
        weight=0.35,
        seed=7,
    ),
    dict(
        name="man3",
        g="male",
        races=me,
        outfit="male_casualsuit01",
        skin="young_caucasian_male",
        hair="short01",
        shoes="shoes04",
        tcheveux="#17110d",
        muscle=0.1,
        seed=11,
    ),
    dict(
        name="man4",
        g="male",
        races=af,
        outfit="male_casualsuit04",
        skin="middleage_african_male",
        hair=None,
        shoes="shoes05",
        top="#d9d6cc",
        bottom="#2a2f3a",
        age=0.35,
        weight=0.5,
        seed=13,
    ),
    dict(
        name="man5",
        g="male",
        races=asi,
        outfit="male_casualsuit06",
        skin="young_asian_male",
        hair="short04",
        shoes="shoes05",
        top="#3e4a45",
        bottom="#3b3a3c",
        tcheveux="#120e0c",
        weight=-0.3,
        seed=17,
    ),
    dict(
        name="worker",
        g="male",
        races=me,
        outfit="male_worksuit01",
        skin="middleage_caucasian_male",
        hair="short02",
        shoes="shoes02",
        tcheveux="#221a15",
        age=0.3,
        muscle=0.3,
        weight=0.2,
        seed=19,
    ),
    dict(
        name="woman1",
        g="female",
        races=af,
        outfit="female_casualsuit01",
        skin="young_african_female",
        hair="braid01",
        shoes="shoes05",
        top="#d8a72c",
        tcheveux="#120d0b",
        seed=23,
    ),
    dict(
        name="woman2",
        g="female",
        races=eu,
        outfit="female_elegantsuit01",
        skin="middleage_caucasian_female",
        hair="bob02",
        shoes="shoes04",
        tcheveux="#5a3d28",
        age=0.4,
        weight=0.2,
        seed=29,
    ),
    dict(
        name="woman3",
        g="female",
        races=me,
        outfit="female_casualsuit01",
        skin="young_caucasian_female",
        hair="long01",
        shoes="shoes05",
        top="#7d2f46",
        bottom="#26282e",
        tcheveux="#1e1510",
        weight=0.3,
        seed=31,
    ),
    dict(
        name="woman4",
        g="female",
        races=asi,
        outfit="female_sportsuit01",
        skin="young_asian_female",
        hair="ponytail01",
        shoes="shoes05",
        top="#3a7f86",
        tcheveux="#130f0d",
        weight=-0.2,
        seed=37,
    ),
    dict(
        name="woman5",
        g="female",
        races=af,
        outfit="toigo_halter_dress_midi",
        skin="middleage_african_female",
        hair="elvs_reverse_french_braid_bun",
        shoes="shoes04",
        tcheveux="#15100e",
        age=0.45,
        weight=0.6,
        seed=41,
    ),
]
choice = sys.argv[3].split(",") if len(sys.argv) > 3 else None
f = O + "models/people.json"
res = json.load(open(f)) if choice and os.path.exists(f) else dict(names=RB, people={})
for q in PEOPLE:
    if not choice or q["name"] in choice:
        res["people"][q["name"]] = person(**q)
json.dump(res, open(f, "w"), separators=(",", ":"))
print(round(os.path.getsize(f) / 1e6, 2), "MB")
