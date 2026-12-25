# Splits each roof into flat faces.
import json
import time

import cv2
import numpy as np
from common import *
from numba import njit

r = np.load(TMP + "r.npz")
bat = r["bat"]
ground = np.load(TMP + "solplein.npy")
veg = r["veg"]
z = json.load(open(ZONE + "zone.json"))
already = np.zeros((N, N), np.uint8)
for b in z["buildings"]:
    for p in b["polys"]:
        q = np.array([[(e - OX - X0) / P, (OY - n - Z0) / P] for e, n in p[0]])
        cv2.fillPoly(already, [np.round(q).astype(np.int32)], 1)
        for h in p[1:]:
            cv2.fillPoly(
                already, [np.round(np.array([[(e - OX - X0) / P, (OY - n - Z0) / P] for e, n in h])).astype(np.int32)], 0
            )
already = cv2.dilate(already, np.ones((3, 3), np.uint8))
m = (~np.isnan(bat)).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
zone = np.zeros_like(m)
a = int((-961 - X0) / P)
b = int((-44 - Z0) / P)
zone[b : b + 802, a : a + 802] = 1
m[(already > 0)] = 0
n, lab, st, _ = cv2.connectedComponentsWithStats(m)
# a leftover under 12 m², or touching a building that already exists, is not a new building; inside the zone everything is already built
for i in range(1, n):
    if st[i, 4] * 0.25 < 12:
        m[lab == i] = 0
m[zone > 0] = 0
h = bat.copy()
mm = ~np.isnan(h)
v = np.where(mm, h, 0).astype(np.float32)
w = mm.astype(np.float32)
for s in (3, 5, 9):
    t = np.isnan(h) & (m > 0)
    bv = cv2.blur(v, (s, s))
    bw = cv2.blur(w, (s, s))
    h[t & (bw > 0)] = (bv / np.maximum(bw, 1e-6))[t & (bw > 0)]
h = np.where(np.isnan(h), 0, h).astype(np.float32)
hm = cv2.medianBlur(h, 3)
h = np.where(m > 0, hm, 0)
low = (h - ground) < 2.2
m[low] = 0
print("built area", m.sum() * 0.25, "m²")


@njit
def local(h, m, R):
    H, W = h.shape
    A = np.zeros((H, W), np.float32)
    B = np.zeros((H, W), np.float32)
    E = np.full((H, W), 9.0, np.float32)
    for y in range(R, H - R):
        for x in range(R, W - R):
            if not m[y, x]:
                continue
            n = 0
            sx = sy = sz = sxx = syy = sxy = sxz = syz = szz = 0.0
            for dy in range(-R, R + 1):
                for dx in range(-R, R + 1):
                    if m[y + dy, x + dx] and abs(h[y + dy, x + dx] - h[y, x]) < 1.6:
                        t = h[y + dy, x + dx] - h[y, x]
                        n += 1
                        sx += dx
                        sy += dy
                        sz += t
                        sxx += dx * dx
                        syy += dy * dy
                        sxy += dx * dy
                        sxz += dx * t
                        syz += dy * t
                        szz += t * t
            if n < 8:
                continue
            sxx -= sx * sx / n
            syy -= sy * sy / n
            sxy -= sx * sy / n
            sxz -= sx * sz / n
            syz -= sy * sz / n
            szz -= sz * sz / n
            D = sxx * syy - sxy * sxy
            if D < 1e-3:
                continue
            a = (sxz * syy - syz * sxy) / D
            b = (syz * sxx - sxz * sxy) / D
            A[y, x] = a
            B[y, x] = b
            E[y, x] = np.sqrt(max(0, (szz - a * sxz - b * syz)) / n)
    return A, B, E


@njit
def push(h, m, A, B, E, order, tolerance):
    H, W = h.shape
    L = np.zeros((H, W), np.int32)
    nb = 0
    qx = np.zeros(H * W, np.int32)
    qy = np.zeros(H * W, np.int32)
    plans = []
    for o in order:
        y0 = o // W
        x0 = o % W
        if L[y0, x0] or not m[y0, x0]:
            continue
        nb += 1
        L[y0, x0] = nb
        d = 0
        f = 1
        qx[0] = x0
        qy[0] = y0
        a = A[y0, x0]
        b = B[y0, x0]
        c = h[y0, x0] - a * x0 - b * y0
        n = 0
        sx = sy = sz = sxx = syy = sxy = sxz = syz = 0.0
        upcoming = 40
        while d < f:
            x = qx[d]
            y = qy[d]
            d += 1
            X = x - x0
            Y = y - y0
            t = h[y, x]
            n += 1
            sx += X
            sy += Y
            sz += t
            sxx += X * X
            syy += Y * Y
            sxy += X * Y
            sxz += X * t
            syz += Y * t
            if n == upcoming:
                upcoming = int(upcoming * 1.6)
                mxx = sxx - sx * sx / n
                myy = syy - sy * sy / n
                mxy = sxy - sx * sy / n
                mxz = sxz - sx * sz / n
                myz = syz - sy * sz / n
                D = mxx * myy - mxy * mxy
                if D > 1:
                    a = (mxz * myy - myz * mxy) / D
                    b = (myz * mxx - mxz * mxy) / D
                    c = (sz - a * sx - b * sy) / n - a * x0 - b * y0
            for k in range(4):
                xx = x + (1 if k == 0 else -1 if k == 1 else 0)
                yy = y + (1 if k == 2 else -1 if k == 3 else 0)
                if xx < 0 or yy < 0 or xx >= W or yy >= H or L[yy, xx] or not m[yy, xx]:
                    continue
                if abs(h[yy, xx] - (a * xx + b * yy + c)) < tolerance:
                    L[yy, xx] = nb
                    qx[f] = xx
                    qy[f] = yy
                    f += 1
        plans.append((a, b, c, n))
    return L, plans


@njit
def absorb(L, m, h, pa, pb, pc, area, mini, turns):
    H, W = L.shape
    for t in range(turns):
        ch = 0
        L2 = L.copy()
        for y in range(1, H - 1):
            for x in range(1, W - 1):
                l = L[y, x]
                if not m[y, x] or (l and area[l] >= mini):
                    continue
                best = 0
                be = 1e9
                for k in range(4):
                    q = L[y + (1 if k == 2 else -1 if k == 3 else 0), x + (1 if k == 0 else -1 if k == 1 else 0)]
                    if q and area[q] >= mini:
                        e = abs(h[y, x] - (pa[q] * x + pb[q] * y + pc[q]))
                        if e < be:
                            be = e
                            best = q
                if best:
                    L2[y, x] = best
                    ch += 1
        L[:] = L2
        if not ch:
            break
    return L


@njit
def majority(L, m, turns):
    H, W = L.shape
    for t in range(turns):
        L2 = L.copy()
        for y in range(1, H - 1):
            for x in range(1, W - 1):
                if not m[y, x]:
                    continue
                best = L[y, x]
                bn = 0
                for a in range(9):
                    q = L[y - 1 + a // 3, x - 1 + a % 3]
                    if not q:
                        continue
                    n = 0
                    for b in range(9):
                        if L[y - 1 + b // 3, x - 1 + b % 3] == q:
                            n += 1
                    if n > bn or (n == bn and q == L[y, x]):
                        bn = n
                        best = q
                L2[y, x] = best
        L[:] = L2
    return L


t0 = time.time()
A, B, E = local(h.astype(np.float64), m, 3)
A = cv2.blur(A, (3, 3))
B = cv2.blur(B, (3, 3))
order = np.argsort(E + np.where(m > 0, 0, 99), axis=None)[: int(m.sum())]
L, pl = push(h.astype(np.float64), m, A.astype(np.float64), B.astype(np.float64), E, order, 0.42)
print("regions", len(pl), time.time() - t0)
pa, pb, pc = [np.array([0] + [q[k] for q in pl], np.float64) for k in range(3)]
area = np.array([0] + [q[3] * 0.25 for q in pl])
L = absorb(L, m, h.astype(np.float64), pa, pb, pc, area, 9.0, 40)
L = majority(L, m, 3)
ids, cn = np.unique(L[L > 0], return_counts=True)
print("kept", len(ids), (cn * 0.25).min(), np.median(cn) * 0.25)
np.savez_compressed(TMP + "regions.npz", L=L, h=h, m=m, already=already)
