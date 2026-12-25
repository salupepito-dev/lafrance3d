import sharp from "sharp";
import type { Bounds, P } from "./geo.ts";

/** Aerial photo of the bare ground, 2.5 points per meter: cast shadows lifted, roofs, trees and cars erased then filled with the ground around them. The shadow is computed on the LiDAR surface model, for the sun that best explains the photo. */
export async function bareGround(
  photo: string,
  bounds: Bounds,
  dsm: (x: number, y: number) => number,
  dtm: (x: number, y: number) => number,
  carriageways: { pts: P[]; width: number }[],
  water: (p: P) => boolean,
  output: string,
) {
  const px = 2.5;
  const W = Math.round((bounds.xmax - bounds.xmin) * px);
  const H = Math.round((bounds.ymax - bounds.ymin) * px);
  const n = W * H;
  const { data } = await sharp(photo).removeAlpha().resize(W, H, { kernel: "cubic" }).raw().toBuffer({ resolveWithObject: true });
  const lin = Float32Array.from({ length: 256 }, (_, i) => (i / 255) ** 2.2);
  const S = new Float32Array(n);
  const T = new Float32Array(n);
  let der = 33;
  for (let j = 0, k = 0; j < H; j++)
    for (let i = 0; i < W; i++, k++) {
      const x = Math.min(bounds.xmax - 0.02, bounds.xmin + (i + 0.5) / px);
      const y = Math.max(bounds.ymin + 0.02, bounds.ymax - (j + 0.5) / px);
      const t = dtm(x, y);
      const s = dsm(x, y);
      T[k] = Number.isNaN(t) ? der : t;
      der = T[k];
      S[k] = Number.isNaN(s) ? T[k] : s;
    }
  const top = new Uint8Array(n);
  for (let k = 0; k < n; k++) if (S[k] - T[k] > 0.7) top[k] = 1;
  const lightmap = (k: number) => (data[k * 3] + data[k * 3 + 1] * 2 + data[k * 3 + 2]) / 4;
  /** Nothing stands above it, so a ray that rises past it reaches the sun, whatever the altitude of the district. */
  const highest = S.reduce((a, b) => Math.max(a, b));
  /** Is the point in the shadow of an obstacle, for a given sun? */
  const shadow = (i: number, j: number, az: number, el: number) => {
    const dx = Math.sin(az);
    const dy = -Math.cos(az);
    const t = Math.tan(el) / px;
    const z0 = S[j * W + i] + 0.35;
    for (let r = 2; r < 220; r += r < 40 ? 1 : 2) {
      const a = Math.round(i + dx * r);
      const b = Math.round(j + dy * r);
      if (a < 0 || b < 0 || a >= W || b >= H) return false;
      const z = z0 + r * t;
      if (z > highest) return false;
      if (S[b * W + a] > z) return true;
    }
    return false;
  };
  const scl: number[] = [];
  for (let j = 40; j < H - 40; j += 9)
    for (let i = 40; i < W - 40; i += 9) {
      const k = j * W + i;
      if (!top[k] && !water([bounds.xmin + i / px, bounds.ymax - j / px])) scl.push(k);
    }
  const note = (az: number, el: number) => {
    let a = 0;
    let na = 0;
    let b = 0;
    let nb = 0;
    for (const k of scl) {
      const l = Math.log(lightmap(k) + 8);
      if (shadow(k % W, (k / W) | 0, az, el)) {
        a += l;
        na++;
      } else {
        b += l;
        nb++;
      }
    }
    return na > 30 && nb > 30 ? (b / nb - a / na) * Math.sqrt((na / scl.length) * (nb / scl.length)) : -1;
  };
  let m = { v: -1, az: 3, el: 1 };
  for (let az = 100; az <= 260; az += 10)
    for (let el = 24; el <= 64; el += 5) {
      const v = note((az * Math.PI) / 180, (el * Math.PI) / 180);
      if (v > m.v) m = { v, az, el };
    }
  for (const d of [4, 2, 1])
    for (let q = 0; q < 2; q++)
      for (const [a, b] of [
        [d, 0],
        [-d, 0],
        [0, d],
        [0, -d],
      ]) {
        const v = note(((m.az + a) * Math.PI) / 180, ((m.el + b) * Math.PI) / 180);
        if (v > m.v) m = { v, az: m.az + a, el: m.el + b };
      }
  const om = new Uint8Array(n);
  const az = (m.az * Math.PI) / 180;
  const el = (m.el * Math.PI) / 180;
  for (let j = 0; j < H; j++)
    for (let i = 0; i < W; i++) {
      const k = j * W + i;
      if (!top[k] && shadow(i, j, az, el)) om[k] = 1;
    }
  // Ratio between full sun and shadow, measured on each side of shadow edges
  const ratio: number[][] = [[], [], []];
  for (let j = 12; j < H - 12; j += 2)
    for (let i = 12; i < W - 12; i += 2) {
      const k = j * W + i;
      if (!om[k] || top[k]) continue;
      for (const [a, b] of [
        [7, 0],
        [-7, 0],
        [0, 7],
        [0, -7],
      ]) {
        const q = k + b * W + a;
        const r = k + (((b * 4) / 7) | 0) * W + (((a * 4) / 7) | 0);
        if (om[q] || top[q] || top[r] || om[k - b * W - a] === 0) continue;
        for (let c = 0; c < 3; c++) ratio[c].push(lin[data[q * 3 + c]] / Math.max(0.002, lin[data[k * 3 + c]]));
        break;
      }
    }
  const med = (v: number[]) => {
    v.sort((a, b) => a - b);
    return v[v.length >> 1] ?? 3;
  };
  const R = ratio.map((v) => Math.min(7, Math.max(1.4, med(v))));
  // Unknowns: obstacles and their surroundings, soft shadow edges
  const dilate = (s: Uint8Array, r: number) => {
    const a = new Uint8Array(n);
    const b = new Uint8Array(n);
    for (let j = 0; j < H; j++) {
      let d = 1e9;
      for (let i = 0; i < W; i++) {
        d = s[j * W + i] ? 0 : d + 1;
        if (d <= r) a[j * W + i] = 1;
      }
      d = 1e9;
      for (let i = W - 1; i >= 0; i--) {
        d = s[j * W + i] ? 0 : d + 1;
        if (d <= r) a[j * W + i] = 1;
      }
    }
    for (let i = 0; i < W; i++) {
      let d = 1e9;
      for (let j = 0; j < H; j++) {
        d = a[j * W + i] ? 0 : d + 1;
        if (d <= r) b[j * W + i] = 1;
      }
      d = 1e9;
      for (let j = H - 1; j >= 0; j--) {
        d = a[j * W + i] ? 0 : d + 1;
        if (d <= r) b[j * W + i] = 1;
      }
    }
    return b;
  };
  const inv = (s: Uint8Array) => s.map((v) => 1 - v);
  const H2 = dilate(top, 3);
  const edgeO = (() => {
    const a = dilate(om, 2);
    const b = dilate(inv(om) as Uint8Array, 1);
    return a.map((v, k) => (v && b[k] ? 1 : 0));
  })();
  const C = new Float32Array(n * 3);
  const P0 = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    if (H2[k] || edgeO[k]) continue;
    P0[k] = om[k] ? 0.55 : 1;
    for (let c = 0; c < 3; c++) C[k * 3 + c] = Math.min(0.9, lin[data[k * 3 + c]] * (om[k] ? R[c] : 1));
    if (om[k]) C[k * 3 + 2] = Math.min(C[k * 3 + 2], (C[k * 3] + C[k * 3 + 1]) * 0.525);
  }
  // On the carriageway and everywhere else, the median erases cars and markings, which are redrawn for real
  const road = new Uint8Array(n);
  for (const { pts, width } of carriageways)
    for (let i = 1; i < pts.length; i++) {
      const w = (width / 2 + 1) * px;
      const ax = (pts[i - 1][0] - bounds.xmin) * px;
      const ay = (bounds.ymax - pts[i - 1][1]) * px;
      const bx = (pts[i][0] - bounds.xmin) * px;
      const by = (bounds.ymax - pts[i][1]) * px;
      const dx = bx - ax;
      const dy = by - ay;
      const l2 = dx * dx + dy * dy || 1;
      for (let y = Math.max(0, Math.floor(Math.min(ay, by) - w)); y <= Math.min(H - 1, Math.max(ay, by) + w); y++)
        for (let x = Math.max(0, Math.floor(Math.min(ax, bx) - w)); x <= Math.min(W - 1, Math.max(ax, bx) + w); x++) {
          const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2));
          if ((x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2 < w * w) road[y * W + x] = 1;
        }
    }
  const Q = new Float32Array(n * 3);
  const PQ = new Float32Array(n);
  const tri: number[] = [];
  for (let j = 0; j < H; j++)
    for (let i = 0; i < W; i++) {
      const k = j * W + i;
      const r = road[k] ? 7 : 2;
      const stride = road[k] ? 2 : 1;
      tri.length = 0;
      for (let b = -r; b <= r; b += stride)
        for (let a = -r; a <= r; a += stride) {
          const x = i + a;
          const y = j + b;
          if (x < 0 || y < 0 || x >= W || y >= H) continue;
          const q = y * W + x;
          if (P0[q] > 0 && road[q] === road[k]) tri.push(Math.round((C[q * 3] + 2 * C[q * 3 + 1] + C[q * 3 + 2]) * 1e4) * 4194304 + q);
        }
      if (tri.length < 4) continue;
      tri.sort((a, b) => a - b);
      const m0 = tri.length >> 1;
      const a0 = Math.max(0, m0 - (tri.length >> 3));
      const a1 = Math.min(tri.length, m0 + (tri.length >> 3) + 1);
      let s = 0;
      for (let q = a0; q < a1; q++) {
        const o = tri[q] % 4194304;
        for (let c = 0; c < 3; c++) Q[k * 3 + c] += C[o * 3 + c];
        s++;
      }
      for (let c = 0; c < 3; c++) Q[k * 3 + c] /= s;
      PQ[k] = P0[k] || 0.12;
    }
  // Pyramid filling: holes take the average of the nearest grounds
  const lvl: { w: number; h: number; c: Float32Array; p: Float32Array }[] = [{ w: W, h: H, c: Q, p: PQ }];
  while (Math.min(lvl[lvl.length - 1].w, lvl[lvl.length - 1].h) > 4) {
    const A = lvl[lvl.length - 1];
    const w = A.w >> 1;
    const h = A.h >> 1;
    const c = new Float32Array(w * h * 3);
    const p = new Float32Array(w * h);
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        let s = 0;
        const k = j * w + i;
        for (const [a, b] of [
          [0, 0],
          [1, 0],
          [0, 1],
          [1, 1],
        ]) {
          const q = (j * 2 + b) * A.w + i * 2 + a;
          const v = A.p[q];
          s += v;
          for (let d = 0; d < 3; d++) c[k * 3 + d] += A.c[q * 3 + d] * v;
        }
        if (s) for (let d = 0; d < 3; d++) c[k * 3 + d] /= s;
        p[k] = Math.min(1, s);
      }
    lvl.push({ w, h, c, p });
  }
  for (let l = lvl.length - 2; l >= 0; l--) {
    const A = lvl[l];
    const B = lvl[l + 1];
    for (let j = 0; j < A.h; j++)
      for (let i = 0; i < A.w; i++) {
        const k = j * A.w + i;
        const p = Math.min(1, A.p[k]);
        if (p > 0.98) continue;
        const x = Math.max(0, Math.min(B.w - 1.001, (i - 0.5) / 2));
        const y = Math.max(0, Math.min(B.h - 1.001, (j - 0.5) / 2));
        const a = x | 0;
        const b = y | 0;
        const f = x - a;
        const g = y - b;
        const a1 = Math.min(B.w - 1, a + 1);
        const b1 = Math.min(B.h - 1, b + 1);
        for (let d = 0; d < 3; d++) {
          const v =
            (B.c[(b * B.w + a) * 3 + d] * (1 - f) + B.c[(b * B.w + a1) * 3 + d] * f) * (1 - g) +
            (B.c[(b1 * B.w + a) * 3 + d] * (1 - f) + B.c[(b1 * B.w + a1) * 3 + d] * f) * g;
          A.c[k * 3 + d] = A.c[k * 3 + d] * p + v * (1 - p);
        }
        A.p[k] = 1;
      }
  }
  const o = Buffer.alloc(n * 3);
  for (let k = 0; k < n * 3; k++) o[k] = Math.round(255 * Math.min(1, Math.max(0, Q[k])) ** (1 / 2.2));
  const f = await sharp(o, { raw: { width: W, height: H, channels: 3 } })
    .webp({ quality: 84, effort: 5 })
    .toFile(output);
  return { azimuth: m.az, height: m.el, gear: R.map((v) => +v.toFixed(2)), bytes: f.size };
}
