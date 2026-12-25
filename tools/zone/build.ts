import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import { gzipSync } from "node:zlib";
import clip from "polygon-clipping";
import sharp from "sharp";
import { ShapeUtils, Vector2 } from "three";
import { HOURS } from "../../src/rendering/times-of-day.ts";
import { FOLDERS } from "./config.ts";
import { distSegment, inPolygon, type P } from "./geo.ts";
import { bareGround } from "./ground-photo.ts";
import { lighting } from "./lighting.ts";
import { lowObjects } from "./low-objects.ts";
import { markings } from "./markings.ts";
import { PointCloud, readPointCloud } from "./point-cloud.ts";
import { type Building3D, hollowOut, modelRoof } from "./roofs.ts";
import { download } from "./sources/cache.ts";
import { altitudes, read } from "./sources/ign.ts";
import { erase, nearWall, quays, reaches, type Structures, supports, toMap } from "./structures.ts";
import { balconies, type Neighbor, near, type Style, type Survey, sharedWall, styleOf } from "./style.ts";
import { band, canopies, detectBushes, detectTrees, type FlowerBed, plant, type Tree } from "./trees.ts";
import { findZone } from "./zone-index.ts";

const { values: a } = parseArgs({ options: { zone: { type: "string" } } });
const id = findZone(FOLDERS.output, a.zone);
const folder = path.join(FOLDERS.output, id);
const z = JSON.parse(await readFile(path.join(folder, "zone.json"), "utf8"));
const e = z.bounds;
const ORIGIN: { x: number; y: number } = z.origin;
const t0 = Date.now();
const dit = (s: string) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0)} s] ${s}`);

const dtm = await altitudes("dtm", e);
const ground = (x: number, y: number) => read(dtm, Math.min(e.xmax - 0.01, Math.max(e.xmin, x)), Math.min(e.ymax, Math.max(e.ymin + 0.01, y)));
if (!z.lidar.length) throw new Error("no LiDAR HD over this district");
const slabs = [];
for (const d of z.lidar) slabs.push((await download(d.pointCloud, { source: "pointClouds", ext: "copc.laz", delay: 1_800_000 })).bytes);
const pointCloud = await readPointCloud(slabs, e, new Set([4, 5, 6]));
dit(`${pointCloud.x.length} building and vegetation points`);

/** Whole centimeters, each value stored as the difference with the previous one on the same axis: compact JSON that any host can serve. */
const cm = (v: number[], n = 3) => {
  const r = v.map((x) => Math.round(x * 100));
  return r.map((x, i) => (i < n ? x : x - r[i - n]));
};
const output: Record<string, unknown> = { origin: ORIGIN, bounds: e };

// Hand-surveyed structures: lock, footbridge, retaining walls, surfaces.
const structures: Structures | null = JSON.parse(await readFile(path.join(FOLDERS.surveys, id, "structures.json"), "utf8").catch(() => "null"));

// Terrain at a 1 m step; hollowed out under water.
const basins: { poly: P[][]; z: number }[] = structures?.lock
  ? reaches((z.water ?? []).flat(), structures, ORIGIN)
  : (z.water ?? [])
      .flat()
      .map((poly: P[][]) => {
        const h: number[] = [];
        const xs = poly[0].map((p) => p[0]);
        const ys = poly[0].map((p) => p[1]);
        for (let x = Math.max(e.xmin, Math.min(...xs)); x < Math.min(e.xmax, Math.max(...xs)); x += 2)
          for (let y = Math.max(e.ymin, Math.min(...ys)); y < Math.min(e.ymax, Math.max(...ys)); y += 2)
            if (inPolygon([x, y], poly)) {
              const s = ground(x, y);
              if (!Number.isNaN(s)) h.push(s);
            }
        h.sort((p, q) => p - q);
        return { poly, z: h[Math.floor(h.length * 0.3)] ?? NaN };
      })
      .filter((b: any) => !Number.isNaN(b.z));
{
  const l = e.xmax - e.xmin + 1;
  const h = e.ymax - e.ymin + 1;
  const raw = (x: number, y: number) => {
    const v = [
      [-0.25, -0.25],
      [0.25, -0.25],
      [-0.25, 0.25],
      [0.25, 0.25],
    ]
      .map(([i, j]) => ground(x + i, y + j))
      .filter((s) => !Number.isNaN(s));
    return v.length ? v.reduce((p, q) => p + q) / v.length : NaN;
  };
  const alt = structures ? erase(raw, structures, ORIGIN, [0.45, 0.893]) : raw;
  const support = structures ? supports(alt, structures, ORIGIN) : [];
  const A = new Float32Array(l * h);
  const roofEdges = basins
    .flatMap((b) => b.poly.flatMap((an) => an.slice(1).map((q, i) => [an[i], q] as const)))
    .filter(
      ([p, q]) =>
        Math.max(p[0], q[0]) > e.xmin - 10 &&
        Math.min(p[0], q[0]) < e.xmax + 10 &&
        Math.max(p[1], q[1]) > e.ymin - 10 &&
        Math.min(p[1], q[1]) < e.ymax + 10,
    );
  let last = 33;
  for (let j = 0; j < h; j++)
    for (let i = 0; i < l; i++) {
      const x = e.xmin + i;
      const y = e.ymax - j;
      let s = alt(x, y);
      if (Number.isNaN(s)) s = last;
      last = s;
      const b = basins.find((q) => inPolygon([x, y], q.poly));
      const roofEdge = basins.length ? roofEdges.reduce((m, [p, q]) => Math.min(m, distSegment([x, y], p, q)), 99) : 99;
      if (roofEdge < 3) {
        // at the water's edge the quay keeps the level of the terrain slightly behind it; on the water side it extends 2 m and the renderer cuts it at the exact edge of the basin
        const quay: number[] = [];
        for (const r of [3, 4.5, 6])
          for (let k = 0; k < 12; k++) {
            const p: P = [x + Math.cos(k * 0.5236) * r, y + Math.sin(k * 0.5236) * r];
            if (basins.some((q) => inPolygon(p, q.poly)) || roofEdges.some(([u, v]) => distSegment(p, u, v) < 2.2)) continue;
            const v = alt(p[0], p[1]);
            if (!Number.isNaN(v)) quay.push(v);
          }
        quay.sort((p, q) => p - q);
        if (quay.length) s = Math.max(basins[0].z + 0.4, quay[Math.floor(quay.length * 0.5)]);
        else if (b) s = b.z + 0.4;
      } else if (b) s = b.z - 1.5;
      A[j * l + i] = s;
    }
  // The terrain model keeps bumps where it is interpolated near walls: smoothed over 5 m, away from the banks.
  for (let n = 0; n < 3; n++) {
    const B = A.slice();
    for (let j = 2; j < h - 2; j++)
      for (let i = 2; i < l - 2; i++) {
        let s = 0;
        let ok = true;
        for (let q = -2; q <= 2; q++)
          for (let k = -2; k <= 2; k++) {
            const v = B[(j + q) * l + i + k];
            s += v;
            if (Math.abs(v - B[j * l + i]) > 1.2) ok = false;
          }
        if (ok) A[j * l + i] = s / 25;
      }
  }
  // Flat areas surveyed on photos: the terrain is brought to their level, with a 2 m fade.
  for (const n of (structures?.nivelle ?? []) as { poly: P[]; z: number }[]) {
    const q = [toMap(n.poly, ORIGIN)] as P[][];
    const edge = q[0].map((c, i) => [c, q[0][(i + 1) % q[0].length]] as const);
    for (let j = 0; j < h; j++)
      for (let i = 0; i < l; i++) {
        const p: P = [e.xmin + i, e.ymax - j];
        const d = inPolygon(p, q) ? 0 : edge.reduce((m, [a, b]) => Math.min(m, distSegment(p, a, b)), 99);
        const k = Math.max(0, 1 - d / 2);
        if (k > 0) A[j * l + i] += (n.z - A[j * l + i]) * k * k * (3 - 2 * k);
      }
  }
  // At the foot of a retaining wall, nothing rises back toward the upper level.
  for (const m of support)
    for (let j = 0; j < h; j++)
      for (let i = 0; i < l; i++) {
        const k = nearWall(e.xmin + i - ORIGIN.x, ORIGIN.y - e.ymax + j, m);
        if (k.d > 7 || k.g !== m.side) continue;
        const p = m.p[k.i - 1];
        const q = m.p[k.i];
        const bottom = p[3] + (q[3] - p[3]) * k.f;
        A[j * l + i] = Math.min(A[j * l + i], bottom + 0.12 + k.d * 0.05);
      }
  // On each side of a retaining wall, the soil is flat at its own level.
  for (const m of support)
    for (let j = 0; j < h; j++)
      for (let i = 0; i < l; i++) {
        const k = nearWall(e.xmin + i - ORIGIN.x, ORIGIN.y - e.ymax + j, m);
        if (k.d > 1.75) continue;
        const p = m.p[k.i - 1];
        const q = m.p[k.i];
        const c = k.g === m.side ? 3 : 2;
        A[j * l + i] = p[c] + (q[c] - p[c]) * k.f;
      }
  if (support.length) {
    output.supports = support;
    dit(`${support.length} retaining walls, ${support.map((m) => `${m.name} ${Math.max(...m.p.map((p) => p[2] - p[3])).toFixed(1)} m`).join(", ")}`);
  }
  output.terrain = { l, h, cm: cm([...A], 1) };
}
{
  const pos: number[] = [];
  for (const b of basins) {
    const an = crop(b.poly).map((r) => r.slice(0, -1).map((p) => new Vector2(p[0] - ORIGIN.x, p[1] - ORIGIN.y)));
    const all = an.flat();
    for (const t of ShapeUtils.triangulateShape(an[0], an.slice(1))) {
      const [p, q, r] = t.map((k) => all[k]);
      const direction = (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x) > 0 ? [p, q, r] : [p, r, q];
      for (const s of direction) pos.push(s.x, b.z, -s.y);
    }
  }
  output.water = cm(pos);
  output.quays = quays(
    basins.map((b) => ({ poly: crop(b.poly), z: b.z })),
    structures,
    ORIGIN,
  );
}
if (structures) {
  const { _note, earthworks, retainingWalls, ...rest } = structures;
  void _note;
  void earthworks;
  void retainingWalls;
  output.structures = rest;
  // A path surveyed as slabs or cobbles is not a carriageway: it loses its tarmac and curbs.
  const S = (structures.surfaces ?? []).map((s) => [toMap(s.poly, ORIGIN)]);
  const within = (p: P) => S.some((q) => inPolygon(p, q) || q[0].some((c, i) => distSegment(p, c, q[0][(i + 1) % q[0].length]) < 1.6));
  output.pedestrianAreas = z.roads.flatMap((r: any, i: number) => {
    const e2 = r.pts.filter((p: P) => p[0] > e.xmin && p[0] < e.xmax && p[1] > e.ymin && p[1] < e.ymax);
    return r.level === 0 && e2.length > 1 && e2.filter(within).length > e2.length * 0.6 ? [i] : [];
  });
}

function crop(poly: P[][]): P[][] {
  const c = [
    [
      [e.xmin, e.ymin],
      [e.xmax, e.ymin],
      [e.xmax, e.ymax],
      [e.xmin, e.ymax],
      [e.xmin, e.ymin],
    ],
  ];
  return (clip.intersection([poly as any], [c as any]) as any)[0] ?? poly;
}
const roofBatches: { b: number; n: number }[] = [];
const roofings: number[][] = [];
const roofs: number[] = [];
const setbacks: number[] = [];
const batches: number[][] = [];
const panels: number[][] = [];
const balcony: number[][] = [];
// Photo surveys, then a style derived from the IGN attributes. Shops: real OpenStreetMap points.
const surveys: Record<string, Survey> = JSON.parse(await readFile(path.join(FOLDERS.surveys, id, "facades.json"), "utf8").catch(() => "{}"));
const stores: P[] = z.osm
  .filter((o: any) => o.pts.length === 1 && (o.tags.shop || /restaurant|cafe|bar|fast_food|pharmacy|bank/.test(o.tags.amenity ?? "")))
  .map((o: any) => o.pts[0]);
const styles: (Style | null)[] = [];
const progress = { lidar: 0, bdtopo: 0, none: 0 };
const offsets: { id: string; bdtopo: number | null; lidar: number }[] = [];
/** Hand-surveyed roof terrace: LiDAR height, no detected faces. */
const withoutPoints = new PointCloud(e, { x: [], y: [], z: [], c: [] });
const replaced = new Set([structures?.lock?.cabin.building]);
const models: Building3D[][] = z.buildings.map((b: any) =>
  (replaced.has(b.id) ? [] : b.polys)
    .filter((p: P[][]) => {
      const c = p[0][0];
      return c[0] >= e.xmin && c[0] <= e.xmax && c[1] >= e.ymin && c[1] <= e.ymax;
    })
    .map((p: P[][]) => {
      const flat = surveys[b.id]?.roof;
      const m = modelRoof(p, flat ? withoutPoints : pointCloud, ground, flat ?? b.height ?? b.lidar?.median ?? null, ORIGIN);
      if (flat) m.source = "lidar";
      return m;
    }),
);
// Typed twice because z is not: Neighbor[] checks the readers, the return type checks the object built here.
const neighbors: Neighbor[] = z.buildings.map((b: any, i: number): Neighbor => {
  const c = b.polys.flatMap((p: P[][]) => p[0]);
  const xs = c.map((p: P) => p[0]);
  const ys = c.map((p: P) => p[1]);
  return {
    i,
    polys: b.polys,
    h: Math.max(0, ...models[i].map((m) => (m.source === "none" ? 0 : m.ridge - 1))),
    box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)],
  };
});
z.buildings.forEach((b: any, i: number) => {
  let style: Style | null = null;
  for (const r of models[i]) {
    progress[r.source]++;
    if (r.source === "none") continue;
    offsets.push({ id: b.id, bdtopo: b.height, lidar: +r.ridge.toFixed(1) });
    const hs = r.panels.map((panel) => Math.min(panel.hA, panel.hB)).sort((p, q) => p - q);
    const eaves = hs[hs.length >> 1] ?? 3;
    style ??= styleOf(b, eaves, r.ridge - eaves < 1.6, surveys[b.id]);
    // Set-back top floor: the roof stops at the wall, behind the terrace
    const holes: P[][] = (surveys[b.id]?.compositions ?? [])
      .filter((c) => c.insets)
      .flatMap((c) => {
        const q = r.panels
          .filter(
            (panel) =>
              Math.abs(panel.L - (c.length ?? panel.L)) < 1 &&
              Math.cos(Math.atan2(panel.b[1] - panel.a[1], panel.a[0] - panel.b[0]) - (c.heading * Math.PI) / 180) > 0.94,
          )
          .sort((panel, panel2) => panel.s - panel2.s);
        if (!q.length) return [];
        const A = q[0].a;
        const B = q[q.length - 1].b;
        const L = Math.hypot(B[0] - A[0], B[1] - A[1]);
        const dx = (B[0] - A[0]) / L;
        const dz = (A[1] - B[1]) / L;
        const P0 = (u: number, d: number): P => [A[0] - ORIGIN.x + dx * u - dz * d, ORIGIN.y - A[1] + dz * u + dx * d];
        return c.insets!.map(([u0, u1, d]) => [P0(u0, 1), P0(u1, 1), P0(u1, -d), P0(u0, -d)]);
      });
    if (holes.length) r.roof.pos = hollowOut(r.roof.pos, holes);
    if (surveys[b.id]?.roofing)
      roofings.push([roofs.length / 3, (roofs.length + r.roof.pos.length) / 3, parseInt(surveys[b.id].roofing!.slice(1), 16)]);
    {
      const c = surveys[b.id]?.lowRoofing;
      const q = r.roof.pos;
      if (c)
        for (let k = 0; k < q.length; k += 9)
          if (Math.max(q[k + 1], q[k + 4], q[k + 7]) < c.under)
            roofings.push([(roofs.length + k) / 3, (roofs.length + k + 9) / 3, parseInt(c.tint.slice(1), 16)]);
    }
    roofBatches.push({ b: i, n: r.roof.pos.length / 9 });
    for (const v of r.roof.pos) roofs.push(v);
    for (const v of r.wall.pos) setbacks.push(v);
    batches.push([i, r.wall.pos.length / 3]);
    for (const panel of r.panels) {
      const shop = (style.style === 1 || style.style === 2 || style.style === 4) && (near(panel, stores, 7) || (style.shop && panel.L > 5));
      panels.push(
        [
          i,
          panel.a[0] - ORIGIN.x,
          ORIGIN.y - panel.a[1],
          panel.b[0] - ORIGIN.x,
          ORIGIN.y - panel.b[1],
          panel.ground,
          panel.hA,
          panel.hB,
          panel.s,
          panel.L,
          sharedWall(panel, i, neighbors),
        ]
          .map((v, k) => (k ? Math.round(v * 100) : v))
          .concat(shop ? 1 : 0),
      );
      if (sharedWall(panel, i, neighbors) < 1)
        for (const q of balconies(panel, style, surveys[b.id], ORIGIN, i)) balcony.push(q.map((v, k) => (k < 6 ? +v.toFixed(2) : v)));
    }
  }
  styles.push(style);
});
output.roofings = roofings;
output.compositions = Object.fromEntries(
  z.buildings.flatMap((b: any, i: number) =>
    surveys[b.id]?.compositions ? [[i, surveys[b.id].compositions!.map(({ assumed: _, ...c }) => c)]] : [],
  ),
);
output.photoFacades = z.buildings.flatMap((b: any) =>
  (surveys[b.id]?.photos ?? []).map((p) => ({
    ...p,
    y: Math.round(Math.min(ground(p.a[0] + ORIGIN.x, ORIGIN.y - p.a[1]), ground(p.b[0] + ORIGIN.x, ORIGIN.y - p.b[1])) * 100) / 100,
  })),
);
Object.assign(output, {
  roofs: cm(roofs),
  setbacks: cm(setbacks),
  batches,
  panels,
  balconies: balcony,
  styles: styles.map(
    (style, i) =>
      style && [
        style.style,
        style.storey,
        style.baySpan,
        style.seed,
        style.wall,
        style.accent,
        ...(surveys[z.buildings[i].id]?.materialMap ? [surveys[z.buildings[i].id].materialMap] : []),
      ],
  ),
});
dit(
  `buildings: ${progress.lidar} LiDAR roofs, ${progress.bdtopo} at BD TOPO height, ${progress.none} without a height (not built); ${(roofs.length + setbacks.length) / 9 + panels.length * 2} triangles, ${balcony.length} balconies`,
);

// LiDAR trees that are gone from recent photos
const missing = ((structures as any)?.missing ?? []) as { p: P; note: string }[];
const trees = detectTrees(pointCloud, ground).filter(
  (tree) =>
    !missing.some((q) => Math.hypot(tree.x - ORIGIN.x - q.p[0], ORIGIN.y - tree.y - q.p[1]) < 1.5) &&
    !Number.isNaN(tree.ground) &&
    !z.buildings.some((b: any) => b.polys.some((p: P[][]) => inPolygon([tree.x, tree.y], p))),
);
const built = (x: number, y: number) =>
  neighbors.some((v) => x >= v.box[0] && x <= v.box[2] && y >= v.box[1] && y <= v.box[3] && v.polys.some((p) => inPolygon([x, y], p)));
const flowerBeds: FlowerBed[] = [
  ...(((structures as any)?.flowerBeds ?? []) as FlowerBed[]),
  ...((structures?.hedges ?? []) as any[])
    .filter((h) => h.type === "shrubs")
    .map((h): FlowerBed => ({ poly: band(h.pts, h.l * 0.82), h: [h.h * 0.86, h.h * 1.08], ra: 0.36, stride: 0.36 })),
];
const saplings = flowerBeds
  .flatMap((m) =>
    plant(m).map(([x, z, h, r]) => {
      const s = ground(x + ORIGIN.x, ORIGIN.y - z) + (m.top ?? 0);
      return [x, s, z, h, r];
    }),
  )
  .filter((p) => !Number.isNaN(p[1]));
const bushes = detectBushes(pointCloud, ground, trees, built).filter(
  ([x, y]) =>
    !missing.some((q) => Math.hypot(x - ORIGIN.x - q.p[0], ORIGIN.y - y - q.p[1]) < 1.1) &&
    !saplings.some((p) => Math.hypot(p[0] - x + ORIGIN.x, p[2] - ORIGIN.y + y) < 1),
);
const rounded = (v: number) => +v.toFixed(2);
// Trees seen on recent photos and smaller, or missing, when the LiDAR flew over
const surveys2 = ((structures as any)?.trees ?? []) as { p: P; h: number; r: number; base: number; species?: number }[];
const speciesList = ((structures as any)?.speciesList ?? []) as { p: P; species: number }[];
const nearest = (tree: Tree, p: P, d: number) => Math.hypot(tree.x - ORIGIN.x - p[0], ORIGIN.y - tree.y - p[1]) < d;
for (const q of surveys2) {
  for (let k = trees.length - 1; k >= 0; k--) if (nearest(trees[k], q.p, Math.max(1.5, q.r * 0.6))) trees.splice(k, 1);
  trees.push({
    x: q.p[0] + ORIGIN.x,
    y: ORIGIN.y - q.p[1],
    ground: +ground(q.p[0] + ORIGIN.x, ORIGIN.y - q.p[1]).toFixed(2),
    h: q.h,
    r: q.r,
    base: q.base,
  });
}
const nRel = trees.length - surveys2.length;
const crowns = canopies(pointCloud, ground, trees.slice(0, nRel));
for (const _ of surveys2) {
  crowns.n.push(0);
  crowns.v.push(0);
}
const species = (tree: Tree, k: number) => (k >= nRel ? surveys2[k - nRel].species : speciesList.find((q) => nearest(tree, q.p, 2.5))?.species) ?? -1;
const green = {
  trees: trees.map((tree, k) =>
    [tree.x - ORIGIN.x, tree.ground, ORIGIN.y - tree.y, tree.h, tree.r, tree.base, species(tree, k), crowns.n[k] ? k : -1].map(rounded),
  ),
  canopies: crowns,
  bushes: [...bushes.map(([x, y, s, h]) => [x - ORIGIN.x, s, ORIGIN.y - y, h]), ...saplings].map((b) => b.map(rounded)),
};
await writeFile(path.join(folder, "trees.json"), JSON.stringify(green));
await writeFile(path.join(folder, "volumes.json"), JSON.stringify({ progress, offsets }));
dit(
  `canopies: ${crowns.n.reduce((a, b) => a + b, 0)} LiDAR cells for ${crowns.n.filter((x) => x).length} trees, ${crowns.n.filter((x) => !x).length} assumed silhouettes`,
);
dit(
  `${trees.length} trees (${missing.length} gone ones dropped, ${surveys2.length} surveyed on photos), ${bushes.length} m2 of hedges and bushes, ${saplings.length} shrubs in ${flowerBeds.length} surveyed flower beds`,
);
// Pits of the trees planted in the parking strip of a hand-drawn carriageway.
{
  const f = structures?.pits as { side: number; x: number[]; z: number[] } | undefined;
  const C = ((structures?.carriageways ?? []) as { poly: [number, number][] }[]).map((c) => [toMap(c.poly, ORIGIN)]);
  const I = ((structures?.islands ?? []) as { poly: [number, number][] }[]).map((c) => [toMap(c.poly, ORIGIN)]);
  if (f)
    output.pits = green.trees
      .filter(
        ([x, , z2]) =>
          x > f.x[0] &&
          x < f.x[1] &&
          z2 > f.z[0] &&
          z2 < f.z[1] &&
          C.some((c) => inPolygon([x + ORIGIN.x, ORIGIN.y - z2], c)) &&
          !I.some((c) => inPolygon([x + ORIGIN.x, ORIGIN.y - z2], c)),
      )
      .map(([x, , z2]) => [x, z2, 1.65, f.side]);
}

// Parked cars and walls, seen by the LiDAR less than 3 m above the ground.
{
  const bottom = await readPointCloud(slabs, e, new Set([1]));
  const l1 = (a: P[]) => a.slice(1).map((q, i) => [a[i], q] as const);
  const inBuilding = (x: number, y: number) => built(x, y) || built(x + 0.45, y) || built(x - 0.45, y) || built(x, y + 0.45) || built(x, y - 0.45);
  const lanes = [
    ...z.roads.filter((r: any) => !/sentier|escalier|cyclable|pi[ée]ton/i.test(r.nature ?? "")).map((r: any) => r.pts),
    ...z.osm
      .filter((o: any) => /^(service|residential|tertiary|secondary|primary|living_street|unclassified)$/.test(o.tags.highway ?? ""))
      .map((o: any) => o.pts),
  ].flatMap(l1);
  const parkingLots: P[][] = z.osm.filter((o: any) => o.tags.amenity === "parking" && o.pts.length > 3).map((o: any) => o.pts);
  const drivable = (p: P) =>
    lanes.some(([s, t]) => distSegment(p, s, t) < 8) ||
    parkingLots.some((q) => inPolygon(p, [q]) || l1(q).some(([s, t]) => distSegment(p, s, t) < 4));
  const im = await sharp(path.join(folder, "ortho.webp"))
    .raw()
    .toBuffer({ resolveWithObject: true })
    .catch(() => null);
  const green = (x: number, y: number) => {
    if (!im) return false;
    const i = Math.floor(((x - e.xmin) / (e.xmax - e.xmin)) * im.info.width);
    const j = Math.floor(((e.ymax - y) / (e.ymax - e.ymin)) * im.info.height);
    const k = (j * im.info.width + i) * im.info.channels;
    const [R, V, B] = [im.data[k], im.data[k + 1], im.data[k + 2]];
    return V > R * 1.06 && V > B * 1.02;
  };
  const shelters: P[] = z.osm
    .filter((o: any) => o.tags.highway === "bus_stop" || o.tags.public_transport === "platform" || o.tags.shelter)
    .flatMap((o: any) => o.pts);
  const water = (p: P) => basins.some((b) => inPolygon(p, b.poly));
  const r = lowObjects(bottom, ground, inBuilding, z.roads, shelters, drivable, green);
  const c = (v: number) => Math.round(v * 100) / 100;
  output.cars = r.parked.filter((v) => !water([v.x, v.y])).map((v) => [c(v.x - ORIGIN.x), c(ORIGIN.y - v.y), c(-v.heading), c(v.h)]); // A wall never blocks a street or a path: 2 to 4 m opening at each crossing.
  const pass = [
    ...z.roads.flatMap((r: any) => l1(r.pts).map(([s, t]) => ({ s, t, w: Math.max(3, (r.width ?? 4) / 2 + 0.8) }))),
    ...z.osm
      .filter((o: any) => o.tags.highway && o.pts.length > 1)
      .flatMap((o: any) => l1(o.pts).map(([s, t]) => ({ s, t, w: /footway|path|cycleway|steps|pedestrian/.test(o.tags.highway) ? 1.4 : 2.4 }))),
    ...z.osm.filter((o: any) => o.tags.railway === "tram" && o.pts.length > 1).flatMap((o: any) => l1(o.pts).map(([s, t]) => ({ s, t, w: 2.4 }))),
  ] as { s: P; t: P; w: number }[];
  output.lowWalls = r.lowWalls
    .filter((m) => !water(m.a) && !water(m.b))
    .flatMap((m) => {
      const dx = m.b[0] - m.a[0];
      const dy = m.b[1] - m.a[1];
      const L = Math.hypot(dx, dy);
      const n = Math.ceil(L / 0.4);
      const good = Array.from({ length: n + 1 }, (_, i) => {
        const p: P = [m.a[0] + (dx * i) / n, m.a[1] + (dy * i) / n];
        return !pass.some((q) => distSegment(p, q.s, q.t) < q.w);
      });
      const l: number[][] = [];
      for (let i = 0; i <= n; i++) {
        if (!good[i]) continue;
        let j = i;
        while (j < n && good[j + 1]) j++;
        if (((j - i) * L) / n > 1.4)
          l.push(
            [
              m.a[0] + (dx * i) / n - ORIGIN.x,
              ORIGIN.y - m.a[1] - (dy * i) / n,
              m.a[0] + (dx * j) / n - ORIGIN.x,
              ORIGIN.y - m.a[1] - (dy * j) / n,
              m.h,
            ].map(c),
          );
        i = j;
      }
      return l;
    });
  // A lone stretch is not a fence: it must be long, or attached to a building or another wall.
  {
    const M = output.lowWalls as number[][];
    const stuck = (x: number, y: number, k: number) =>
      [0, 1, 2, 3, 4, 5, 6, 7].some((q) => built(x + ORIGIN.x + Math.cos(q * 0.785) * 1.1, ORIGIN.y - y + Math.sin(q * 0.785) * 1.1)) ||
      M.some(
        (m, i) =>
          i !== k && Math.min(Math.hypot(m[0] - x, m[1] - y), Math.hypot(m[2] - x, m[3] - y), distSegment([x, y], [m[0], m[1]], [m[2], m[3]])) < 1.1,
      );
    output.lowWalls = M.filter((m, k) => {
      const L = Math.hypot(m[0] - m[2], m[1] - m[3]);
      const n = (stuck(m[0], m[1], k) ? 1 : 0) + (stuck(m[2], m[3], k) ? 1 : 0);
      const p: P = [(m[0] + m[2]) / 2 + ORIGIN.x, ORIGIN.y - (m[1] + m[3]) / 2];
      return !shelters.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 8) && (L > 9 || (n === 1 && L > 4) || (n === 2 && L > 2));
    });
  }
  dit(
    `${(output.cars as any[]).length} parked cars and ${(output.lowWalls as any[]).length} walls or fences read from the LiDAR (${r.moving.length} cars were moving that day, not kept)`,
  );
}

// Photo of the bare ground and real road markings, taken from the aerial photo.
{
  const dsm = await altitudes("dsm", e).catch(() => null);
  const lanes = z.roads
    .filter((r: any) => r.level === 0 && !/sentier|escalier|cyclable|empierr/i.test(r.nature ?? ""))
    .map((r: any) => ({ pts: r.pts, width: Math.max(3.4, Math.min(18, (r.width ?? 4) + (r.direction === "Double sens" ? 1.6 : 1))) }));
  const m = await markings(path.join(folder, "ortho.webp"), e, lanes).catch(() => []);
  const X = e.xmin - ORIGIN.x;
  const Z = ORIGIN.y - e.ymax;
  const c = (v: number) => Math.round(v * 100) / 100;
  output.marks = m.map(([a, b, d, f, w, n]) => [c(a + X), c(b + Z), c(d + X), c(f + Z), w, n]);
  dit(
    `${m.filter((t) => t[5] === 2).length} pedestrian crossing stripes and ${m.filter((t) => t[5] !== 2).length} paint lines read from the aerial photo`,
  );
  if (dsm) {
    const s = await bareGround(
      path.join(folder, "ortho.webp"),
      e,
      (x, y) => read(dsm, x, y),
      (x, y) => read(dtm, x, y),
      lanes,
      (p) => basins.some((b) => inPolygon(p, b.poly)),
      path.join(folder, "ground.webp"),
    );
    dit(`ground photo without shadows or cars: sun found at ${s.azimuth}°, ${s.height}° above the horizon (${(s.bytes / 1024).toFixed(0)} KB)`);
  }
}
// Sky light and bounces, computed once and for all for each time of day.
{
  const l = e.xmax - e.xmin + 1;
  const h = e.ymax - e.ymin + 1;
  const cu = (output.terrain as { cm: number[] }).cm;
  const S = new Float32Array(l * h);
  let s = 0;
  cu.forEach((v, k) => {
    s += v;
    S[k] = s / 100;
  });
  const im = await sharp(path.join(folder, "ground.webp"))
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true })
    .catch(() => null);
  // Square pits at the foot of trees planted in hard ground: no source describes them, they are assumed (see FIDELITY.md).
  {
    const bare = await sharp(path.join(folder, "ground.webp"))
      .raw()
      .toBuffer({ resolveWithObject: true })
      .catch(() => null);
    if (bare) {
      const already = (output.pits ?? []) as number[][];
      const polys = [
        ...((structures?.surfaces ?? []) as { poly: P[] }[]),
        ...((structures?.islands ?? []) as { poly: P[] }[]),
        ...((structures?.carriageways ?? []) as { poly: P[] }[]),
      ].map((s) => [toMap(s.poly, ORIGIN)]);
      const axes = z.roads
        .filter((r: any) => !/sentier|escalier/i.test(r.nature ?? ""))
        .flatMap((r: any) => r.pts.slice(1).map((q: P, i: number) => ({ a: r.pts[i] as P, b: q, l: (r.width ?? 4) / 2 })));
      const grass = (x: number, y: number) => {
        let s = 0;
        for (let k = 0; k < 9; k++) {
          const i = Math.max(
            0,
            Math.min(bare.info.width - 1, Math.floor(((x + ((k % 3) - 1) * 0.6 - e.xmin) / (e.xmax - e.xmin)) * bare.info.width)),
          );
          const j = Math.max(
            0,
            Math.min(bare.info.height - 1, Math.floor(((e.ymax - y + (Math.floor(k / 3) - 1) * 0.6) / (e.ymax - e.ymin)) * bare.info.height)),
          );
          const o = (j * bare.info.width + i) * bare.info.channels;
          const [r, v, b] = [0, 1, 2].map((q) => (bare.data[o + q] / 255) ** 2.2);
          s += v - Math.max(r, b * 1.02) > 0.012 ? 1 : 0;
        }
        return s / 9;
      };
      const f = trees.flatMap((tree) => {
        const p: P = [tree.x, tree.y];
        const near = axes.map((s: any) => ({ s, d: distSegment(p, s.a, s.b) })).sort((q: any, w: any) => q.d - w.d)[0];
        if (
          tree.h < 3.2 ||
          !near ||
          near.d > 26 ||
          near.d < near.s.l + 0.6 ||
          grass(...p) > 0.3 ||
          polys.some((q) => inPolygon(p, q)) ||
          [
            [1.1, 0],
            [-1.1, 0],
            [0, 1.1],
            [0, -1.1],
          ].some(([a2, b2]) => built(tree.x + a2, tree.y + b2))
        )
          return [];
        const x = rounded(tree.x - ORIGIN.x);
        const z2 = rounded(ORIGIN.y - tree.y);
        return already.some((g) => Math.hypot(g[0] - x, g[1] - z2) < 2)
          ? []
          : [[x, z2, rounded(Math.atan2(near.s.a[1] - near.s.b[1], near.s.b[0] - near.s.a[0])), 1.5]];
      });
      output.pits = [...already, ...f];
      dit(`${f.length} tree pits assumed on hard ground, ${already.length} surveyed on the carriageway`);
    }
  }
  const brightness = (i: number, j: number): [number, number, number] => {
    if (!im) return [110, 106, 100];
    const a = Math.min(im.info.width - 1, Math.floor((i / (l - 1)) * im.info.width));
    const b = Math.min(im.info.height - 1, Math.floor((j / (h - 1)) * im.info.height));
    const k = (b * im.info.width + a) * 3;
    return [im.data[k], im.data[k + 1], im.data[k + 2]];
  };
  output.lighting = await lighting(
    {
      X0: e.xmin - ORIGIN.x,
      Z0: ORIGIN.y - e.ymax,
      l,
      h,
      ground: S,
      roofs,
      batches: roofBatches,
      colors: styles.map((style) => (style ? ([1, 3, 5].map((k) => parseInt(style.wall.slice(k, k + 2), 16)) as [number, number, number]) : null)),
      trees: green.trees,
      bushes: green.bushes,
      brightness,
    },
    HOURS,
    "public/materials",
    folder,
    dit,
  );
}

const text = JSON.stringify(output);
await writeFile(path.join(folder, "city.json"), text);
dit(`city.json: ${(text.length / 1e6).toFixed(2)} MB, ${(gzipSync(text).length / 1e6).toFixed(2)} MB once compressed by the server`);
