import { dist, distSegment, inPolygon, type P } from "./geo.ts";
import type { Panel } from "./roofs.ts";

/** 0 blind, 1 suburb (before 1915), 2 brick (1915-1949), 3 slab and tower (1950-1985), 4 recent, 5 house, 6 workshop or warehouse. */
export interface Style {
  style: number;
  storey: number;
  baySpan: number;
  seed: number;
  wall: string;
  accent: string;
  shop: boolean;
}
interface Bat {
  id: string;
  nature: string;
  usage: string | null;
  usage2: string | null;
  storeys: number | null;
  year: number | null;
  walls: string | null;
  roof?: string | null;
  lite: boolean;
  polys: P[][][];
}
export interface Survey {
  wall?: string;
  materialMap?: string;
  accent?: string;
  style?: number;
  baySpan?: number;
  balconies?: string;
  note?: string /** Flat roof terrace, height above the foot of the building. */;
  roof?: number /** Roof tint, where a tree hides it on the aerial photo. */;
  roofing?: string /** Lean-to with another covering: faces entirely below this altitude. */;
  lowRoofing?: { under: number; tint: string };
  compositions?: { heading: number; length?: number; cols?: unknown[]; insets?: number[][]; assumed?: boolean }[];
  photos?: { a: [number, number]; b: [number, number]; h: number; f: string; hollow?: number[][] }[];
}

const hatched = (s: string) => {
  let h = 2166136261;
  for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return (h >>> 0) / 4294967296;
};
const choose = <T>(t: T[], x: number) => t[Math.floor(x * t.length) % t.length];
/** Land registry codes used by BD TOPO: 1 stone, 2 millstone, 3 concrete, 4 brick, 5 breeze block, 6 wood, 9 other, 0 unknown; the second digit is the secondary material. */
const BRICKS = ["#8d5a44", "#7d5140", "#96604a", "#85523f", "#a06a50"];
const BROWNS = ["#74503d", "#6d4a3a", "#7c5743"];
const MILLSTONES = ["#a18c70", "#988367", "#a89679"];
const PLASTERS = ["#d9cdb6", "#d3c7b4", "#dcd3c3", "#cfc2ab", "#e0d8ca", "#c9bca6", "#d8c6ae", "#cbc4b8"];

/** Facade derived from the period, height and use declared in BD TOPO; a photo survey always wins. */
export function styleOf(b: Bat, height: number, flat: boolean, survey?: Survey): Style {
  const g = hatched(b.id);
  const g2 = hatched(`${b.id}b`);
  const an = b.year;
  const area = Math.abs(
    b.polys[0][0].reduce((s, p, i, a) => {
      const q = a[(i + 1) % a.length];
      return s + p[0] * q[1] - q[0] * p[1];
    }, 0) / 2,
  );
  const housing = /R.sidentiel/.test(`${b.usage} ${b.usage2}`);
  let style = 1;
  if (b.lite || (height < 4 && !b.storeys) || (/Industriel|Agricole|Annexe/.test(b.usage ?? "") && !b.storeys)) style = 6;
  else if (an && an >= 1986) style = 4;
  else if (an && an >= 1950) style = height > 9 ? 3 : housing ? 5 : 6;
  else if (an && an >= 1915) style = height > 10 ? 2 : 5;
  else if (an) style = height > 7.5 ? 1 : 5;
  else style = !housing && area > 350 ? 6 : height < 8 ? 5 : flat && height > 14 ? 3 : 1;
  // Concrete roof terrace on a building declared pre-war: the date is that of the plot, the building is newer.
  if (an && an < 1950 && flat && height > 12 && b.roof?.startsWith("4")) style = 3;
  if (area < 26 && height > 3.2 && !housing) style = 0; // technical shed: lock office, substation, chimney
  style = survey?.style ?? style;
  // Declared material: the brick of an old building is sometimes plastered on the street side, so a share is left as plaster.
  const mu = b.walls ?? "";
  const brick = mu[0] === "4" && style !== 4 && style !== 6 && (style === 2 || style === 3 || g2 < 0.72);
  const millstone = mu[0] === "2" && style !== 4 && style !== 6;
  const n = b.storeys && b.storeys > 0 ? b.storeys : Math.max(1, Math.round(height / (style === 1 ? 3.1 : 2.85)));
  const storey = Math.min(3.7, Math.max(2.55, (height - (style === 3 ? 0.9 : 0.5)) / n));
  const wall =
    survey?.wall ??
    (brick
      ? choose(style === 3 ? BROWNS : BRICKS, g)
      : millstone
        ? choose(MILLSTONES, g)
        : style === 2 && !mu
          ? choose(BRICKS, g)
          : style === 3
            ? choose(["#d8cfbe", "#d2ccc2", "#ddd6ca", "#cbc3b4"], g)
            : style === 4
              ? choose(["#e6e3dc", "#dcd8cf", "#d6cdbf", "#e0dad0"], g)
              : style === 6
                ? choose(["#b9b7b0", "#c4beb2", "#aeb0b0"], g)
                : choose(PLASTERS, g));
  const accent =
    survey?.accent ??
    (style === 1 || style === 5
      ? choose(["#e9e6de", "#8d9a94", "#6f7f86", "#b7ab98", "#7c5b48", "#54665c"], g2)
      : style === 3
        ? choose(["#8fa3a8", "#b98a5e", "#a9a59c", "#7f8f7a"], g2)
        : choose(["#6b6f73", "#7a4634", "#8a7a62", "#4c5a63"], g2));
  return {
    style,
    storey: +storey.toFixed(2),
    baySpan: survey?.baySpan ?? [3, 2.7, 3, 3.15, 3.4, 3.1, 4.5][style],
    seed: +(g * 100).toFixed(2),
    wall,
    accent,
    shop: /Commercial/.test(`${b.usage} ${b.usage2}`) && (style === 1 || style === 2),
  };
}

/** Building seen from the ones around it: footprints, height, and box [xmin, ymin, xmax, ymax]. */
export interface Neighbor {
  i: number;
  polys: P[][][];
  h: number;
  box: number[];
}
/** Height, from the foot of the panel, up to which a neighboring building touches it: no window below. */
export function sharedWall(panel: Panel, self: number, neighbors: Neighbor[]): number {
  const L = dist(panel.a, panel.b);
  if (L < 0.01) return 99;
  const n: P = [(panel.b[1] - panel.a[1]) / L, -(panel.b[0] - panel.a[0]) / L];
  const m: P = [(panel.a[0] + panel.b[0]) / 2 + n[0] * 0.7, (panel.a[1] + panel.b[1]) / 2 + n[1] * 0.7];
  let h = 0;
  for (const v of neighbors)
    if (v.i !== self && m[0] >= v.box[0] && m[0] <= v.box[2] && m[1] >= v.box[1] && m[1] <= v.box[3] && v.polys.some((q) => inPolygon(m, q)))
      h = Math.max(h, v.h);
  return h;
}
export const near = (panel: Panel, points: P[], d: number) => points.some((q) => distSegment(q, panel.a, panel.b) < d);

/** Balconies: [x, y (altitude), z, angle, width, depth, color index]. */
export function balconies(panel: Panel, style: Style, bat: Survey | undefined, origin: { x: number; y: number }, color: number): number[][] {
  if (style.style !== 3 && !(style.style === 4 && !bat)) return [];
  const nb = Math.floor(panel.L / style.baySpan);
  if (nb < 2 || panel.s > 0.01 || dist(panel.a, panel.b) < panel.L * 0.97) return [];
  const w = panel.L / nb;
  const pattern = bat?.balconies ?? (style.style === 3 ? (nb >= 7 ? "BBB..BB." : nb >= 3 ? ".B." : "") : "B..B");
  if (!pattern) return [];
  const d: P = [(panel.b[0] - panel.a[0]) / panel.L, (panel.b[1] - panel.a[1]) / panel.L];
  const n: P = [d[1], -d[0]];
  const angle = Math.atan2(d[1], d[0]);
  const r: number[][] = [];
  for (let i = 0; i < nb; ) {
    if (pattern[i % pattern.length] !== "B") {
      i++;
      continue;
    }
    let f = i;
    while (f < nb && pattern[f % pattern.length] === "B") f++;
    const c = ((i + f) / 2) * w;
    const l = (f - i) * w - 0.25;
    const depth = style.style === 3 ? 1.15 : 1.35;
    for (let e = 1; e * style.storey + 2.3 < Math.min(panel.hA, panel.hB); e++)
      r.push([
        panel.a[0] + d[0] * c + (n[0] * depth) / 2 - origin.x,
        panel.ground + e * style.storey,
        origin.y - (panel.a[1] + d[1] * c + (n[1] * depth) / 2),
        angle,
        l,
        depth,
        color,
      ]);
    i = f;
  }
  return r;
}
