import * as THREE from "three";
import type { Zone } from "../../data/zone.ts";
import { parkedBike, shadowBike } from "../../game/bike.ts";
import type { Obstacles } from "../../game/obstacles.ts";
import { applyLighting } from "../../rendering/atmosphere.ts";
import type { Source } from "../../rendering/glints.ts";
import { inFrame, type V2 } from "../../shared/coordinates.ts";
import { d2, projected } from "../../shared/geometry.ts";
import { rand } from "../../shared/random.ts";
import { box, cylinder, drawing, type Pose, panel, parts, repeat, text } from "../helpers3d.ts";
import { heightOf, type Kind, parkedCars, TINTS } from "../life/cars/traffic-cars.ts";
import { empties, lampPost, pose as placeFurniture, planMaterial } from "./furniture.ts";
import { closest, type Line, streets } from "./network.ts";
import { placeShelters, type Shelter } from "./shelter.ts";
import { erect, type Mat, type Signal } from "./signs.ts";

const TRADES: Record<string, [string, number, number]> = {
  bakery: ["BOULANGERIE", 0x7a3b1c, 0xffb869],
  convenience: ["ALIMENTATION", 0x1f6a3d, 0x6dff9c],
  supermarket: ["SUPERMARCHÉ", 0x9c1c22, 0xff6d5e],
  hairdresser: ["COIFFEUR", 0x26262b, 0xff7ad0],
  butcher: ["BOUCHERIE", 0x8c1d1d, 0xff5a4a],
  pharmacy: ["PHARMACIE", 0x0f7a45, 0x35ff8f],
  restaurant: ["RESTAURANT", 0x5a2430, 0xff9650],
  fast_food: ["GRILL", 0xa33a14, 0xff7a2e],
  cafe: ["CAFÉ", 0x3a2a20, 0xffc27a],
  bar: ["BAR", 0x1d2b46, 0x6aa8ff],
  bank: ["BANQUE", 0x18406e, 0x7fb8ff],
  car_repair: ["GARAGE", 0x2f4d73, 0x8fc4ff],
  laundry: ["LAVERIE", 0x1b6d8a, 0x6fe3ff],
  clothes: ["PRÊT-À-PORTER", 0x2c2c30, 0xffffff],
  mobile_phone: ["TÉLÉPHONIE", 0x4b2a78, 0xc08aff],
  beauty: ["BEAUTÉ", 0x7b3359, 0xff8ad2],
  optician: ["OPTICIEN", 0x23505f, 0x9fe8ff],
  tobacco: ["TABAC", 0x8c1d1d, 0xff5040],
  florist: ["FLEURS", 0x2f6a3a, 0x9dff9a],
};

export interface Light {
  p: V2;
  axis: number;
}
/** Dock of a station: where the bike stands, its direction, and whether there is one. */
export interface Place {
  p: V2;
  heading: number;
  taken: boolean;
  display: (yes: boolean) => void;
}
export interface Station {
  p: V2;
  name: string;
  places: Place[];
}
export interface Scenery {
  group: THREE.Group;
  discs: [number, number, number][];
  lights: Light[];
  green: (f: Light, t: number) => 0 | 1 | 2;
  animate: (t: number, night: number) => void;
  passages: V2[];
  station: Station[];
  lamps: [number, number, number][];
  shops: { p: V2; heading: number; name: string }[];
  shelters: V2[] /** Shelters and benches, to seat people. */;
  shelterPoses: Pose[];
  seats: Pose[];
  watch: (here: THREE.Vector3, F: THREE.Frustum) => void;
  visibleLenses: (t: number) => Source[];
}

/** Everything along the carriageway. `lights`: brush of the night light map. `cars`: parking surveyed by LiDAR [x, z, heading, height]. */
export function buildStreet(
  zone: Zone,
  panels: number[][],
  cars: number[][],
  walls: Obstacles,
  ground: (x: number, z: number) => number,
  trams: Line[],
  trees: number[][],
  lightSpots: (x: number, z: number, r: number, hue: number, force: number) => void,
  mobile: boolean,
  road: (x: number, z: number) => number,
  supports: { p: number[][]; side: number }[] = [],
): Scenery {
  /** Nearest retaining wall: foot, direction, and normal toward the upper ground. */
  const wall = (p: V2) => {
    let r = { d: 99, q: p, heading: 0, n: [0, 0] as V2 };
    for (const s of supports)
      for (let i = 1; i < s.p.length; i++) {
        const a = s.p[i - 1];
        const b = s.p[i];
        const ex = b[0] - a[0];
        const ez = b[1] - a[1];
        const l = Math.hypot(ex, ez) || 1;
        const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * ex + (p[1] - a[1]) * ez) / (l * l)));
        const q: V2 = [a[0] + ex * t, a[1] + ez * t];
        const d = Math.hypot(p[0] - q[0], p[1] - q[1]);
        if (d < r.d) {
          const c = a[3] > a[2] ? s.side : -s.side;
          r = { d, q, heading: Math.atan2(ez, ex) + (c > 0 ? Math.PI : 0), n: [(ez / l) * c, (-ex / l) * c] };
        }
      }
    return r;
  };
  const group = new THREE.Group();
  const R = streets(zone);
  const RC = R.filter((street) => street.road);
  const discs: [number, number, number][] = [];
  const random = rand(8);
  const inside = (p: V2) => inFrame(p, zone.frame, 3);
  const std = (o: THREE.MeshStandardMaterialParameters = {}) =>
    applyLighting(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, metalness: 0.2, ...o }));
  const pose = (p: V2, heading = 0, dy = 0): Pose => ({ x: p[0], y: ground(...p) + dy, z: p[1], heading });
  const onTram = (p: V2, d: number) => trams.some((line) => line.p.some((q) => d2(p, q) < d));
  const isFree = (p: V2, r = 0.5) => inside(p) && !walls.pushOut({ x: p[0], z: p[1] }, r).hit && !discs.some((q) => d2(p, [q[0], q[1]]) < q[2] + r);
  const trot = (p: V2, m = 0.4) => closest(p, RC).d > closest(p, RC).r.l / 2 + m;
  const nodeList = zone.osm
    .filter((o) => o.pts.length === 1)
    .map((o) => ({ p: o.pts[0], t: o.tags }))
    .filter((o) => inside(o.p));
  for (const a of trees) if (a[3] > 4) discs.push([a[0], a[2], 0.28]);
  /** Nearest sidewalk edge, on the side of the point. */
  const edge = (p: V2, m = 0.9): { p: V2; heading: number } => {
    const k = closest(p, RC);
    const s = -Math.sin(k.heading) * (p[0] - k.q[0]) + Math.cos(k.heading) * (p[1] - k.q[1]) >= 0 ? 1 : -1;
    const w = Math.max(k.d, k.r.l / 2 + m);
    return {
      p: reversing([k.q[0] - Math.sin(k.heading) * w * s, k.q[1] + Math.cos(k.heading) * w * s]),
      heading: s > 0 ? k.heading - Math.PI / 2 : k.heading + Math.PI / 2,
    };
  };
  /** On the carriageway as it is drawn, or less than 25 cm from it. */
  const onRoad = (p: V2) =>
    [
      [0, 0],
      [0.25, 0],
      [-0.25, 0],
      [0, 0.25],
      [0, -0.25],
    ].some(([a, b]) => road(p[0] + a, p[1] + b) > 0.55);
  /** Half a meter behind the closest curb met from `p` in these directions, or in the middle of an island too narrow for that. */
  const behindCurb = (p: V2, directions: V2[], reach: number, stands = (q: V2) => !onRoad(q)): V2 | null => {
    for (let d = 0.25; d < reach; d += 0.25)
      for (const n of directions) {
        const at = (l: number): V2 => [p[0] + n[0] * l, p[1] + n[1] * l];
        if (stands(at(d))) return at(stands(at(d + 0.35)) ? d + 0.35 : d);
      }
    return null;
  };
  /** An object that lands on the real carriageway moves back to the sidewalk, on its own side. */
  const reversing = (p: V2): V2 => {
    if (!onRoad(p)) return p;
    const k = closest(p, RC);
    const l = k.d || 1;
    const aside = behindCurb(p, [[(p[0] - k.q[0]) / l, (p[1] - k.q[1]) / l]], 6);
    if (aside) return aside;
    for (let d = 1; d < 15; d += 0.5)
      for (let a = 0; a < 16; a++) {
        const u = [Math.cos(a * 0.3927), Math.sin(a * 0.3927)];
        const q: V2 = [p[0] + u[0] * d, p[1] + u[1] * d];
        if (!onRoad(q)) return [q[0] + u[0] * 0.4, q[1] + u[1] * 0.4];
      }
    return p;
  };
  const mat: [THREE.BufferGeometry, number][] = [[cylinder(0.035, 0.035, 2.6), 0x8a8f93]];
  const post = parts(mat);
  const metal = std({ roughness: 0.4, metalness: 0.7 });
  const M = empties();
  const mats: Mat[] = [];
  /** Plants a sign; puts it on a nearby pole if one already faces the same way. */
  const flagged = (p0: V2, heading: number, ...n: Signal[]) => {
    const p = reversing(p0);
    const v = mats.find((m) => d2(m.p, p) < 2.6 && m.l.length < 3);
    if (v && !v.l.some((s) => n.includes(s.n) && Math.cos(s.heading - heading) > 0.7)) {
      v.l.unshift(...n.map((x) => ({ n: x, heading })));
      return true;
    }
    if (v || !isFree(p, 0.25) || !trot(p, 0.2) || onTram(p, 1.9)) return false;
    mats.push({ p, y: ground(...p), heading, l: n.map((x) => ({ n: x, heading })) });
    discs.push([...p, 0.08]);
    return true;
  };
  /** Point of the right sidewalk, `s` meters after the start of a path followed in the direction of traffic. */
  const right = (P: V2[], s: number, l: number, m = 0.7): { p: V2; heading: number } | null => {
    for (let i = 1; i < P.length; i++) {
      const L = d2(P[i - 1], P[i]);
      if (s <= L) {
        const c = Math.atan2(P[i][1] - P[i - 1][1], P[i][0] - P[i - 1][0]);
        return {
          p: reversing([P[i - 1][0] + Math.cos(c) * s - Math.sin(c) * (l / 2 + m), P[i - 1][1] + Math.sin(c) * s + Math.cos(c) * (l / 2 + m)]),
          heading: c,
        };
      }
      s -= L;
    }
    return null;
  };

  // Street lamps: no public data here, placed every 28 m along named streets.
  const lamps: Pose[] = [];
  for (const street of RC)
    if (street.name) {
      let s = 9;
      let side = 1;
      for (let i = 1; i < street.pts.length; i++) {
        const [a, b] = [street.pts[i - 1], street.pts[i]];
        const L = d2(a, b);
        const c = Math.atan2(b[1] - a[1], b[0] - a[0]);
        for (; s < L; s += 28, side = street.doubled ? -side : 1) {
          const w = street.l / 2 + 1;
          const p: V2 = reversing([a[0] + Math.cos(c) * s - Math.sin(c) * w * side, a[1] + Math.sin(c) * s + Math.cos(c) * w * side]);
          if (!isFree(p, 0.45) || onTram(p, 2.2) || !trot(p, 0.3) || lamps.some((q) => d2(p, [q.x, q.z]) < 17)) continue;
          lamps.push(pose(p, c - (Math.PI / 2) * side));
          discs.push([p[0], p[1], 0.16]);
          lightSpots(p[0] + Math.sin(c) * 1.6 * side, p[1] - Math.cos(c) * 1.6 * side, 16, 0xffdcb8, 1);
        }
        s -= L;
      }
    }
  const lampGlass = new THREE.MeshStandardMaterial({ color: 0xc9c4b6, roughness: 0.25, emissive: 0xffc98e, emissiveIntensity: 0 });
  if (lamps.length) {
    const c = lampPost();
    group.add(repeat(c.mat, std({ roughness: 0.42, metalness: 0.35 }), lamps), repeat(c.pane, lampGlass, lamps, false));
  }

  // Street name plates: real names, on the facade closest to each junction.
  const nodes = new Map<string, { p: V2; names: Map<string, number>; n: number }>();
  for (const street of RC)
    for (const [i, j] of [
      [0, 1],
      [street.pts.length - 1, street.pts.length - 2],
    ]) {
      const p = street.pts[i];
      const k = `${Math.round(p[0])},${Math.round(p[1])}`;
      const o = nodes.get(k) ?? { p, names: new Map(), n: 0 };
      nodes.set(k, o);
      o.n++;
      if (street.name) o.names.set(street.name, Math.atan2(street.pts[j][1] - p[1], street.pts[j][0] - p[0]));
    }
  const F = panels
    .map((q) => ({
      a: [q[1] / 100, q[2] / 100] as V2,
      b: [q[3] / 100, q[4] / 100] as V2,
      ground: q[5] / 100,
      H: Math.min(q[6], q[7]) / 100,
      partyWall: q[10] / 100,
      bat: q[0],
    }))
    .filter((f) => d2(f.a, f.b) > 1.6 && f.H > 3.4 && f.partyWall < 1);
  const plates = new Map<string, Pose[]>();
  for (const o of nodes.values())
    if (o.n >= 3)
      for (const [name, heading] of o.names) {
        let m: { d: number; p: V2; heading: number; y: number } | null = null;
        for (const f of F) {
          const c = Math.atan2(f.b[1] - f.a[1], f.b[0] - f.a[0]);
          if (Math.abs(Math.sin(c - heading)) > 0.35) continue;
          const k = projected(o.p, f.a, f.b);
          const L = d2(f.a, f.b);
          const s = Math.max(0.8, Math.min(L - 0.8, d2(f.a, k.q)));
          const p: V2 = [f.a[0] + ((f.b[0] - f.a[0]) * s) / L, f.a[1] + ((f.b[1] - f.a[1]) * s) / L];
          const d = d2(o.p, p);
          const n = c + Math.PI / 2;
          if (d < 24 && (!m || d < m.d)) m = { d, p: [p[0] + Math.cos(n) * 0.05, p[1] + Math.sin(n) * 0.05], heading: n, y: f.ground };
        }
        if (m) {
          const l = plates.get(name) ?? plates.set(name, []).get(name)!;
          if (!l.some((q) => d2([q.x, q.z], m!.p) < 9)) l.push({ x: m.p[0], y: m.y + 2.95, z: m.p[1], heading: m.heading });
        }
      }
  for (const [name, l] of plates) {
    const [, type, rest] = name.match(/^(\S+(?: de la| de| des| du)?)\s+(.*)$/) ?? [name, "", name];
    const texture = drawing(1, 0.62, 300, (context, L, H) => {
      context.fillStyle = "#1f6b45";
      context.fillRect(0, 0, L, H);
      context.fillStyle = "#143d86";
      context.fillRect(L * 0.03, L * 0.03, L * 0.94, H - L * 0.06);
      context.fillStyle = "#fff";
      text(context, type.toUpperCase(), L / 2, H * 0.27, H * 0.19, L * 0.86);
      text(context, rest.toUpperCase(), L / 2, H * 0.6, H * 0.31, L * 0.88);
    });
    group.add(panel(texture, 0.95, 0.59, l, { luminous: 0.03 }));
  }

  // Signs derived from the real rules: traffic direction and dead ends (BD TOPO), speed limits, crossings, tram, parking lots (OpenStreetMap).
  const node = (p: V2) => nodes.get(`${Math.round(p[0])},${Math.round(p[1])}`);
  const tip = (p: V2) => (node(p)?.n ?? 0) >= 3;
  for (const street of RC)
    if (street.direction === "Sens direct" || street.direction === "Sens inverse") {
      const P = street.direction === "Sens direct" ? street.pts : street.pts.slice().reverse();
      const end = P[P.length - 1];
      const av = P[P.length - 2];
      if (d2(P[0], end) < 14) continue;
      if (tip(end)) {
        const c = Math.atan2(end[1] - av[1], end[0] - av[0]);
        for (const s of [-1, 1])
          flagged(
            [end[0] - Math.cos(c) * 4 - Math.sin(c) * (street.l / 2 + 0.7) * s, end[1] - Math.sin(c) * 4 + Math.cos(c) * (street.l / 2 + 0.7) * s],
            c,
            "noEntry",
          );
      }
      if (tip(P[0])) {
        const q = right(P, 5, street.l);
        if (q) flagged(q.p, q.heading + Math.PI, "oneWay");
      }
    }
  {
    const deg = new Map<string, number>();
    for (const street of R)
      for (const p of [street.pts[0], street.pts[street.pts.length - 1]]) {
        const k = `${Math.round(p[0])},${Math.round(p[1])}`;
        deg.set(k, (deg.get(k) ?? 0) + 1);
      }
    for (const street of RC)
      if (street.doubled && street.name)
        for (const P of [street.pts, street.pts.slice().reverse()]) {
          const f = P[P.length - 1];
          if (
            deg.get(`${Math.round(f[0])},${Math.round(f[1])}`) === 1 &&
            inside([f[0] - 12, f[1] - 12]) &&
            inside([f[0] + 12, f[1] + 12]) &&
            tip(P[0])
          ) {
            const q = right(P, 5, street.l);
            if (q) flagged(q.p, q.heading + Math.PI, "deadEnd");
          }
        }
  }
  const lanes = zone.osm
    .filter((o) => o.pts.length > 1 && /^(residential|tertiary|secondary|primary|unclassified|living_street)$/.test(o.tags.highway ?? ""))
    .map((o) => ({ P: o.pts, t: o.tags }));
  const seenOnes: { p: V2; n: string }[] = [];
  for (const o of lanes) {
    const n: Signal | null =
      o.t.highway === "living_street"
        ? "meet"
        : o.t.maxspeed === "30"
          ? "v30"
          : o.t.maxspeed === "50"
            ? "v50"
            : o.t.maxspeed === "20"
              ? "meet"
              : null;
    if (!n) continue;
    for (const P of o.t.oneway === "yes" ? [o.P] : [o.P, o.P.slice().reverse()]) {
      const q0 = right(P, 9, 0, 0);
      if (!q0 || !inside(q0.p)) continue;
      const k = closest(q0.p, RC);
      if (k.d > 5) continue;
      const s = Math.cos(k.heading - q0.heading) > 0 ? 1 : -1;
      const p: V2 = [k.q[0] - Math.sin(k.heading) * (k.r.l / 2 + 0.7) * s, k.q[1] + Math.cos(k.heading) * (k.r.l / 2 + 0.7) * s];
      if (seenOnes.some((v) => v.n === n && d2(v.p, p) < 70)) continue;
      if (flagged(p, q0.heading + Math.PI, n)) seenOnes.push({ p, n });
    }
  }
  const passages = nodeList.filter((o) => o.t.highway === "crossing" && o.t["crossing:markings"] !== "no").map((o) => o.p);
  const noLight = nodeList.filter((o) => o.t.highway === "crossing" && /uncontrolled|marked/.test(o.t.crossing ?? "") && o.t.crossing !== "unmarked");
  for (const o of noLight) {
    const k = closest(o.p, RC);
    if (k.d > 6) continue;
    for (const s of k.r.doubled ? [1, -1] : [k.r.direction === "Sens inverse" ? -1 : 1]) {
      const c = k.heading + (s > 0 ? 0 : Math.PI);
      flagged(
        [k.q[0] - Math.cos(c) * 3 - Math.sin(c) * (k.r.l / 2 + 0.8), k.q[1] - Math.sin(c) * 3 + Math.cos(c) * (k.r.l / 2 + 0.8)],
        c + Math.PI,
        "pedestrian",
      );
    }
  }
  for (const o of nodeList)
    if (/^(tram_level_crossing|level_crossing)$/.test(o.t.railway ?? "")) {
      const k = closest(o.p, RC);
      if (k.d > 6) continue;
      for (const s of k.r.doubled ? [1, -1] : [k.r.direction === "Sens inverse" ? -1 : 1]) {
        const c = k.heading + (s > 0 ? 0 : Math.PI);
        for (const e of [9, 12, 15])
          if (
            flagged(
              [k.q[0] - Math.cos(c) * e - Math.sin(c) * (k.r.l / 2 + 0.8), k.q[1] - Math.sin(c) * e + Math.cos(c) * (k.r.l / 2 + 0.8)],
              c + Math.PI,
              "tram",
            )
          )
            break;
      }
    }
  for (const o of nodeList) {
    const n = o.t.highway === "stop" ? "stop" : o.t.highway === "give_way" ? "giveWay" : null;
    if (n) {
      const k = closest(o.p, RC);
      const c = k.heading + (o.t.direction === "backward" ? Math.PI : 0);
      flagged([k.q[0] - Math.sin(c) * (k.r.l / 2 + 0.7), k.q[1] + Math.cos(c) * (k.r.l / 2 + 0.7)], c + Math.PI, n);
    }
  }
  for (const o of zone.osm)
    if (o.tags.amenity === "parking" && o.pts.length > 3 && !/private|no/.test(o.tags.access ?? "")) {
      let m = { d: 1e9, p: [0, 0] as V2, c: 0 };
      for (const q of o.pts) {
        const p = q;
        const k = closest(p, RC);
        if (k.d < m.d) m = { d: k.d, p: k.q, c: k.heading };
      }
      if (m.d < 30)
        flagged([m.p[0] - Math.sin(m.c) * 5, m.p[1] + Math.cos(m.c) * 5], m.c + Math.PI, "parking") ||
          flagged([m.p[0] + Math.sin(m.c) * 5, m.p[1] - Math.cos(m.c) * 5], m.c, "parking");
    }
  const lights: Light[] = [];
  const pf: Pose[] = [];
  /** A street can be wider than the map says: a light left on it moves to the right of its traffic, sideways or else to the closest curb. */
  const besideRoad = (p: V2, heading: number): V2 => {
    if (!onRoad(p)) return p;
    // Past a wall it is no longer the sidewalk, but the inside of a building.
    const stands = (q: V2) => !onRoad(q) && isFree(q, 0.2) && !onTram(q, 1.8) && walls.isFree(p, q);
    const toward = (angle: number): V2 => [Math.cos(heading + angle), Math.sin(heading + angle)];
    // From where the traffic comes to where it goes: of two curbs as close, the one before the crossing wins.
    const around = Array.from({ length: 13 }, (_, i) => toward(Math.PI - (i * Math.PI) / 12));
    return behindCurb(p, [toward(Math.PI / 2)], 12, stands) ?? behindCurb(p, around, 12, stands) ?? p;
  };
  for (const o of nodeList)
    if (o.t.highway === "traffic_signals" || (o.t.highway === "crossing" && o.t.crossing === "traffic_signals")) {
      const k = closest(o.p, RC);
      if (k.d > 7 || lights.some((f) => d2(f.p, k.q) < 9)) continue;
      lights.push({ p: k.q, axis: k.heading });
      for (const s of k.r.doubled ? [1, -1] : [k.r.direction === "Sens inverse" ? -1 : 1]) {
        const c = k.heading + (s > 0 ? 0 : Math.PI);
        const p = besideRoad(
          [k.q[0] - Math.cos(c) * 2.5 - Math.sin(c) * (k.r.l / 2 + 0.65), k.q[1] - Math.sin(c) * 2.5 + Math.cos(c) * (k.r.l / 2 + 0.65)],
          c,
        );
        if (!isFree(p, 0.2) || onTram(p, 1.8)) continue;
        pf.push({ ...pose(p, c + Math.PI), tint: lights.length - 1 });
        discs.push([...p, 0.12]);
      }
    }
  const lenses: THREE.InstancedMesh[] = [];
  if (pf.length) {
    const P = pf.map(({ tint: _, ...p }) => p);
    group.add(
      repeat(
        parts([
          [cylinder(0.06, 0.05, 3.3), 0x2c3134],
          [box(0.2, 0.86, 0.28, 0.02, 2.95, 0), 0x16181a],
          ...[3.22, 2.95, 2.68].map((y): [THREE.BufferGeometry, number] => [
            new THREE.CylinderGeometry(0.12, 0.12, 0.16, 12, 1, true, 0.6, 5.1)
              .rotateZ(Math.PI / 2)
              .rotateX(Math.PI)
              .translate(0.19, y, 0),
            0x0c0d0e,
          ]),
        ]),
        std({ side: THREE.DoubleSide }),
        P,
      ),
    );
    for (const y of [3.22, 2.95, 2.68]) {
      const instances = repeat(
        new THREE.CircleGeometry(0.095, 16).rotateY(Math.PI / 2).translate(0.13, y, 0),
        new THREE.MeshBasicMaterial(),
        P.map((p) => ({ ...p, tint: 0x111111 })),
        false,
      );
      lenses.push(instances);
      group.add(instances);
    }
  }
  /** 0 green, 1 orange, 2 red. Two phases depending on the axis of the street. */
  const axis0 = lights[0]?.axis ?? 0;
  const green = (f: Light, t: number): 0 | 1 | 2 => {
    const k = Math.abs(Math.cos(f.axis - axis0)) > 0.7 ? 0 : 21;
    const u = (t + k) % 42;
    return u < 17 ? 0 : u < 20 ? 1 : 2;
  };
  const halts = nodeList.filter((o) => o.t.highway === "bus_stop");
  const shelters: Shelter[] = [];
  for (const o of halts) {
    const b = edge(o.p, 1.5);
    if (onTram(b.p, 2.6)) continue;
    const standoff: V2 = [b.p[0] - Math.cos(b.heading) * 1.1, b.p[1] - Math.sin(b.heading) * 1.1];
    if (isFree(standoff, 1)) {
      shelters.push({ ...pose(standoff, b.heading), name: o.t.name ?? "Bus" });
      for (const k of [-1.4, 0, 1.4]) discs.push([standoff[0] - Math.sin(b.heading) * k, standoff[1] + Math.cos(b.heading) * k, 0.45]);
      lightSpots(...standoff, 6, 0xdfeaff, 0.8);
    }
    const q: V2 = [b.p[0] - Math.sin(b.heading) * 2.7, b.p[1] + Math.cos(b.heading) * 2.7];
    const texture = drawing(1.1, 0.34, 260, (context, L, H) => {
      context.fillStyle = "#f3f4f2";
      context.fillRect(0, 0, L, H);
      context.fillStyle = "#11508f";
      context.fillRect(0, 0, L * 0.2, H);
      context.fillStyle = "#fff";
      text(context, "BUS", L * 0.1, H * 0.53, H * 0.4, L * 0.17);
      context.fillStyle = "#14202c";
      text(context, (o.t.name ?? "Arrêt").replace(" - ", " · "), L * 0.6, H * 0.53, H * 0.42, L * 0.74);
    });
    for (const s of [0, Math.PI])
      group.add(
        panel(
          texture,
          1.1,
          0.34,
          [
            {
              ...pose(q, b.heading + Math.PI / 2 + s, 2.55),
              x: q[0] + Math.cos(b.heading + Math.PI / 2 + s) * 0.05 + Math.cos(b.heading) * 0.5,
              z: q[1] + Math.sin(b.heading + Math.PI / 2 + s) * 0.05 + Math.sin(b.heading) * 0.5,
            },
          ],
          { luminous: 0.25 },
        ),
      );
    group.add(repeat(post, metal, [pose(q)]));
  }
  for (const o of nodeList)
    if (o.t.railway === "tram_stop") {
      const l = trams.map((line) => ({ t: line, k: line.chainage(o.p) })).sort((a, b) => a.k.d - b.k.d)[0];
      if (!l) continue;
      for (const d of [-13, 13]) {
        const q = l.t.en(Math.max(0, Math.min(l.t.L - 1, l.k.s + d)));
        const other = trams.find((line) => line !== l.t)?.chainage([q.x, q.z]);
        const op = other ? trams.find((line) => line !== l.t)!.p[other.s] : [0, 0];
        const s = -Math.sin(q.heading) * (op[0] - q.x) + Math.cos(q.heading) * (op[1] - q.z) > 0 ? -1 : 1;
        const p: V2 = [q.x - Math.sin(q.heading) * 3.4 * s, q.z + Math.cos(q.heading) * 3.4 * s];
        if (!isFree(p, 0.9)) continue;
        const heading = q.heading - (Math.PI / 2) * s;
        shelters.push({ ...pose(p, heading, 0.28), name: o.t.name ?? "Tram" });
        lightSpots(...p, 7, 0xdfeaff, 0.9);
        for (const k of [-1.4, 0, 1.4]) discs.push([p[0] - Math.sin(heading) * k, p[1] + Math.cos(heading) * k, 0.45]);
        const texture = drawing(2.4, 0.42, 200, (context, L, H) => {
          context.fillStyle = "#12304f";
          context.fillRect(0, 0, L, H);
          context.fillStyle = "#fff";
          text(context, o.t.name ?? "Tram", L * 0.44, H * 0.54, H * 0.5, L * 0.72);
          context.fillStyle = "#9F9825";
          context.fillRect(L * 0.85, H * 0.16, H * 0.68, H * 0.68);
          context.fillStyle = "#fff";
          text(context, "T8", L * 0.85 + H * 0.34, H * 0.53, H * 0.5, H * 0.62);
        });
        group.add(
          panel(texture, 2.4, 0.42, [{ ...pose(p, heading, 2.95), x: p[0] + Math.cos(heading) * 0.62, z: p[1] + Math.sin(heading) * 0.62 }], {
            luminous: 0.5,
          }),
        );
      }
    }
  /** Lit lenses of the traffic lights, for their glint. */
  const visibleLenses = (t: number): Source[] =>
    pf.map((p) => {
      const e = green(lights[p.tint!], t);
      const c = Math.cos(p.heading ?? 0);
      const s = Math.sin(p.heading ?? 0);
      return {
        x: p.x + c * 0.16,
        y: p.y + [2.68, 2.95, 3.22][e],
        z: p.z + s * 0.16,
        r: 0.24,
        c: (
          [
            [0.1, 1.8, 0.7],
            [2, 1, 0.08],
            [2.2, 0.08, 0.04],
          ] as [number, number, number][]
        )[e],
        dx: c,
        dy: 0,
        dz: s,
      };
    });
  const shelter = placeShelters(shelters, planMaterial(zone));
  group.add(shelter.group);

  // Shops: real type (OpenStreetMap), generic made-up sign, without any brand.
  const shops: { p: V2; heading: number; name: string }[] = [];
  const stores: Pose[] = [];
  const neons: THREE.MeshStandardMaterial[] = [];
  const taken = new Set<string>();
  for (const o of nodeList) {
    const k = o.t.shop ?? o.t.amenity ?? "";
    const me = TRADES[k] ?? (o.t.shop ? (["COMMERCE", 0x3b4247, 0xffe0b0] as [string, number, number]) : null);
    if (!me) continue;
    let m: { f: (typeof F)[number]; q: V2; d: number } | null = null;
    for (const f of F) {
      const j = projected(o.p, f.a, f.b);
      const L = d2(f.a, f.b);
      const av = closest([(f.a[0] + f.b[0]) / 2, (f.a[1] + f.b[1]) / 2], RC).d;
      if (L > 2.8 && j.d + av * 0.6 < (m?.d ?? 24)) m = { f, q: j.q, d: j.d + av * 0.6 };
    }
    if (!m) continue;
    const { f } = m;
    const L = d2(f.a, f.b);
    const c = Math.atan2(f.b[1] - f.a[1], f.b[0] - f.a[0]);
    const n = c + Math.PI / 2;
    const w = Math.min(L - 0.3, 4.6);
    const s = Math.max(w / 2 + 0.1, Math.min(L - w / 2 - 0.1, d2(f.a, m.q)));
    const p: V2 = [f.a[0] + Math.cos(c) * s, f.a[1] + Math.sin(c) * s];
    const key = `${Math.round(p[0] / 4)},${Math.round(p[1] / 4)}`;
    if (taken.has(key)) continue;
    taken.add(key);
    shops.push({ p, heading: n, name: me[0] });
    const hex = (v: number) => `#${v.toString(16).padStart(6, "0")}`;
    const texture = drawing(w, 0.62, 160, (context, W, H) => {
      context.fillStyle = hex(me[1]);
      context.fillRect(0, 0, W, H);
      context.fillStyle = "#fbf4e6";
      text(context, me[0], W / 2, H * 0.54, H * 0.62, W * 0.86, "700 {}px Georgia, 'Times New Roman', serif");
    });
    const texture2 = drawing(w, 0.62, 160, (context, W, H) => {
      context.fillStyle = "#000";
      context.fillRect(0, 0, W, H);
      context.shadowColor = hex(me[2]);
      context.shadowBlur = H * 0.25;
      context.fillStyle = hex(me[2]);
      text(context, me[0], W / 2, H * 0.54, H * 0.62, W * 0.86, "700 {}px Georgia, 'Times New Roman', serif");
    });
    const material = new THREE.MeshStandardMaterial({
      map: texture,
      emissive: 0xffffff,
      emissiveMap: texture2,
      emissiveIntensity: 0,
      roughness: 0.5,
    });
    neons.push(material);
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.62, w), new THREE.MeshStandardMaterial({ color: me[1], roughness: 0.7 }));
    mesh.add(new THREE.Mesh(new THREE.PlaneGeometry(w, 0.62).rotateY(Math.PI / 2).translate(0.0706, 0, 0), material));
    mesh.position.set(p[0] + Math.cos(n) * 0.09, f.ground + 3.08, p[1] + Math.sin(n) * 0.09);
    mesh.rotation.y = -n;
    group.add(mesh);
    lightSpots(p[0] + Math.cos(n) * 1.8, p[1] + Math.sin(n) * 1.8, 8, me[2], 1);
    const dr: V2 = [p[0] - Math.cos(c) * (w / 2 - 0.1) + Math.cos(n) * 0.55, p[1] - Math.sin(c) * (w / 2 - 0.1) + Math.sin(n) * 0.55];
    const cross = k === "pharmacy";
    const texture3 = drawing(0.8, 0.8, 200, (context, W, H) => {
      context.fillStyle = "#08090b";
      context.fillRect(0, 0, W, H);
      context.fillStyle = context.strokeStyle = hex(me[2]);
      context.shadowColor = hex(me[2]);
      context.shadowBlur = 16;
      if (cross) {
        context.fillRect(W * 0.36, H * 0.12, W * 0.28, H * 0.76);
        context.fillRect(W * 0.12, H * 0.36, W * 0.76, H * 0.28);
      } else {
        context.lineWidth = W * 0.035;
        context.strokeRect(W * 0.09, H * 0.09, W * 0.82, H * 0.82);
        text(context, me[0].slice(0, me[0].length > 9 ? 5 : 9), W / 2, H * 0.52, H * 0.3, W * 0.7);
      }
    });
    const material2 = new THREE.MeshStandardMaterial({
      map: texture3,
      emissive: 0xffffff,
      emissiveMap: texture3,
      emissiveIntensity: 0.25,
      roughness: 0.4,
    });
    neons.push(material2);
    const mesh2 = new THREE.Mesh(new THREE.BoxGeometry(0.75, 0.75, 0.09), material2);
    mesh2.position.set(dr[0], f.ground + 3.95, dr[1]);
    mesh2.rotation.y = -n;
    mesh2.castShadow = true;
    group.add(mesh2);
    if (/bakery|convenience|butcher|cafe|restaurant|fast_food|florist|bar/.test(k))
      stores.push({ x: p[0], y: f.ground + 2.78, z: p[1], heading: n, e: Math.min(1.25, w / 3.4), tint: me[1] });
  }
  if (stores.length) {
    const geometry = parts([
      [new THREE.BoxGeometry(1.25, 0.03, 3.4).rotateZ(-0.38).translate(0.62, -0.24, 0), 0xffffff],
      [box(0.03, 0.2, 3.4, 1.2, -0.56, 0), 0xffffff],
      ...[-1.36, -0.68, 0, 0.68, 1.36].map((k): [THREE.BufferGeometry, number] => [
        new THREE.BoxGeometry(1.255, 0.036, 0.34).rotateZ(-0.38).translate(0.62, -0.238, k),
        0xf2e8d5,
      ]),
    ]);
    group.add(repeat(geometry, std({ roughness: 0.9, metalness: 0, side: THREE.DoubleSide }), stores));
  }

  // Parked cars: positions, directions and heights from the LiDAR survey; model and tint drawn at random.
  const poses: V2[] = [];
  const parked = cars.flatMap(([x, zz, heading, H, small]) => {
    const p: V2 = [x, zz];
    const k = closest(p, RC);
    if (
      !inside(p) ||
      k.d < (k.r.doubled ? 3.1 : 2.2) ||
      onTram(p, 2.6) ||
      passages.some((q) => d2(q, p) < 4) ||
      (!small &&
        poses.some((q) => {
          const e = d2(q, p);
          const l = Math.abs(-(p[0] - q[0]) * Math.sin(heading) + (p[1] - q[1]) * Math.cos(heading));
          return e < 2.1 || (e < 5.0 && l < 1.25);
        })) ||
      [-1.5, 0, 1.5].some((e) => discs.some((q) => q[2] < 0.4 && d2([x + Math.cos(heading) * e, zz + Math.sin(heading) * e], [q[0], q[1]]) < 0.95))
    )
      return [];
    poses.push(p);
    const draw = H < 1.5 && !small ? random() : 1;
    const kind: Kind = small || H > 2.02 ? "van" : draw < 0.24 ? "sedan" : draw < 0.42 ? "estate" : "hatchback";
    const a = closest(p, RC);
    const s = -Math.sin(a.heading) * (x - a.q[0]) + Math.cos(a.heading) * (zz - a.q[1]) >= 0 ? 1 : -1;
    const direction = small
      ? 0
      : Math.abs(Math.cos(heading - a.heading)) > 0.8 && k.d < 7
        ? Math.cos(heading - a.heading) * s > 0
          ? 0
          : Math.PI
        : random() < 0.5
          ? 0
          : Math.PI;
    const c = heading + direction;
    for (const e of [-1.35, 0, 1.35]) discs.push([x + Math.cos(c) * e, zz + Math.sin(c) * e, 0.95]);
    return [
      {
        x,
        y: ground(x, zz),
        z: zz,
        heading: c,
        slope: Math.atan2(ground(x + Math.cos(c) * 1.4, zz + Math.sin(c) * 1.4) - ground(x - Math.cos(c) * 1.4, zz - Math.sin(c) * 1.4), 2.8),
        kind,
        tint: kind === "van" && random() < 0.7 ? 0xecedea : TINTS[Math.floor(random() * TINTS.length)],
        tall: small ? 0.78 : Math.max(0.94, Math.min(1.1, H / heightOf(kind))),
        long: small ? 0.74 : 1,
        wide: small ? 0.9 : 1,
      },
    ];
  });
  const rows = parkedCars(parked, mobile);
  group.add(rows.group);

  // Shared bike stations: real position and number of docks.
  let docked: THREE.InstancedMesh | null = null;
  const station: Station[] = [];
  const markers: Pose[] = [];
  const bikes: Pose[] = [];
  for (const s of zone.stations) {
    const c0 = s.p;
    if (!inside(c0)) continue;
    const ms = wall(c0);
    const onWall = ms.d < 3.5;
    const heading = onWall ? ms.heading : closest(c0, R).heading;
    const n = Math.min(26, s.places);
    const places: Place[] = [];
    station.push({ p: c0, name: s.name, places });
    for (let i = 0; i < n; i++) {
      const u = (i - n / 2) * 0.85;
      const p0: V2 = [c0[0] + Math.cos(heading) * u, c0[1] + Math.sin(heading) * u];
      const m = onWall ? wall(p0) : null;
      const p: V2 = m ? [m.q[0] + m.n[0] * 1.35, m.q[1] + m.n[1] * 1.35] : p0;
      if (!isFree(p, 0.3) || (!m && wall(p).d < 1.2)) continue;
      markers.push(pose(p, heading + Math.PI / 2));
      const taken = random() < 0.6;
      const pv: V2 = [p[0] - Math.sin(heading) * 0.75, p[1] + Math.cos(heading) * 0.75];
      const k = bikes.length;
      bikes.push({ ...pose(pv, heading - Math.PI / 2), e: taken ? 1 : 0.0001 });
      places.push({
        p: pv,
        heading: heading - Math.PI / 2,
        taken,
        display: (yes) => {
          const instances = docked!;
          const matrix = new THREE.Matrix4();
          instances.setMatrixAt(
            k,
            matrix.compose(
              new THREE.Vector3(pv[0], ground(...pv), pv[1]),
              new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2 - heading),
              new THREE.Vector3().setScalar(yes ? 1 : 0.0001),
            ),
          );
          instances.instanceMatrix.needsUpdate = true;
          places.find((q) => q.p === pv)!.taken = yes;
        },
      });
    }
    lightSpots(...c0, 8, 0xe8f2ff, 0.6);
  }
  if (markers.length)
    group.add(
      repeat(
        parts([
          [box(0.16, 0.78, 0.3, 0, 0.39, 0), 0x3b4144],
          [box(0.17, 0.12, 0.24, 0, 0.72, 0), 0x2f8f6b],
        ]),
        metal,
        markers,
      ),
    );
  // Furniture at OpenStreetMap positions.
  const toward = (p: V2) => {
    const k = closest(p, RC);
    return Math.atan2(k.q[1] - p[1], k.q[0] - p[0]);
  };
  const place = (l: Pose[], p: V2, heading: number, r: number) => {
    l.push(pose(p, heading));
    discs.push([...p, r]);
  };
  /** Moves an object away from obstacles already placed: OpenStreetMap points are accurate to one or two meters. */
  const clear = (p: V2, r: number): V2 | null => {
    if (isFree(p, r) && trot(p, 0.3)) return p;
    for (let d = 0.6; d < 4.3; d += 0.6)
      for (let k = 0; k < 10; k++) {
        const q: V2 = [p[0] + Math.cos(k * 0.628) * d, p[1] + Math.sin(k * 0.628) * d];
        if (isFree(q, r) && trot(q, 0.35) && !onTram(q, 2.2)) return q;
      }
    return null;
  };
  for (const o of nodeList) {
    const a = o.t.amenity ?? "";
    const R0: Record<string, [Pose[], number, number]> = {
      waste_basket: [M.bins, 0.3, 0.3],
      post_box: [M.letters, 0.3, 0.3],
      bench: [M.benches, 0.75, 0.5],
      drinking_water: [M.fountains, 0.4, 0.3],
      vending_machine: [M.machines, 0.55, 0.45],
    };
    const q =
      R0[a] ??
      (o.t.tourism === "information" ? [M.plans, 0.55, 0.45] : null) ??
      (a === "recycling" ? [closest(o.p, RC).d < 14 && !onTram(o.p, 14) ? M.glass : M.markers, 1, 0.95] : null);
    if (!q) continue;
    const p = clear(o.p, q[1]);
    if (p) place(q[0], p, toward(p), q[2]);
  }
  for (const o of nodeList)
    if (o.t.railway === "signal" && trams.some((line) => line.chainage(o.p).d < 6)) {
      const l = trams.map((line) => ({ t: line, k: line.chainage(o.p) })).sort((a, b) => a.k.d - b.k.d)[0];
      const q = l.t.en(l.k.s);
      const s = -Math.sin(q.heading) * (o.p[0] - q.x) + Math.cos(q.heading) * (o.p[1] - q.z) > 0 ? 1 : -1;
      const p: V2 = [q.x - Math.sin(q.heading) * 1.95 * s, q.z + Math.cos(q.heading) * 1.95 * s];
      M.signals.push(pose(p, q.heading + Math.PI));
      discs.push([...p, 0.12]);
    }
  for (const o of nodeList)
    if (o.t.barrier === "lift_gate") {
      const k = closest(o.p, R);
      const p: V2 = [k.q[0] - Math.sin(k.heading) * (k.r.l / 2 + 0.3), k.q[1] + Math.cos(k.heading) * (k.r.l / 2 + 0.3)];
      M.rails.push(pose(p, k.heading + Math.PI));
      discs.push([...p, 0.3]);
    }
  for (const o of nodeList)
    if (o.t.amenity === "bicycle_parking") {
      const n = Math.min(14, Math.ceil(Number(o.t.capacity ?? 6) / 2));
      const c = closest(o.p, R).heading;
      for (let i = 0; i < n; i++) {
        const p: V2 = [o.p[0] + Math.cos(c) * (i - n / 2) * 0.95, o.p[1] + Math.sin(c) * (i - n / 2) * 0.95];
        if (!isFree(p, 0.35)) continue;
        place(M.hoops, p, c, 0.3);
        if (random() < 0.45) bikes.push(pose([p[0] + Math.cos(c) * 0.16, p[1] + Math.sin(c) * 0.16], c + Math.PI / 2));
      }
    }
  let sortBikes = (_: THREE.Vector3, __: THREE.Frustum) => {};
  if (bikes.length) {
    // up close the full bike, farther its colored silhouette, thirty times lighter; the shadow always comes from the silhouette
    const instances = repeat(shadowBike(), metal, bikes);
    docked = instances;
    instances.layers.set(1);
    const l = [parkedBike(), shadowBike(true)].map((geometry) => {
      const instances = repeat(geometry, std({ roughness: 0.4, metalness: 0.3 }), bikes, false);
      instances.frustumCulled = false;
      instances.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      return instances;
    });
    const S = new THREE.Sphere(new THREE.Vector3(), 1.1);
    group.add(instances, ...l);
    sortBikes = (here, F) => {
      const src = instances.instanceMatrix.array as Float32Array;
      const n = [0, 0];
      for (let i = 0; i < bikes.length; i++) {
        const b = i * 16;
        if (Math.abs(src[b + 5]) < 0.5) continue;
        S.center.set(src[b + 12], src[b + 13] + 0.6, src[b + 14]);
        if (!F.intersectsSphere(S)) continue;
        const k = Math.hypot(src[b + 12] - here.x, src[b + 14] - here.z) < 15 ? 0 : 1;
        (l[k].instanceMatrix.array as Float32Array).set(src.subarray(b, b + 16), n[k]++ * 16);
      }
      l.forEach((instances, k) => {
        instances.count = n[k];
        if (n[k]) {
          instances.instanceMatrix.clearUpdateRanges();
          instances.instanceMatrix.addUpdateRange(0, n[k] * 16);
          instances.instanceMatrix.needsUpdate = true;
        }
      });
    };
  }
  // Furniture placed according to common practice, for lack of a survey: barriers and bollards near crossings, traffic light cabinet, bins of the buildings.
  const side = (k: ReturnType<typeof closest>, s: number, u: number, m: number): V2 =>
    reversing([
      k.q[0] + Math.cos(k.heading) * u - Math.sin(k.heading) * s * (k.r.l / 2 + m),
      k.q[1] + Math.sin(k.heading) * u + Math.cos(k.heading) * s * (k.r.l / 2 + m),
    ]);
  for (const o of nodeList)
    if (o.t.highway === "crossing" && o.t["crossing:markings"] !== "no") {
      const k = closest(o.p, RC);
      if (k.d > 5) continue;
      const f = o.t.crossing === "traffic_signals";
      for (const s of [1, -1])
        for (const e of [1, -1])
          for (let i = 0; i < (f ? 3 : 2); i++) {
            const u = e * (f ? 3.2 + i * 1.62 : 2.5 + i * 1.5);
            const p = side(k, s, u, 0.42);
            const k2 = closest(p, RC);
            if (
              k2.r !== k.r ||
              Math.abs(k2.d - k.r.l / 2 - 0.42) > 0.35 ||
              onTram(p, 2.3) ||
              !isFree(p, f ? 0.8 : 0.2) ||
              nodeList.some((q) => q.t.highway === "bus_stop" && d2(q.p, p) < 9)
            )
              break;
            if (f) {
              M.fences.push(pose(p, k.heading + Math.PI / 2));
              for (const w of [-0.5, 0, 0.5]) discs.push([p[0] + Math.cos(k.heading) * w, p[1] + Math.sin(k.heading) * w, 0.24]);
            } else {
              M.bollards.push(pose(p));
              discs.push([...p, 0.07]);
            }
          }
    }
  for (const [i, f] of lights.entries()) {
    if (lights.findIndex((q) => d2(q.p, f.p) < 40) !== i) continue;
    const p = clear(edge([f.p[0] + 2, f.p[1] + 2], 2.2).p, 0.5);
    if (p) place(M.cabinets, p, toward(p), 0.35);
  }
  for (const f of F) {
    const L = d2(f.a, f.b);
    const c = Math.atan2(f.b[1] - f.a[1], f.b[0] - f.a[0]);
    const n = c + Math.PI / 2;
    if (L < 7 || f.H < 8 || random() > 0.3) continue;
    const s0 = 1.6 + random() * (L - 5);
    const p0: V2 = [f.a[0] + Math.cos(c) * s0 + Math.cos(n) * 0.5, f.a[1] + Math.sin(c) * s0 + Math.sin(n) * 0.5];
    const k = closest(p0, RC);
    if (!k.r.name || k.d - k.r.l / 2 < 2.6 || k.d > 16 || M.tubs.some((q) => d2([q.x, q.z], p0) < 34)) continue;
    const m = 2 + Math.floor(random() * 3);
    for (let i = 0; i < m; i++) {
      const p: V2 = [p0[0] + Math.cos(c) * i * 0.72, p0[1] + Math.sin(c) * i * 0.72];
      if (!isFree(p, 0.32)) break;
      M.tubs.push({ ...pose(p, n + (random() - 0.5) * 0.22), tint: random() < 0.45 ? 0xd9a514 : random() < 0.7 ? 0x2f6b3f : 0x5b2430 });
      discs.push([...p, 0.36]);
    }
  }
  group.add(erect(mats, metal), placeFurniture(M, zone));

  const color = new THREE.Color();
  let lastOnes = -1;
  return {
    group,
    visibleLenses,
    watch: (here, F) => {
      rows.watch(here, F);
      sortBikes(here, F);
    },
    discs,
    lights,
    green,
    passages,
    station,
    shops,
    shelters: shelters.map((p): V2 => [p.x, p.z]),
    shelterPoses: shelters,
    seats: M.benches,
    lamps: lamps.map((p): [number, number, number] => [p.x + Math.cos(p.heading!) * 1.75, p.y + 7.6, p.z + Math.sin(p.heading!) * 1.75]),
    animate: (t, night) => {
      shelter.night(night);
      lampGlass.emissiveIntensity = night > 0.1 ? 20 + night * 55 : 0;
      neons.forEach((material, i) => {
        material.emissiveIntensity =
          night > 0.1 ? 0.8 + 5 * night * (i % 7 === 3 && Math.sin(t * 23 + i) * Math.sin(t * 3.1 + i) > 0.86 ? 0.2 : 1) : i % 2 ? 0.35 : 0;
      });
      const s = Math.floor(t * 2);
      if (s === lastOnes || !lenses.length) return;
      lastOnes = s;
      pf.forEach((p, i) => {
        const v = green(lights[p.tint!], t);
        [2, 1, 0].forEach((e, k) => {
          lenses[k].setColorAt(
            i,
            e === v
              ? color.setRGB(
                  ...([
                    [0.1, 2.6, 0.9],
                    [3, 1.4, 0.1],
                    [3.2, 0.12, 0.08],
                  ][e] as [number, number, number]),
                )
              : color.set([0x04140c, 0x1a0e02, 0x1a0404][e]),
          );
        });
      });
      for (const instances of lenses) instances.instanceColor!.needsUpdate = true;
    },
  };
}
