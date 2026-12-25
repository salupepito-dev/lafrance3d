import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import type { Zone } from "../../src/data/zone.ts";
import { Obstacles } from "../../src/game/obstacles.ts";
import type { V2 } from "../../src/shared/coordinates.ts";
import { d2 } from "../../src/shared/geometry.ts";
import { buildStreet } from "../../src/world/street/street.ts";

/** Posters and stop names are drawn on canvases: nobody looks at them here, so this one accepts every call and does nothing. */
const context: object = new Proxy(() => context, { get: (_, key) => (key === "width" ? 0 : context), set: () => true });
Object.assign(globalThis, { document: { createElement: () => ({ getContext: () => context }) } });

/** Usual place of the pole: 2.7 m past the stop, which is at x = 0, 6 m from the axis of the street. */
const USUAL: V2 = [2.7, 6];

/**
 * Bus stop of a made-up street that runs east along z = 0, 8 m wide on the map.
 * `curb`: how far from the axis the carriageway is drawn, at each x. `surveyedBin`: where OpenStreetMap puts a litter bin.
 */
function busStop(curb: (x: number) => number, surveyedBin: V2 = [20, 6]) {
  const ends = [
    [-40, 0],
    [40, 0],
  ];
  const zone = {
    frame: { x0: -50, z0: -50, x1: 50, z1: 50 },
    roads: [{ pts: ends, name: null, width: 7, nature: "Route", direction: "Sens direct", level: 0 }],
    osm: [
      { id: "stop", pts: [[0, 6]], tags: { highway: "bus_stop" } },
      { id: "bin", pts: [surveyedBin], tags: { amenity: "waste_basket" } },
    ],
    buildings: [],
    water: [],
    stations: [],
  } as unknown as Zone;
  const flat = () => 0;
  const road = (x: number, z: number) => (Math.abs(z) < curb(x) ? 1 : 0);
  const { group, discs } = buildStreet(zone, [], [], new Obstacles([], zone), flat, [], [], flat, false, road);
  const obstacles = (radius: number) => discs.filter((d) => d[2] === radius).map(([x, z]): V2 => [x, z]);
  const [pole] = obstacles(0.08);
  const [bin] = obstacles(0.3);
  assert.ok(pole, "the pole is an obstacle");

  const feet: V2[] = [];
  const names: V2[] = [];
  group.traverse((o) => {
    if (!(o instanceof THREE.InstancedMesh)) return;
    const [x, y, z] = o.instanceMatrix.array.slice(12, 15);
    (y > 2 ? names : feet).push([x, z]);
  });
  assert.ok(
    feet.some((p) => d2(p, pole) < 1e-6),
    "the obstacle is where the pole is drawn",
  );
  return { pole, names, bin };
}

test("bus stop: its pole is an obstacle, at its usual place when that is on the sidewalk", () => {
  const { pole } = busStop(() => 4);
  assert.ok(d2(pole, USUAL) < 1e-6, `${pole}`);
});

test("bus stop: where the carriageway widens past the shelter, the pole stands behind the curb with its name", () => {
  const { pole, names } = busStop((x) => (x < 1.5 ? 4 : 8));
  assert.ok(pole[1] > 8.25 && pole[1] < 9, `${pole}`);
  assert.ok(names.length && names.every((p) => d2(p, pole) < 0.6), `${names}`);
});

test("bus stop: a bin surveyed on the pole is placed beside it", () => {
  const { pole, bin } = busStop(() => 4, USUAL);
  assert.ok(d2(bin, pole) >= 0.38, `${bin}`);
});
