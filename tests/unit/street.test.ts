import assert from "node:assert/strict";
import test from "node:test";
import type { Zone } from "../../src/data/zone.ts";
import { Obstacles } from "../../src/game/obstacles.ts";
import type { V2 } from "../../src/shared/coordinates.ts";
import { buildStreet } from "../../src/world/street/street.ts";

/** The street draws plans and signs on canvases: nobody looks at them here. */
const context = new Proxy({}, { get: () => () => ({ width: 0 }), set: () => true });
Object.assign(globalThis, { document: { createElement: () => ({ getContext: () => context }) } });

/**
 * Traffic lights of a made-up street that runs east along z = 0, 8 m wide on the map, with a stop line at x = 0.
 * `carriageway`: what is really drawn, as ranges of z. `corners`: sidewalks standing in it, as [x0, z0, x1, z1].
 */
function lightsOn(
  carriageway: V2[],
  { twoWay = false, trunk, wall, corners = [] }: { twoWay?: boolean; trunk?: V2; wall?: [V2, V2]; corners?: number[][] } = {},
) {
  const ends = [
    [-40, 0],
    [40, 0],
  ];
  const zone = {
    frame: { x0: -50, z0: -50, x1: 50, z1: 50 },
    roads: [{ pts: ends, name: null, width: twoWay ? 6.4 : 7, nature: "Route", direction: twoWay ? "Double sens" : "Sens direct", level: 0 }],
    osm: [{ id: "light", pts: [[0, 0]], tags: { highway: "traffic_signals" } }],
    buildings: [],
    water: [],
    stations: [],
  } as unknown as Zone;
  const walls = new Obstacles([], zone);
  if (wall) walls.addWalls([wall]);
  const trees = trunk ? [[trunk[0], 0, trunk[1], 12, 3]] : [];
  const flat = () => 0;
  const onCorner = (x: number, z: number) => corners.some(([x0, z0, x1, z1]) => x > x0 && x < x1 && z > z0 && z < z1);
  const road = (x: number, z: number) => (carriageway.some(([from, to]) => z > from && z < to) && !onCorner(x, z) ? 1 : 0);
  const { visibleLenses } = buildStreet(zone, [], [], walls, flat, [], trees, flat, false, road);
  // A lens is 16 cm in front of its pole. `east`: 1 when it faces east, -1 when it faces west.
  return visibleLenses(0).map(({ x, z, dx = 0, dz = 0 }) => ({ x: x - dx * 0.16, z: z - dz * 0.16, east: dx }));
}
const close = (a: number, b: number, margin = 1e-6) => assert.ok(Math.abs(a - b) <= margin, `${a} instead of ${b}`);
/** Where the national map puts the light: before the stop line, 65 cm beside its 8 m of street. */
const USUAL = { x: -2.5, z: 4.65 };

test("traffic light: beside the carriageway already, it stays where it is", () => {
  const lights = lightsOn([[-4, 4]]);
  assert.equal(lights.length, 1);
  close(lights[0].x, USUAL.x);
  close(lights[0].z, USUAL.z);
  close(lights[0].east, -1);
});

test("traffic light: on a wider carriageway, it moves sideways behind the curb and still faces its traffic", () => {
  const [light] = lightsOn([[-4, 9]]);
  close(light.x, USUAL.x);
  close(light.z, 9.5, 0.3);
  close(light.east, -1);
});

test("traffic light: each direction of a two-way street keeps its own side", () => {
  const [eastbound, westbound] = lightsOn([[-9, 9]], { twoWay: true });
  close(eastbound.z, 9.5, 0.3);
  close(eastbound.east, -1);
  close(westbound.z, -9.5, 0.3);
  close(westbound.east, 1);
});

test("traffic light: it stops on the first island, even a narrow one", () => {
  const island = (from: number, to: number) => {
    const lanes: V2[] = [
      [-4, from],
      [to, 20],
    ];
    return lightsOn(lanes)[0].z;
  };
  close(island(7, 10), 7.5, 0.3);
  close(island(7, 7.8), 7.4, 0.15);
});

/** Corner of the street the traffic comes from, on its right: 5.5 m away from the usual place of the light. */
const CORNER = [-30, 7, -7, 30];

test("traffic light: on an open square, it goes to the closest sidewalk on the right of its traffic", () => {
  const asCloseButPastTheCrossing = [2, 7, 25, 30];
  const closerOnTheLeft = [-6, -2, 2, 3];
  const [light] = lightsOn([[-9, 30]], { corners: [asCloseButPastTheCrossing, closerOnTheLeft, CORNER] });
  close(light.x, -7.5, 0.3);
  close(light.z, 7.5, 0.3);
  close(light.east, -1);
});

test("traffic light: a sidewalk found sideways comes first, even if a corner is closer", () => {
  const [light] = lightsOn([[-4, 15]], { corners: [CORNER] });
  close(light.x, USUAL.x);
  close(light.z, 15.5, 0.3);
});

test("traffic light: with no sidewalk within reach, or a building in between, it stays where it is", () => {
  const tooFar = [-30, 14, -12, 30];
  const [light] = lightsOn([[-4, 30]], { corners: [tooFar] });
  close(light.x, USUAL.x);
  close(light.z, USUAL.z);
  const facade: [V2, V2] = [
    [-40, 9],
    [40, 9],
  ];
  close(lightsOn([[-4, 9]], { wall: facade })[0].z, USUAL.z);
});

test("traffic light: a tree behind the curb does not make it disappear", () => {
  const [light] = lightsOn([[-4, 9]], { trunk: [-2.5, 9.6] });
  assert.ok(light.z > 9.25 && Math.abs(light.z - 9.6) > 0.48, `${light.z}`);
});
