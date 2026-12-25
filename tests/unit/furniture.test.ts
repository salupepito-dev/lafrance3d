import assert from "node:assert/strict";
import test from "node:test";
import type { Zone } from "../../src/data/zone.ts";
import { Obstacles } from "../../src/game/obstacles.ts";
import type { V2 } from "../../src/shared/coordinates.ts";
import { buildStreet } from "../../src/world/street/street.ts";

/** The street draws plans on canvases: nobody looks at them here. */
const context = new Proxy({}, { get: () => () => ({ width: 0 }), set: () => true });
Object.assign(globalThis, { document: { createElement: () => ({ getContext: () => context }) } });

/** Edge of the carriageway as it is drawn, in a made-up street that runs along z = 0. The national map says 4 m. */
const CURB = 9;

/** Where a glass container ends up when OpenStreetMap puts it at `p`. */
function container(p: V2): V2 {
  const ends = [
    [-40, 0],
    [40, 0],
  ];
  const zone = {
    frame: { x0: -50, z0: -50, x1: 50, z1: 50 },
    roads: [{ pts: ends, name: null, width: 7, nature: "Route", direction: "Sens direct", level: 0 }],
    osm: [{ id: "container", pts: [p], tags: { amenity: "recycling" } }],
    buildings: [],
    water: [],
    stations: [],
  } as unknown as Zone;
  const flat = () => 0;
  const road = (_: number, z: number) => (Math.abs(z) < CURB ? 1 : 0);
  const { discs } = buildStreet(zone, [], [], new Obstacles([], zone), flat, [], [], flat, false, road);
  assert.equal(discs.length, 1, "the container is there, alone in the street");
  return [discs[0][0], discs[0][1]];
}

test("container: on a carriageway wider than the map says, it moves to the closest sidewalk", () => {
  for (const side of [1, -1]) {
    const [x, z] = container([0, 7.75 * side]);
    assert.ok(z * side > CURB, `${z} is still on the carriageway`);
    assert.ok(Math.hypot(x, z - 7.75 * side) < 2, `${x}, ${z} is too far`);
  }
});

test("container: on the sidewalk already, it stays where OpenStreetMap puts it", () => {
  assert.deepEqual(container([0, CURB + 0.5]), [0, CURB + 0.5]);
});
