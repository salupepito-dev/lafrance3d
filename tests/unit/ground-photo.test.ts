import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import sharp from "sharp";
import { bareGround } from "../../tools/zone/ground-photo.ts";

/** A made-up square of 100 m and its buildings: west, south, east, north, height. */
const SQUARE = { xmin: 0, ymin: 0, xmax: 100, ymax: 100 };
const BUILDINGS = [
  [20, 60, 35, 80, 15],
  [55, 55, 75, 70, 10],
  [40, 20, 50, 40, 20],
];
const SUN = { azimuth: 230, height: 42 };
const SUNLIT = 150;

const heightAt = (x: number, y: number) => BUILDINGS.find(([x0, y0, x1, y1]) => x > x0 && x < x1 && y > y0 && y < y1)?.[4] ?? 0;
/** Does a building hide the sun from this point of the ground? */
function shaded(x: number, y: number) {
  const azimuth = (SUN.azimuth * Math.PI) / 180;
  const rise = Math.tan((SUN.height * Math.PI) / 180);
  for (let d = 0.2; d < 40; d += 0.2) if (heightAt(x + d * Math.sin(azimuth), y + d * Math.cos(azimuth)) > d * rise) return true;
  return false;
}

/** The square seen from the sky, with the shadows of its buildings. */
async function photograph(file: string) {
  const side = 250;
  const pixels = Buffer.alloc(side * side);
  for (let k = 0; k < pixels.length; k++) {
    const x = ((k % side) + 0.5) / 2.5;
    const y = 100 - (Math.floor(k / side) + 0.5) / 2.5;
    pixels[k] = heightAt(x, y) ? 110 : shaded(x, y) ? 75 : SUNLIT;
  }
  await sharp(pixels, { raw: { width: side, height: side, channels: 1 } })
    .toColourspace("srgb")
    .png()
    .toFile(file);
}

test("ground photo: the sun is found and the cast shadows go away, at any altitude", async (t) => {
  const folder = mkdtempSync(path.join(os.tmpdir(), "lafrance3d-"));
  t.after(() => rmSync(folder, { recursive: true }));
  const photo = path.join(folder, "photo.png");
  const output = path.join(folder, "ground.webp");
  await photograph(photo);
  for (const altitude of [33, 167, 1200]) {
    const surface = (x: number, y: number) => altitude + heightAt(x, y);
    const flat = () => altitude;
    const sun = await bareGround(photo, SQUARE, surface, flat, [], () => false, output);
    assert.ok(
      Math.abs(sun.azimuth - SUN.azimuth) < 4 && Math.abs(sun.height - SUN.height) < 4,
      `ground at ${altitude} m: sun found at ${sun.azimuth}°, ${sun.height}°`,
    );
    const { min } = (await sharp(output).stats()).channels[0];
    assert.ok(min > SUNLIT - 15, `ground at ${altitude} m: a shadow of ${min} is left on a ground of ${SUNLIT}`);
  }
});
