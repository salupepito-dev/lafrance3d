import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

// Alone in its file: it takes a few seconds, and Node runs the files side by side.
test("a new district is built to the end, every height is a number", (t) => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "lafrance3d-"));
  t.after(() => rmSync(tmp, { recursive: true }));
  const env = { ...process.env, LAFRANCE3D_CACHE: `${tmp}/raw`, LAFRANCE3D_OUTPUT: `${tmp}/zones`, LAFRANCE3D_SURVEYS: `${tmp}/surveys` };
  const run = (tool: string, ...options: string[]) => {
    const command = ["--import", "tsx", "--import", "./tests/unit/fake-network.ts", `tools/zone/${tool}.ts`, ...options];
    const { status, stdout, stderr } = spawnSync(process.execPath, command, { env, encoding: "utf8" });
    // After a crash, Node also prints the minified code of laz-perf: without it, the cause can be read.
    assert.equal(status, 0, `${stdout}${stderr}`.replace(/.{500,}/g, "..."));
  };
  const file = (name: string) => `${tmp}/zones/93-seine-saint-denis/madeuptown/made-up-street/${name}.json`;
  const read = (name: string) => JSON.parse(readFileSync(file(name), "utf8"));

  run("download", "--place", "made up", "--name", "Made-up street", "--no-photos");
  // Lighting the whole square takes half a minute: only the north of the street is kept.
  const bounds = { xmin: 700101, ymin: 6600143, xmax: 700149, ymax: 6600177 };
  writeFileSync(file("zone"), JSON.stringify({ ...read("zone"), bounds }));
  run("build", "--zone", "made-up-street");

  assert.deepEqual(read("volumes").offsets, [
    { id: "WEST2", bdtopo: 15, lidar: 15 },
    { id: "EAST2", bdtopo: 12, lidar: 15 },
  ]);
  assert.equal(read("trees").trees.length, 1);
  assert.equal(read("city").cars.length, 1);
});
