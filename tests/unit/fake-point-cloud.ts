/** A laser point: Lambert-93 position and altitude in meters, then its LiDAR HD class. */
export type LaserPoint = [x: number, y: number, z: number, classification: number];

// Sizes in bytes, set by the LAS 1.4, LAZ and COPC formats.
const HEADER = 375;
const RECORD = 54 + 160;
const POINT = 30;
const BLOCK = POINT + 10 * 4;
const NODE = 32;

/**
 * A file that tools/zone/point-cloud.ts reads like a real LiDAR HD tile: it holds what the reader looks at, the rest stays at zero.
 * LAZ writes the first point of a block uncompressed: with one point per block, no compressor is needed.
 */
export function pointCloudFile(points: LaserPoint[]) {
  const nodes = HEADER + RECORD + points.length * BLOCK;
  const file = Buffer.alloc(nodes + points.length * NODE);
  file.write("LASF");
  file.set([1, 4], 24); // version
  file.writeUInt16LE(HEADER, 94);
  file.writeUInt32LE(1, 100); // number of records
  file.writeUInt8(6, 104); // point format of LiDAR HD
  file.writeUInt16LE(POINT, 105);
  for (const scale of [131, 139, 147]) file.writeDoubleLE(0.01, scale); // positions in centimeters

  file.write("copc", HEADER + 2);
  file.writeUInt16LE(1, HEADER + 18);
  file.writeUInt16LE(160, HEADER + 20);
  const tree = HEADER + 54;
  file.writeDoubleLE(1e7, tree + 24); // half side of its cube, wide enough to hold all of France
  file.writeUInt32LE(nodes, tree + 40);
  file.writeUInt32LE(points.length * NODE, tree + 48);

  points.forEach(([x, y, z, classification], i) => {
    const block = HEADER + RECORD + i * BLOCK;
    [x, y, z].forEach((v, axis) => {
      file.writeInt32LE(Math.round(v * 100), block + axis * 4);
    });
    file.writeUInt8(classification, block + 16);
    const node = nodes + i * NODE;
    file.writeInt32LE(i, node + 12); // two nodes never have the same key
    file.writeUInt32LE(block, node + 16);
    file.writeInt32LE(BLOCK, node + 24);
    file.writeInt32LE(1, node + 28); // number of points
  });
  return file;
}
