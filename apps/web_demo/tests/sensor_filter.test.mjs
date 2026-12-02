import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ToFSensorFilter } from '../src/sensor_filter.ts';

const testDir = path.dirname(fileURLToPath(import.meta.url));
const qRaised = new Float32Array(18);
qRaised[1] = -0.82; // L1 femur raised
qRaised[7] = -0.82; // L2 femur raised
const qDown = new Float32Array(18);
qDown[1] = -0.35;
qDown[7] = -0.35;

test('1. Beat 17 scenario: 0.23m side wall + 3-frame L2 self-hit @0.06m stays locked at 0.23m', () => {
  const f = new ToFSensorFilter();
  const rawSeq = [0.23, 0.23, 0.23, 0.06, 0.06, 0.06, 0.23];
  const out = rawSeq.map((d, i) =>
    f.filter({ clearLeft: d, clearRight: 1.0, clearCeil: 1.0 }, i >= 3 && i <= 5 ? qRaised : qDown).clearLeft
  );
  for (const v of out) {
    assert.ok(Math.abs(v - 0.23) < 1e-6, `Expected 0.23m, got ${v}`);
  }
});

test('2. Real CAD L2 knee distance: 0.50m open + 3-frame hit @0.09-0.11m stays 0.50m', () => {
  const f = new ToFSensorFilter();
  const rawSeq = [0.50, 0.50, 0.50, 0.09, 0.11, 0.10, 0.50];
  const out = rawSeq.map((d, i) =>
    f.filter({ clearLeft: d, clearRight: 1.0, clearCeil: 1.0 }, i >= 3 && i <= 5 ? qRaised : qDown).clearLeft
  );
  for (const v of out) {
    assert.ok(Math.abs(v - 0.50) < 1e-6, `Expected 0.50m, got ${v}`);
  }
});

test('3. Narrow 0.18m squeeze tunnel + L1/L2 hit @0.06m avoids panic drop', () => {
  const f = new ToFSensorFilter();
  const rawSeq = [0.18, 0.18, 0.18, 0.06, 0.06, 0.18];
  const out = rawSeq.map((d, i) =>
    f.filter({ clearLeft: d, clearRight: 1.0, clearCeil: 1.0 }, i >= 3 && i <= 4 ? qRaised : qDown).clearLeft
  );
  for (const v of out) {
    assert.ok(Math.abs(v - 0.18) < 1e-6, `Expected 0.18m, got ${v}`);
  }
});

test('4. Real approaching wall tracks down to <=0.08m even with raised legs (zero blind freeze)', () => {
  const f = new ToFSensorFilter();
  const rawSeq = [0.35, 0.28, 0.21, 0.14, 0.08, 0.05];
  const out = rawSeq.map((d) =>
    f.filter({ clearLeft: d, clearRight: 1.0, clearCeil: 1.0 }, qRaised).clearLeft
  );
  assert.ok(out[out.length - 1] <= 0.08 + 1e-6, `Expected <= 0.08m on close wall, got ${out[out.length - 1]}`);
});

test('5. Sudden real doorway corner (1.00 -> 0.20m) while leg raised passes cleanly', () => {
  const f = new ToFSensorFilter();
  const rawSeq = [1.00, 1.00, 1.00, 0.20, 0.20, 0.20];
  const out = rawSeq.map((d) =>
    f.filter({ clearLeft: d, clearRight: 1.0, clearCeil: 1.0 }, qRaised).clearLeft
  );
  assert.ok(Math.abs(out[out.length - 1] - 0.20) < 1e-6, `Expected 0.20m corner pass, got ${out[out.length - 1]}`);
});

test('6. 1-frame multipath glitch (0.55 -> 0.16 -> 0.55) with legs DOWN blocked by Median-3', () => {
  const f = new ToFSensorFilter();
  const rawSeq = [0.55, 0.55, 0.55, 0.16, 0.55];
  const out = rawSeq.map((d) =>
    f.filter({ clearLeft: d, clearRight: 1.0, clearCeil: 1.0 }, qDown).clearLeft
  );
  for (const v of out) {
    assert.ok(Math.abs(v - 0.55) < 1e-6, `Expected 0.55m, got ${v}`);
  }
});

test('7. Real MuJoCo mode 2 Hero climb rollout against 0.23m wall yields zero ghost walls', () => {
  const rolloutPath = path.resolve(testDir, '../public/assets/webinar/real_mujoco_rollouts.json');
  const dataset = JSON.parse(fs.readFileSync(rolloutPath, 'utf-8'));
  const stride = dataset.stride;
  const numFrames = dataset.numFrames;
  const arr = dataset.modes[2].frames[12];
  const f = new ToFSensorFilter();
  const q = new Float32Array(18);

  let injectedHits = 0;
  let minFiltered = Infinity;

  for (let frame = 0; frame < numFrames; frame++) {
    const base = frame * stride;
    for (let j = 0; j < 18; j++) {
      q[j] = arr[base + 7 + j] * 0.001;
    }
    const legRaised = q[1] < -0.62 || q[7] < -0.62;
    const rawDist = legRaised ? 0.08 : 0.23;
    if (legRaised) injectedHits++;
    const out = f.filter({ clearLeft: rawDist, clearRight: 1.0, clearCeil: 1.0 }, q).clearLeft;
    if (out < minFiltered) minFiltered = out;
  }

  assert.ok(injectedHits > 20, `Expected significant raised frames in climb rollout, got ${injectedHits}`);
  assert.ok(minFiltered >= 0.22, `Expected zero ghost wall (<0.22m), got min=${minFiltered}`);
});
