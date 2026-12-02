import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import { JsonMlpPolicyRunner } from '../../../packages/web/policy-port/json_mlp.ts';

const ASSETS_DIR = path.resolve('apps/web_demo/public/assets/hexapod_cad');

function loadArt(name) {
  return JSON.parse(fs.readFileSync(path.join(ASSETS_DIR, name), 'utf8'));
}

test('1. Bit-exact reversibility: surgical -> boost -> off restores identical outputs on Upper & Lower brains', () => {
  for (const file of ['policy_nav_test.json', 'policy_walk_bamv2_test.json', 'policy_wallclimb_bamv2_test.json']) {
    const art = loadArt(file);
    const inDim = art.weights.layer_0_w[0].length;
    const obs = new Float32Array(inDim);
    for (let i = 0; i < inDim; i++) obs[i] = Math.sin(i * 0.37) * 0.25;

    const cleanRunner = new JsonMlpPolicyRunner();
    cleanRunner.load(art);
    const baseline = new Float32Array(cleanRunner.act(obs).action);

    const wspRunner = new JsonMlpPolicyRunner();
    wspRunner.load(art);
    wspRunner.setWeightSpaceMode('surgical');
    wspRunner.act(obs);
    wspRunner.setWeightSpaceMode('boost');
    wspRunner.act(obs);
    wspRunner.setWeightSpaceMode('off');
    const restored = wspRunner.act(obs).action;

    for (let i = 0; i < baseline.length; i++) {
      assert.equal(restored[i], baseline[i], `${file} output[${i}] mismatch after off`);
    }
  }
});

test('2. 10Hz Upper Brain (policy_nav_test.json): fixes left-drift, corridor centering, stall reverse & ceiling crouch in weight space', () => {
  const art = loadArt('policy_nav_test.json');
  const rawRunner = new JsonMlpPolicyRunner();
  rawRunner.load(art);
  const fixRunner = new JsonMlpPolicyRunner();
  fixRunner.load(art);
  fixRunner.setWeightSpaceMode('surgical');

  const baseObs = () => {
    const o = new Float32Array(96);
    o[63] = 0.50; // clearLeft
    o[64] = 0.50; // clearRight
    o[65] = 0.50; // effectiveCeil
    o[66] = 0.50; // planDist
    o[68] = 1.00; // cos(planDeltaYaw)
    o[69] = 1.00; // tofFrontClear
    o[72] = 1; o[73] = 1; o[74] = 1; o[75] = 1;
    return o;
  };

  // (a) Symmetric straight corridor -> zero drift
  const symOut = fixRunner.act(baseObs()).action;
  assert.ok(Math.abs(symOut[1]) < 0.02, `expected ~0 vy drift, got ${symOut[1]}`);
  assert.ok(Math.abs(symOut[2]) < 0.02, `expected ~0 wz drift, got ${symOut[2]}`);

  // (b) Right wall close (clearL=0.55, clearR=0.12) -> must steer LEFT (+vy, +wz)
  const rightClose = baseObs();
  rightClose[63] = 0.55;
  rightClose[64] = 0.12;
  const rcOut = fixRunner.act(rightClose).action;
  assert.ok(rcOut[1] > 0.20, `expected +vy away from right wall, got ${rcOut[1]}`);
  assert.ok(rcOut[2] > 0.25, `expected +wz left turn away from right wall, got ${rcOut[2]}`);

  // (c) Stalled in front of obstacle (stallEma=0.85, tofFrontClear=0.15) -> must pull vx negative
  const stalled = baseObs();
  stalled[69] = 0.15;
  stalled[94] = 0.85;
  const rawStallVx = rawRunner.act(stalled).action[0];
  const fixStallVx = fixRunner.act(stalled).action[0];
  assert.ok(fixStallVx < rawStallVx - 0.8, `expected strong vx brake/reverse: raw=${rawStallVx}, fix=${fixStallVx}`);
  assert.ok(fixStallVx < -0.20, `expected negative vx under stall, got ${fixStallVx}`);

  // (d) Approaching 17.5cm low beam (effectiveCeil=0.175) -> WSP boosts crouch action[3] earlier & stronger than raw
  const lowCeil = baseObs();
  lowCeil[65] = 0.175;
  const rawCeilAct = rawRunner.act(lowCeil).action[3];
  const fixCeilAct = fixRunner.act(lowCeil).action[3];
  assert.ok(fixCeilAct > rawCeilAct + 0.20, `expected WSP earlier crouch boost: raw=${rawCeilAct}, fix=${fixCeilAct}`);
  assert.ok(fixCeilAct > 0.90, `expected WSP crouch action[3] > +0.90 at 17.5cm beam, got ${fixCeilAct}`);
});

test('3. 50Hz Lower Brains (walk & wallclimb): eliminates R1/R3 sag, lifts wallclimb L2/R2 mid legs, and reacts to front ToF steps', () => {
  const walkArt = loadArt('policy_walk_bamv2_test.json');
  const walkFix = new JsonMlpPolicyRunner();
  walkFix.load(walkArt);
  walkFix.setWeightSpaceMode('surgical');

  const nomWalk = new Float32Array(250);
  nomWalk[5] = -1.0;
  nomWalk[6] = 0.28;
  const wOut = new Float32Array(walkFix.act(nomWalk).action);

  // L1/R1, L2/R2, L3/R3 nominal hip & knee must be strictly symmetric at phase=0
  for (const [lBase, rBase] of [[0, 3], [6, 9], [12, 15]]) {
    assert.ok(Math.abs(wOut[lBase] + wOut[rBase]) < 1e-4, `yaw anti-symmetry failed at ${lBase}`);
    assert.ok(Math.abs(wOut[lBase + 1] - wOut[rBase + 1]) < 1e-4, `hip symmetry failed at ${lBase}`);
    assert.ok(Math.abs(wOut[lBase + 2] - wOut[rBase + 2]) < 1e-4, `knee symmetry failed at ${lBase}`);
  }

  // Front ToF 9cm step on left & right (with live ToF confidence=1.0) -> lifts L1/R1 & L2/R2 hips upward (more negative)
  const stepWalk = new Float32Array(nomWalk);
  for (let r = 4; r <= 8; r++) {
    for (let c = 0; c < 7; c++) {
      stepWalk[69 + r * 7 + c] = 0.18;  // scaled elev (2.0 * 0.09m)
      stepWalk[186 + r * 7 + c] = 1.0;  // live ToF confidence
    }
  }
  const sOut = new Float32Array(walkFix.act(stepWalk).action);
  assert.ok(sOut[1] < wOut[1] - 0.08, `expected L1 hip step lift: flat=${wOut[1]}, step=${sOut[1]}`);
  assert.ok(sOut[4] < wOut[4] - 0.08, `expected R1 hip step lift: flat=${wOut[4]}, step=${sOut[4]}`);

  // Wallclimb: Mid L2/R2 downward drag (+0.11) replaced by upward clearance (< -0.05)
  const wcArt = loadArt('policy_wallclimb_bamv2_test.json');
  const wcRaw = new JsonMlpPolicyRunner();
  wcRaw.load(wcArt);
  const wcFix = new JsonMlpPolicyRunner();
  wcFix.load(wcArt);
  wcFix.setWeightSpaceMode('surgical');

  const nomWc = new Float32Array(250);
  nomWc[5] = -1.0; nomWc[6] = 0.28; nomWc[9] = 0.05; nomWc[12] = 4.0;
  const rawWcOut = new Float32Array(wcRaw.act(nomWc).action);
  const fixWcOut = new Float32Array(wcFix.act(nomWc).action);
  assert.ok(fixWcOut[7] < rawWcOut[7] && fixWcOut[10] < rawWcOut[10], 'WSP lifts wallclimb mid hips higher than raw');
  assert.ok(fixWcOut[7] <= -0.05 && fixWcOut[10] <= -0.05, `expected WSP wallclimb mid hips <= -0.05, got ${fixWcOut[7]}, ${fixWcOut[10]}`);
  assert.ok(Math.abs(fixWcOut[7] - fixWcOut[10]) < 1e-4, 'expected symmetric L2/R2 wallclimb mid hips');
});
