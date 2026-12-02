import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { UsarTerrainCourse } from '../src/terrain.ts';
import { buildObservationVector } from '../../../packages/web/observations/builder.ts';
import { JsonMlpPolicyRunner } from '../../../packages/web/policy-port/json_mlp.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ASSETS_DIR = path.resolve(__dirname, '../public/assets/hexapod_cad');

test('1. UsarTerrainCourse -15deg ToF cone writes live confidence=1.0 on front hits and 0.0 on unseen cells', () => {
  const course = new UsarTerrainCourse();
  course.addAABBManual(0.36, 0.0, 0.06, 0.14, 0.30);

  // Face +X toward 60mm step
  course.updateFromFrontTofRays(0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0, false);
  const grid = course.computeElevationGrid(0.0, 0.0, 0.06, 0.0, undefined, false, -0.22, 0.35);

  let maxFrontElev = -1;
  let maxFrontConf = 0;
  for (let i = 0; i < 63; i++) {
    if (course.gridLocalX[i] >= 0.20 && Math.abs(course.gridLocalY[i]) <= 0.12) {
      if (grid[i] > maxFrontElev) maxFrontElev = grid[i];
      if (course.gridConfidence[i] > maxFrontConf) maxFrontConf = course.gridConfidence[i];
    }
  }
  assert.ok(maxFrontElev > 0.045, `Expected step elevation > 0.045m, got ${maxFrontElev}`);
  assert.ok(maxFrontConf >= 0.80, `Expected high confidence >= 0.80, got ${maxFrontConf}`);

  // Turn 180 deg instantaneously without scanning -> far cells behind robot (now ahead) must be unseen (conf=0, elev=0)
  const gridBack = course.computeElevationGrid(0.0, 0.0, 0.06, Math.PI, undefined, false, -0.22, 0.35);
  let unseenCount = 0;
  for (let i = 0; i < 63; i++) {
    if (course.gridLocalX[i] >= 0.25) {
      assert.equal(course.gridConfidence[i], 0.0, `Expected unseen cell conf=0 at idx ${i}`);
      assert.equal(gridBack[i], 0.0, `Expected unseen cell deltaZ=0 at idx ${i}`);
      unseenCount++;
    }
  }
  assert.ok(unseenCount > 0);
});

test('2. Rolling odometry confidence decays smoothly with age and auto-resets on backward time jump', () => {
  const course = new UsarTerrainCourse();
  course.addAABBManual(0.36, 0.0, 0.06, 0.14, 0.30);
  course.updateFromFrontTofRays(0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0, false);

  // Move time forward to 3.0s while looking away (-90 deg) so old +X cells age without refresh
  course.updateFromFrontTofRays(0.0, 0.0, 0.06, -Math.PI / 2, 0.0, 0.0, 3.0, 0.0, false);
  course.computeElevationGrid(0.0, 0.0, 0.06, 0.0, undefined, false, -0.22, 0.35);

  let decayedSeen = 0;
  for (let i = 0; i < 63; i++) {
    if (course.gridLocalX[i] >= 0.24 && Math.abs(course.gridLocalY[i]) <= 0.06) {
      const c = course.gridConfidence[i];
      if (c > 0.0) {
        assert.ok(c < 0.75 && c >= 0.10, `Expected decayed memory confidence in [0.10, 0.75), got ${c}`);
        decayedSeen++;
      }
    }
  }
  assert.ok(decayedSeen > 0, 'Expected aged memory cells to survive with decayed confidence');

  // NaN input guard must not corrupt state
  course.updateFromFrontTofRays(Number.NaN, 0.0, 0.06, 0.0, 0.0, 0.0, 3.1, 0.0, false);

  // Backward time jump (3.0 -> 0.02) auto-resets memory cleanly
  course.updateFromFrontTofRays(0.0, 0.0, 0.06, -Math.PI / 2, 0.0, 0.0, 0.02, 0.0, false);
  course.computeElevationGrid(0.0, 0.0, 0.06, 0.0, undefined, false, -0.22, 0.35);
  for (let i = 0; i < 63; i++) {
    if (course.gridLocalX[i] >= 0.25) {
      assert.equal(course.gridConfidence[i], 0.0, 'Old +X memory must be cleared on backward time jump');
    }
  }
});

test('3. Web ObsBuilder builds 250D BAM v3 obs cleanly, sanitizes NaN/Inf, and preserves legacy 132D specs', () => {
  const obsSpec250 = [
    { term: 'base_ang_vel', dim: 3, scale: 0.25, clip: 5.0 },
    { term: 'projected_gravity', dim: 3 },
    { term: 'command_vel', dim: 3 },
    { term: 'command_pose', dim: 4 },
    { term: 'joint_pos_rel', dim: 18 },
    { term: 'joint_vel', dim: 18, scale: 0.05 },
    { term: 'last_action', dim: 18 },
    { term: 'gait_phase', dim: 2, real_sensor: { type: 'adaptive_phase_clock', frequency_hz: 1.85 } },
    { term: 'elevation_grid', dim: 63, scale: 2.0, clip: 2.0 },
    { term: 'joint_track_err_hist', dim: 54, scale: 1.0, clip: 1.5 },
    { term: 'elevation_confidence', dim: 63, scale: 1.0, clip: 1.0 },
    { term: 'last_phase_warp', dim: 1, scale: 1.0, clip: 1.0 },
  ];

  const hist = new Float32Array(54);
  hist[0] = 2.5; // clips to 1.5
  hist[1] = Number.NaN; // sanitizes to 0.0
  const conf = new Float32Array(63).fill(0.75);
  conf[0] = 1.8; // clamps to 1.0
  conf[1] = -0.4; // clamps to 0.0

  const obs = buildObservationVector(obsSpec250, {
    state: {
      baseAngVel: [0.0, 0.0, 0.0],
      baseQuat: [1.0, 0.0, 0.0, 0.0],
      jointPos: new Float32Array(18),
      jointVel: new Float32Array(18),
    },
    command: { linVelX: 0.3, linVelY: 0.0, angVelYaw: 0.0 },
    defaultPose: new Float32Array(18),
    lastAction: new Float32Array(18),
    simTime: 1.0,
    numDof: 18,
    elevationGrid: new Float32Array(63),
    elevationConfidence: conf,
    jointTrackErrHist: hist,
    gaitPhaseRad: Math.PI / 2,
    lastPhaseWarp: -0.45,
  });

  assert.equal(obs.length, 250);
  assert.ok(Math.abs(obs[67] - 1.0) < 1e-6 && Math.abs(obs[68]) < 1e-6, 'gaitPhaseRad=pi/2 must produce [1, 0]');
  assert.ok(Math.abs(obs[132] - 1.5) < 1e-6, 'track err > 1.5 must clip to 1.5');
  assert.equal(obs[133], 0.0, 'NaN track err must sanitize to 0.0');
  assert.equal(obs[186], 1.0, 'conf > 1.0 must clamp to 1.0');
  assert.equal(obs[187], 0.0, 'conf < 0.0 must clamp to 0.0');
  assert.ok(Math.abs(obs[249] - (-0.45)) < 1e-6);

  // Legacy 132D slice without any BAM v3 context fields
  const obs132 = buildObservationVector(obsSpec250.slice(0, 9), {
    state: {
      baseAngVel: [0.0, 0.0, 0.0],
      baseQuat: [1.0, 0.0, 0.0, 0.0],
      jointPos: new Float32Array(18),
      jointVel: new Float32Array(18),
    },
    command: { linVelX: 0.0, linVelY: 0.0, angVelYaw: 0.0 },
    defaultPose: new Float32Array(18),
    lastAction: new Float32Array(18),
    simTime: 1.0,
    numDof: 18,
  });
  assert.equal(obs132.length, 132);
  assert.equal(obs132[67], 0.0);
  assert.equal(obs132[68], 1.0);

  // NaN command_vel must lock gait_phase cleanly to [0, 1] with zero NaNs
  const obsNanCmd = buildObservationVector(obsSpec250, {
    state: {
      baseAngVel: [0.0, 0.0, 0.0],
      baseQuat: [1.0, 0.0, 0.0, 0.0],
      jointPos: new Float32Array(18),
      jointVel: new Float32Array(18),
    },
    command: { linVelX: Number.NaN, linVelY: 0.0, angVelYaw: 0.0 },
    defaultPose: new Float32Array(18),
    lastAction: new Float32Array(18),
    simTime: 1.0,
    numDof: 18,
    gaitPhaseRad: 1.23,
  });
  assert.equal(obsNanCmd[67], 0.0);
  assert.equal(obsNanCmd[68], 1.0);
  assert.ok(Array.from(obsNanCmd).every(Number.isFinite));
});

test('4. Unseen cells stay strictly 0.0 under pitch/roll & addSensorNoise=true, NaN pose guarded, dynamic OBBs update', () => {
  const course = new UsarTerrainCourse();
  course.addAABBManual(0.36, 0.0, 0.06, 0.14, 0.30);
  course.updateFromFrontTofRays(0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0, false);

  // Looking backward (unseen far cells) with steep pitch=-0.35, roll=0.20, AND addSensorNoise=true
  const gridTilted = course.computeElevationGrid(0.0, 0.0, 0.06, Math.PI, undefined, true, -0.22, 0.35, -0.35, 0.20);
  let checkedUnseen = 0;
  for (let i = 0; i < 63; i++) {
    if (course.gridConfidence[i] === 0.0) {
      assert.equal(gridTilted[i], 0.0, `Unseen cell ${i} must be strictly 0.0 (got ${gridTilted[i]})`);
      checkedUnseen++;
    }
  }
  assert.ok(checkedUnseen > 0);

  // NaN pose & pitch/roll inputs must NEVER produce NaN in elevation grid
  const gridNan = course.computeElevationGrid(
    Number.NaN,
    Number.POSITIVE_INFINITY,
    Number.NaN,
    Number.NaN,
    undefined,
    true,
    -0.22,
    0.35,
    Number.NaN,
    Number.NaN
  );
  assert.ok(Array.from(gridNan).every(Number.isFinite), 'NaN inputs leaked into elevation grid');

  // Dynamic OBB brick: scan brick at x=0.34, then move brick away & re-scan -> rolling memory updates to floor
  const dynCourse = new UsarTerrainCourse();
  dynCourse.setDynamicOBBs([{ cx: 0.34, cy: 0.0, topZ: 0.055, hx: 0.06, hy: 0.05, cosYaw: Math.cos(0.4), sinYaw: Math.sin(0.4) }]);
  dynCourse.updateFromFrontTofRays(0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0, false);
  const gBrick = dynCourse.computeElevationGrid(0.0, 0.0, 0.06, 0.0, undefined, false, -0.22, 0.35);
  let maxBrickZ = 0;
  for (let i = 0; i < 63; i++) if (dynCourse.gridLocalX[i] >= 0.25 && Math.abs(dynCourse.gridLocalY[i]) <= 0.08) maxBrickZ = Math.max(maxBrickZ, gBrick[i]);
  assert.ok(maxBrickZ > 0.04, `Expected dynamic brick hit >0.04m, got ${maxBrickZ}`);

  // Brick kicked away to x=2.0 -> as robot advances 6cm so -24deg ToF row directly sweeps x=0.30, stale height clears
  dynCourse.setDynamicOBBs([{ cx: 2.0, cy: 0.0, topZ: 0.055, hx: 0.06, hy: 0.05, cosYaw: 1.0, sinYaw: 0.0 }]);
  dynCourse.updateFromFrontTofRays(0.06, 0.0, 0.06, 0.0, 0.0, 0.0, 0.40, 0.0, false);
  const gCleared = dynCourse.computeElevationGrid(0.06, 0.0, 0.06, 0.0, undefined, false, -0.22, 0.35);
  let centerClearedZ = 1;
  for (let i = 0; i < 63; i++) {
    // lx = +0.25 from torsoX=0.06 -> world x = 0.31 (where the brick was)
    if (Math.abs(dynCourse.gridLocalX[i] - 0.25) < 0.03 && Math.abs(dynCourse.gridLocalY[i]) < 0.03) {
      centerClearedZ = Math.min(centerClearedZ, Math.abs(gCleared[i]));
    }
  }
  assert.ok(centerClearedZ < 0.015, `Expected direct ToF scan to clear moved dynamic brick, got ${centerClearedZ}`);
});

test('5. Live 5-policy hot-swap stress test (250D->19D <-> 132D->18D) with shared buffers & real exported artifacts', () => {
  const files = [
    ['walk', 'policy_walk_bamv2_test.json', 250, 19],
    ['squeeze', 'policy_squeeze_bamv2_test.json', 132, 18],
    ['wallclimb', 'policy_wallclimb_bamv2_test.json', 250, 19],
    ['descent', 'policy_descent_bamv2_test.json', 132, 18],
    ['righting', 'policy_righting_bamv2_test.json', 132, 18],
  ];
  const loaded = files.map(([slot, fname, expIn, expOut]) => {
    const art = JSON.parse(fs.readFileSync(path.join(ASSETS_DIR, fname), 'utf-8'));
    const runner = new JsonMlpPolicyRunner();
    runner.load(art);
    return { slot, art, runner, expIn, expOut };
  });

  const course = new UsarTerrainCourse();
  course.addAABBManual(0.36, 0.0, 0.085, 0.14, 0.30);
  const defaultPose = new Float32Array(18);
  const jointPos = new Float32Array(18);
  const jointVel = new Float32Array(18);
  const lastAction = new Float32Array(18);
  const jointTrackErrHist = new Float32Array(54);
  let policyObsBuf = null;
  let gaitPhaseRad = 0.0;
  let lastPhaseWarp = 0.0;

  // Cycle rapidly across all 5 policies for 40 ticks (8 full hot-swap cycles)
  for (let tick = 0; tick < 40; tick++) {
    const entry = loaded[tick % loaded.length];
    const simTime = tick * 0.02;
    course.updateFromFrontTofRays(0.0 + tick * 0.005, 0.0, 0.06, 0.0, 0.0, 0.0, simTime, 0.0, true);
    const elev = course.computeElevationGrid(0.0 + tick * 0.005, 0.0, 0.06, 0.0, undefined, true, -0.22, 0.35);
    const isAdaptive = (entry.art.manifest.action_spec?.dim ?? 18) > 18;

    policyObsBuf = buildObservationVector(
      entry.art.manifest.obs_spec,
      {
        state: { baseAngVel: [0.05, -0.02, 0.1], baseQuat: [1, 0, 0, 0], jointPos, jointVel },
        command: { linVelX: 0.28, linVelY: 0.0, angVelYaw: 0.0, bodyHeight: 0.0, bodyPitch: 0.0, bodyRoll: 0.0, postureMode: 0.0 },
        defaultPose,
        lastAction,
        simTime,
        numDof: 18,
        elevationGrid: elev,
        elevationConfidence: course.gridConfidence,
        jointTrackErrHist,
        gaitPhaseRad: isAdaptive ? gaitPhaseRad : undefined,
        lastPhaseWarp: isAdaptive ? lastPhaseWarp : 0.0,
      },
      undefined,
      policyObsBuf ?? undefined
    );
    assert.equal(policyObsBuf.length, entry.expIn, `Obs dim mismatch on slot ${entry.slot}`);
    const { action } = entry.runner.act(policyObsBuf);
    assert.equal(action.length, entry.expOut, `Action dim mismatch on slot ${entry.slot}`);
    assert.ok(Array.from(action).every((v) => Number.isFinite(v) && v >= -1.0 && v <= 1.0));

    lastAction.set(action.subarray(0, 18));
    if (isAdaptive) {
      lastPhaseWarp = Math.max(-1.0, Math.min(1.0, action[18]));
      const freqMult = 1.0 + 0.5 * lastPhaseWarp;
      gaitPhaseRad = (gaitPhaseRad + 2.0 * Math.PI * 1.85 * freqMult * 0.02) % (2.0 * Math.PI);
    } else {
      lastPhaseWarp = 0.0;
      gaitPhaseRad = (2.0 * Math.PI * 1.85 * (simTime + 0.02)) % (2.0 * Math.PI);
    }
  }
});

test('6. Unified BAM v3 253D tof_clearances clamping, NaN fallback, and unified <-> righting hot-swap', () => {
  const obsSpec253 = [
    { term: 'base_ang_vel', dim: 3, scale: 0.25, clip: 5.0 },
    { term: 'projected_gravity', dim: 3 },
    { term: 'command_vel', dim: 3 },
    { term: 'command_pose', dim: 4 },
    { term: 'joint_pos_rel', dim: 18 },
    { term: 'joint_vel', dim: 18, scale: 0.05 },
    { term: 'last_action', dim: 18 },
    { term: 'gait_phase', dim: 2, real_sensor: { type: 'adaptive_phase_clock', frequency_hz: 1.85 } },
    { term: 'elevation_grid', dim: 63, scale: 2.0, clip: 2.0 },
    { term: 'joint_track_err_hist', dim: 54, scale: 1.0, clip: 1.5 },
    { term: 'elevation_confidence', dim: 63, scale: 1.0, clip: 1.0 },
    { term: 'last_phase_warp', dim: 1, scale: 1.0, clip: 1.0 },
    { term: 'tof_clearances', dim: 3, scale: 1.0, clip: 1.0 },
  ];

  const obs = buildObservationVector(obsSpec253, {
    state: {
      baseAngVel: [0.0, 0.0, 0.0],
      baseQuat: [1.0, 0.0, 0.0, 0.0],
      jointPos: new Float32Array(18),
      jointVel: new Float32Array(18),
    },
    command: { linVelX: 0.28, linVelY: 0.0, angVelYaw: 0.0 },
    defaultPose: new Float32Array(18),
    lastAction: new Float32Array(18),
    simTime: 0.5,
    numDof: 18,
    tofClearances: [0.005, 1.45, Number.NaN],
  });
  assert.equal(obs.length, 253);
  assert.ok(Math.abs(obs[250] - 0.02) < 1e-6, 'clearLeft < 0.02 must clamp to 0.02');
  assert.ok(Math.abs(obs[251] - 1.0) < 1e-6, 'clearRight > 1.0 must clamp to 1.0');
  assert.ok(Math.abs(obs[252] - 1.0) < 1e-6, 'NaN clearCeil must fallback to open 1.0');

  const unifiedPath = path.join(ASSETS_DIR, 'policy_unified_bamv3_test.json');
  const rightingPath = path.join(ASSETS_DIR, 'policy_righting_bamv2_test.json');
  if (fs.existsSync(unifiedPath) && fs.existsSync(rightingPath)) {
    const uArt = JSON.parse(fs.readFileSync(unifiedPath, 'utf-8'));
    const rArt = JSON.parse(fs.readFileSync(rightingPath, 'utf-8'));
    const uRunner = new JsonMlpPolicyRunner();
    const rRunner = new JsonMlpPolicyRunner();
    uRunner.load(uArt);
    rRunner.load(rArt);

    let buf = null;
    for (let k = 0; k < 10; k++) {
      const useRighting = k % 2 === 1;
      const art = useRighting ? rArt : uArt;
      const runner = useRighting ? rRunner : uRunner;
      buf = buildObservationVector(
        art.manifest.obs_spec,
        {
          state: { baseAngVel: [0, 0, 0], baseQuat: [1, 0, 0, 0], jointPos: new Float32Array(18), jointVel: new Float32Array(18) },
          command: { linVelX: 0.25, linVelY: 0, angVelYaw: 0 },
          defaultPose: new Float32Array(18),
          lastAction: new Float32Array(18),
          simTime: k * 0.02,
          numDof: 18,
          tofClearances: [0.14, 0.14, 0.112],
        },
        undefined,
        buf ?? undefined
      );
      assert.equal(buf.length, useRighting ? 132 : 253);
      const { action } = runner.act(buf);
      assert.equal(action.length, useRighting ? 18 : 19);
      assert.ok(Array.from(action).every((x) => Number.isFinite(x) && x >= -1.0 && x <= 1.0));
    }
  }
});
