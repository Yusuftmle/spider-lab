import test from 'node:test';
import assert from 'node:assert/strict';
import { SmartSnagReflex } from '../src/snag_reflex.ts';

test('1. 5 legs on ground + 1 leg dangling in gap triggers local LEG_UNHOOK without reversing body', () => {
  const reflex = new SmartSnagReflex();
  const contacts = [true, true, true, true, false, true]; // L3 boşlukta
  const err = new Float32Array(18);

  let out;
  for (let i = 0; i < 18; i++) {
    out = reflex.step({
      dt: 0.02,
      cmdVelX: 0.28,
      vxBody: 0.01,
      feetContact: contacts,
      jointTrackErr: err,
      disabled: false,
    });
  }
  assert.equal(out.mode, 'LEG_UNHOOK');
  assert.equal(out.overrideVx, null, 'Body must NOT reverse when only 1 leg is dangling');
  assert.equal(out.activeLegMask, 1 << 4, 'Only L3 (bit 4) should be active');
  assert.ok(out.pdOffset[4 * 3 + 1] < -0.3, 'L3 hip must lift UP (< -0.3 rad)');
  assert.ok(out.pdOffset[4 * 3 + 2] > 0.3, 'L3 knee must tuck IN (> +0.3 rad)');
  assert.equal(out.pdOffset[0], 0.0, 'Other planted legs must remain untouched');
});

test('2. Front obstacle stall with high joint tracking error triggers MICRO_STEP_BACK away from snagged side', () => {
  const reflex = new SmartSnagReflex();
  const contacts = [true, true, true, true, true, true];
  const err = new Float32Array(18);
  err[1] = 0.52; // L1 hip takılı (sol taraf)

  let out;
  for (let i = 0; i < 23; i++) {
    out = reflex.step({
      dt: 0.02,
      cmdVelX: 0.30,
      vxBody: 0.01,
      feetContact: contacts,
      jointTrackErr: err,
      disabled: false,
    });
  }
  assert.equal(out.mode, 'MICRO_STEP_BACK');
  assert.equal(out.overrideVx, -0.22);
  assert.equal(out.overrideWz, -0.55, 'Left snag must steer right (-Wz)');
  assert.equal(out.activeLegMask, 1 << 0, 'Snagged L1 leg should be lifted');
  assert.ok(out.pdOffset[1] < -0.1, 'L1 hip should lift upward');
  assert.ok(out.pdOffset[2] > 0.1, 'L1 knee should bend slightly');
});

test('3. Normal walking (vx >= 0.06 m/s) or standing still never triggers false reflex', () => {
  const reflex = new SmartSnagReflex();
  const contacts = [true, false, true, true, true, true];
  const err = new Float32Array(18);
  err[4] = 0.6;

  for (let i = 0; i < 40; i++) {
    const out = reflex.step({
      dt: 0.02,
      cmdVelX: 0.28,
      vxBody: 0.16,
      feetContact: contacts,
      jointTrackErr: err,
      disabled: false,
    });
    assert.equal(out.mode, 'NONE');
  }
});
