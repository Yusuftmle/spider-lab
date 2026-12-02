import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';

import { UsarEnvironmentLibrary } from '../src/environment_library.ts';
import { UsarTerrainCourse } from '../src/terrain.ts';

test('seesaw registers exact deck topZ in terrainCourse and adds deck mesh to sceneColliders', () => {
  const lib = new UsarEnvironmentLibrary();
  const terrain = new UsarTerrainCourse();
  const group = new THREE.Group();
  const colliders = [];

  lib.populateEnvironment('micro_rubble_climb', group, colliders, terrain);

  // climb_roll_bridge at x=4.26, y=0.0, size=[0.64, 0.56, 0.052] -> topZ = 0.052 + 0.009 = 0.061
  const hit = terrain.raycastTerrainHit(4.26, 0.0, 0.30, 0.0, 0.0, -1.0, 1.0);
  assert.ok(Math.abs(hit.z - 0.061) < 0.002, `expected seesaw topZ ~0.061, got ${hit.z}`);
  assert.ok(
    colliders.some((c) => c.parent?.name === 'dyn_climb_roll_bridge'),
    'expected seesaw deck mesh in sceneColliders'
  );
});

test('i_beam overhead beams emit MuJoCo stanchion & pad colliders and terrain/raycast entries', () => {
  const lib = new UsarEnvironmentLibrary();
  const xml = lib.generateMujocoGeomsXml('parkour_showcase');

  for (const suffix of ['col_l', 'col_r', 'pad_l', 'pad_r']) {
    assert.ok(xml.includes(`g_pk_low_beam_1_${suffix}`), `missing ${suffix} in MuJoCo XML`);
    assert.ok(xml.includes(`g_pk_low_beam_2_${suffix}`), `missing beam 2 ${suffix} in MuJoCo XML`);
  }

  const terrain = new UsarTerrainCourse();
  const group = new THREE.Group();
  const colliders = [];
  lib.populateEnvironment('parkour_showcase', group, colliders, terrain);

  // pk_low_beam_1: x=2.20, dy=0.80 -> column at y = 0.40 - 0.014 = 0.386, height = 0.14 + 0.055/2 = 0.1675
  const hitCol = terrain.raycastTerrainHit(2.20, 0.386, 0.35, 0.0, 0.0, -1.0, 1.0);
  assert.ok(hitCol.z > 0.15, `expected stanchion column hit > 0.15m, got ${hitCol.z}`);

  const beamGroup = group.getObjectByName('pk_low_beam_1');
  assert.ok(beamGroup, 'expected pk_low_beam_1 group');
  const beamMeshesInColliders = colliders.filter((c) => c.parent === beamGroup);
  // 1 main beam + 2 stanchions + 2 pads = 5 raycastable meshes
  assert.equal(beamMeshesInColliders.length, 5);
});

test('tunnel exterior arch columns emit MuJoCo rib colliders and are raycastable', () => {
  const lib = new UsarEnvironmentLibrary();
  const xml = lib.generateMujocoGeomsXml('mini_spider_gauntlet');

  for (let i = 0; i < 3; i++) {
    assert.ok(xml.includes(`g_mini_culvert_rib_l_${i}`), `missing left rib ${i}`);
    assert.ok(xml.includes(`g_mini_culvert_rib_r_${i}`), `missing right rib ${i}`);
  }

  const group = new THREE.Group();
  const colliders = [];
  lib.populateEnvironment('mini_spider_gauntlet', group, colliders);
  const tunnelGroup = group.getObjectByName('mini_culvert');
  assert.ok(tunnelGroup, 'expected mini_culvert group');
  const tunnelColliders = colliders.filter((c) => c.parent === tunnelGroup);
  // 2 walls + 1 roof + 4 wings + 6 arch columns + 3 crossbeams = 16
  assert.equal(tunnelColliders.length, 16, `expected 16 tunnel collider meshes, got ${tunnelColliders.length}`);
});

test('rubble_slope_descent blocks have no decorative child protruding above main physics block', () => {
  const lib = new UsarEnvironmentLibrary();
  const preset = lib.getPreset('rubble_slope_descent');
  assert.ok(preset, 'expected rubble_slope_descent preset');

  for (const spec of preset.assets) {
    if (spec.kind !== 'rubble_block') continue;
    const meshGroup = lib.createRubbleBlockMesh(spec);
    meshGroup.updateMatrixWorld(true);

    const baseBlockBox = new THREE.Box3().setFromObject(meshGroup.children[0]);
    const fullBox = new THREE.Box3().setFromObject(meshGroup);
    assert.ok(
      fullBox.max.y <= baseBlockBox.max.y + 1e-4,
      `${spec.name} decorative child protrudes above physics block: fullMaxY=${fullBox.max.y.toFixed(4)} > blockMaxY=${baseBlockBox.max.y.toFixed(4)}`
    );
  }
});
