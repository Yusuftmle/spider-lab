import * as THREE from 'three';

export function createVisorLedMaterial(): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: new THREE.Color(0x66fbff),
    metalness: 0.0,
    roughness: 0.1,
    emissive: new THREE.Color(0x28f4ff),
    emissiveIntensity: 1.6,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    toneMapped: false,
  });
}

export function configureDarkGlassMaterial(mat: THREE.MeshStandardMaterial): void {
  mat.color.setHex(0x06090f);
  mat.metalness = 0.25;
  mat.roughness = 0.05;
  mat.transparent = true;
  mat.opacity = 0.86;
  mat.depthWrite = false;
  mat.needsUpdate = true;
}

export function updateVisorLedMaterials(
  visorLedMats: Map<string, THREE.MeshStandardMaterial>,
  nowMs: number,
  startMs: number,
  speedNorm: number,
  mode: string,
): void {
  if (visorLedMats.size === 0) return;
  const elapsed = (nowMs - startMs) * 0.001;
  const t = nowMs * 0.001;

  // 1. Boot / Loading Sweep (ilk 3.2 sn)
  const isBoot = elapsed < 3.2;
  // 2. Blink (her 3.6 sn'de bir 0.22 sn yumusak goz kirpma)
  const blinkCycle = t % 3.6;
  const blinkClose = blinkCycle > 3.38 ? Math.sin(((blinkCycle - 3.38) / 0.22) * Math.PI) : 0.0;
  // 3. Idle look left/right (dururken saga-sola bakis kaymasi)
  let lookCol = 1.0; // 1.0 = merkez, 0.0 = sol, 2.0 = sag
  if (!isBoot && speedNorm < 0.08) {
    const lookPhase = t % 4.8;
    if (lookPhase > 0.8 && lookPhase < 2.0) lookCol = 0.2;
    else if (lookPhase >= 2.6 && lookPhase < 3.8) lookCol = 1.8;
  }

  const isThreat = mode === 'threat';
  const breath = 0.85 + 0.15 * Math.sin(t * 2.4);

  for (const side of ['l', 'r'] as const) {
    for (let idx = 0; idx < 9; idx++) {
      const mat = visorLedMats.get(`visor_led_${side}_${idx}`);
      if (!mat) continue;
      const row = Math.floor(idx / 3);
      const col = idx % 3;

      let level = 0.0;
      if (isBoot) {
        const sweepPos = (elapsed * 2.6) % 3.4;
        const dist = Math.abs(col - sweepPos);
        level = Math.max(0.05, 1.0 - dist * 0.75) * (row === 1 ? 1.0 : 0.55);
        mat.emissive.setHex(0x14ecff);
      } else {
        const rowOpen = row === 1 ? 1.0 : Math.max(0.0, 1.0 - blinkClose * 1.35);
        const colDist = Math.abs(col - lookCol);
        const colFocus = Math.max(0.18, 1.0 - colDist * 0.52);
        level = rowOpen * colFocus * breath;

        if (isThreat) {
          mat.emissive.setHex(0xff3b1f);
          level *= 1.15;
        } else if (speedNorm >= 0.08) {
          mat.emissive.setHex(0x22f0ff);
          level *= 1.1;
        } else {
          mat.emissive.setHex(0x12d8f0);
        }
      }

      mat.opacity = Math.min(1.0, 0.08 + level * 0.92);
      mat.emissiveIntensity = 0.4 + level * 2.2;
      if (isThreat) {
        mat.color.setRGB(level * 1.0, level * 0.24, level * 0.08);
      } else {
        mat.color.setRGB(level * 0.22, level * 0.96, level * 1.0);
      }
    }
  }
}

export function createDiagLedMaterial(isWarn: boolean): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: new THREE.Color(isWarn ? 0x261804 : 0x062618),
    metalness: 0.05,
    roughness: 0.12,
    emissive: new THREE.Color(isWarn ? 0xffaa14 : 0x16f588),
    emissiveIntensity: isWarn ? 0.15 : 1.8,
    toneMapped: false,
  });
}

export function updateDiagLedMaterials(
  diagLedMats: Map<string, THREE.MeshStandardMaterial>,
  nowMs: number,
  startMs: number,
  mode: string,
): void {
  if (diagLedMats.size === 0) return;
  const elapsed = (nowMs - startMs) * 0.001;
  const t = nowMs * 0.001;
  const isBoot = elapsed < 3.2;
  const isThreat = mode === 'threat';
  const breath = 0.65 + 0.35 * Math.abs(Math.sin(t * Math.PI));

  const sysMat = diagLedMats.get('diag_led_sys');
  if (sysMat) {
    if (isThreat) {
      const fastOn = (nowMs % 400) < 200;
      sysMat.emissive.setHex(0xff3020);
      sysMat.emissiveIntensity = fastOn ? 2.4 : 0.12;
    } else if (isBoot) {
      const slowOn = (nowMs % 1000) < 500;
      sysMat.emissive.setHex(0x14ecff);
      sysMat.emissiveIntensity = slowOn ? 2.2 : 0.5;
    } else {
      sysMat.emissive.setHex(0x16f588);
      sysMat.emissiveIntensity = 1.1 + breath * 1.25;
    }
  }

  const warnMat = diagLedMats.get('diag_led_warn');
  if (warnMat) {
    if (isThreat) {
      const fastOn = (nowMs % 400) < 200;
      warnMat.emissive.setHex(0xffaa14);
      warnMat.emissiveIntensity = fastOn ? 2.6 : 0.35;
    } else if (isBoot) {
      const slowOn = (nowMs % 1000) >= 500;
      warnMat.emissive.setHex(0xffaa14);
      warnMat.emissiveIntensity = slowOn ? 2.0 : 0.12;
    } else {
      warnMat.emissive.setHex(0xffaa14);
      warnMat.emissiveIntensity = 0.12;
    }
  }
}
