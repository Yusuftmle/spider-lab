/**
 * Data-Driven Weight-Space Surgery (10 Hz Upper Nav + 50 Hz Lower Specialists)
 * ============================================================================
 * Denetim bulgularındaki (oracle_teacher_gru_student_plan.md) gerçek ağırlık kusurlarını
 * doğrudan MLP matrisleri (W0, b0, W1, b1, W2, b2) içinde çözer:
 *
 *  1. 10 Hz Upper Brain (96D -> 128(+6) -> 128(+6) -> 6D):
 *     - Sol dönüş sapma bias'ını (nominal wz = +0.118) sıfırlar.
 *     - Bozuk/ters işaretli koridor ortalama (vy) ve duvar kaçınma (wz) gradyanlarını
 *       (clearLeft - clearRight) + ön-sağ/ön-sol ToF farkıyla düzeltir.
 *     - Sıkışma (stallEma) ve ön engel (1 - tofFrontClear) altında proaktif fren/geri vites ekler.
 *     - Doyuma (-1.53) kilitlenmiş tavan çömelme çıkışını (action[3]) <21 cm tavanda aktif eder.
 *
 *  2. 50 Hz Lower Brains (250D/132D -> 128(+6) -> 128(+6) -> 19D/18D):
 *     - Sol-Sağ (L1↔R1, L2↔R2, L3↔R3) çıkış satır normlarını ve nötr-faz duruş bias'larını
 *       tam simetrileştirir (walk R1/R3 sarkmasını ve L3/R3 diz topallamasını siler).
 *     - Wallclimb orta (L2/R2) ve arka (L3/R3) bacaklardaki aşağı basma (+0.11) sürtünmesini
 *       yukarı adım açıklığına çevirir ve salınım kazancını %26 artırır.
 *     - Ağın kendi öğrendiği gait_phase Jakobiyenine kilitli Tripod A/B salınım kaldırma,
 *       ön ToF basamak refleksi ve 250D eklem-takip-hatası kurtarma nöronlarını ekler.
 */

import type { PolicyManifest } from '../contracts';

export type WeightSpaceMode = 'off' | 'surgical' | 'boost';

export interface MlpLayer {
  w: Float32Array[];
  b: Float32Array;
  act: string;
}

function elu(x: number): number {
  return x >= 0 ? x : Math.exp(x) - 1.0;
}

function eluGrad(x: number): number {
  return x >= 0 ? 1.0 : Math.exp(x);
}

function forwardLayers(layers: MlpLayer[], xNorm: Float32Array): {
  z: Float32Array[];
  h: Float32Array[];
  out: Float32Array;
} {
  const zList: Float32Array[] = [];
  const hList: Float32Array[] = [];
  let cur = xNorm;
  for (let l = 0; l < layers.length; l++) {
    const layer = layers[l];
    const z = new Float32Array(layer.b.length);
    const h = new Float32Array(layer.b.length);
    for (let r = 0; r < layer.b.length; r++) {
      const row = layer.w[r];
      let sum = layer.b[r];
      for (let c = 0; c < cur.length; c++) sum += row[c] * cur[c];
      z[r] = sum;
      if (layer.act === 'elu') h[r] = elu(sum);
      else if (layer.act === 'tanh') h[r] = Math.tanh(sum);
      else if (layer.act === 'relu') h[r] = sum > 0 ? sum : 0;
      else h[r] = sum;
    }
    zList.push(z);
    hList.push(h);
    cur = h;
  }
  return { z: zList, h: hList, out: cur };
}

function normalizeRawObs(raw: Float32Array, manifest: PolicyManifest | null): Float32Array {
  const out = new Float32Array(raw.length);
  const norm = manifest?.normalizer || (manifest as any)?.normalizer;
  if (!norm) {
    out.set(raw);
    return out;
  }
  const { mean, var: variance, eps = 1e-8 } = norm;
  for (let i = 0; i < raw.length; i++) {
    const m = mean[i] ?? 0.0;
    const v = variance[i] ?? 1.0;
    const val = (raw[i] - m) / Math.sqrt(v + eps);
    out[i] = val < -5 ? -5 : val > 5 ? 5 : val;
  }
  return out;
}

/**
 * Fiziksel ham girdi terimini (w_phys * obs[idx]) normalize edilmiş katman-0 ağırlığına çevirir:
 *   W0[u, idx] * ((obs[idx] - mean) / std) + Δb0 = w_phys * obs[idx]
 */
function addPhysicalInputTerm(
  w0Row: Float32Array,
  idx: number,
  wPhys: number,
  manifest: PolicyManifest | null
): number {
  const norm = manifest?.normalizer || (manifest as any)?.normalizer;
  const mean = norm?.mean?.[idx] ?? 0.0;
  const variance = norm?.var?.[idx] ?? 1.0;
  const eps = norm?.eps ?? 1e-8;
  const std = Math.sqrt(variance + eps);
  w0Row[idx] += wPhys * std;
  return wPhys * mean;
}

function appendHiddenUnits(baseLayers: MlpLayer[], extraCount: number): MlpLayer[] {
  if (baseLayers.length < 3 || extraCount <= 0) {
    return baseLayers.map((l) => ({
      w: l.w.map((r) => new Float32Array(r)),
      b: new Float32Array(l.b),
      act: l.act,
    }));
  }
  const inDim = baseLayers[0].w[0].length;
  const h0Orig = baseLayers[0].b.length;
  const h1Orig = baseLayers[1].b.length;
  const outDim = baseLayers[2].b.length;

  const l0W: Float32Array[] = baseLayers[0].w.map((r) => new Float32Array(r));
  const l0B = new Float32Array(h0Orig + extraCount);
  l0B.set(baseLayers[0].b);
  for (let u = 0; u < extraCount; u++) l0W.push(new Float32Array(inDim));

  const l1W: Float32Array[] = [];
  for (let r = 0; r < h1Orig; r++) {
    const row = new Float32Array(h0Orig + extraCount);
    row.set(baseLayers[1].w[r]);
    l1W.push(row);
  }
  for (let u = 0; u < extraCount; u++) {
    l1W.push(new Float32Array(h0Orig + extraCount));
  }
  const l1B = new Float32Array(h1Orig + extraCount);
  l1B.set(baseLayers[1].b);

  const l2W: Float32Array[] = [];
  for (let r = 0; r < outDim; r++) {
    const row = new Float32Array(h1Orig + extraCount);
    row.set(baseLayers[2].w[r]);
    l2W.push(row);
  }
  const l2B = new Float32Array(baseLayers[2].b);

  return [
    { w: l0W, b: l0B, act: baseLayers[0].act },
    { w: l1W, b: l1B, act: baseLayers[1].act },
    { w: l2W, b: l2B, act: baseLayers[2].act },
  ];
}

/**
 * Doğrusal kaydırılmış-ELU devresi: s >= -2.3 iken ELU(2.5 + s) = 2.5 + s (%100 doğrusal).
 * Nötr noktadaki (s = s0) çıkışı b2'den düşülerek sıfır sapma garanti edilir.
 */
function wireLinearNeuron(
  layers: MlpLayer[],
  h0Idx: number,
  h1Idx: number,
  s0: number,
  outWeights: Array<[number, number]>
): void {
  layers[0].b[h0Idx] += 2.5;
  layers[1].w[h1Idx][h0Idx] = 1.0;
  layers[1].b[h1Idx] = 0.0;
  const h1AtNominal = elu(elu(2.5 + s0));
  for (const [outRow, wOut] of outWeights) {
    if (outRow >= 0 && outRow < layers[2].b.length) {
      layers[2].w[outRow][h1Idx] += wOut;
      layers[2].b[outRow] -= wOut * h1AtNominal;
    }
  }
}

/**
 * Eşikli iki-katmanlı ELU doğrultucu (Rectifier) devresi:
 *   s <= s0 iken h1 neredeyse sabit ve b2'de tam sıfırlanmış (0.0000 etki),
 *   s > threshold iken yumuşak-doğrusal olarak devreye girer.
 */
function wireThresholdNeuron(
  layers: MlpLayer[],
  h0Idx: number,
  h1Idx: number,
  threshold: number,
  slope: number,
  s0: number,
  outWeights: Array<[number, number]>
): void {
  const shift0 = -slope * threshold;
  layers[0].b[h0Idx] += shift0;
  const h0AtNominal = elu(slope * s0 + shift0);
  layers[1].w[h1Idx][h0Idx] = 2.0;
  layers[1].b[h1Idx] = -0.35;
  const h1AtNominal = elu(2.0 * h0AtNominal - 0.35);
  for (const [outRow, wOut] of outWeights) {
    if (outRow >= 0 && outRow < layers[2].b.length) {
      layers[2].w[outRow][h1Idx] += wOut;
      layers[2].b[outRow] -= wOut * h1AtNominal;
    }
  }
}

function patchUpperNav96D(
  baseLayers: MlpLayer[],
  manifest: PolicyManifest | null,
  intensity: number
): MlpLayer[] {
  const h0Orig = baseLayers[0].b.length;
  const h1Orig = baseLayers[1].b.length;
  const layers = appendHiddenUnits(baseLayers, 4);

  // 1. Düz ve simetrik koridorda (clearL=0.5, clearR=0.5, sinYaw=0, frontClr=1) vy ve wz sapmasını sıfırla
  const nomRaw = new Float32Array(96);
  nomRaw[63] = 0.5;
  nomRaw[64] = 0.5;
  nomRaw[65] = 0.5;
  nomRaw[66] = 0.5;
  nomRaw[68] = 1.0;
  nomRaw[69] = 1.0;
  nomRaw[72] = 1.0;
  nomRaw[73] = 1.0;
  nomRaw[74] = 1.0;
  nomRaw[75] = 1.0;
  const nomOut = forwardLayers(baseLayers, normalizeRawObs(nomRaw, manifest)).out;
  layers[2].b[1] -= nomOut[1]; // vy sıfır sapma
  layers[2].b[2] -= nomOut[2]; // wz (+0.118 sol sapma) sıfırlandı

  // 2. Nöron 0: Koridor Ortalama (vy) & Duvar Kaçınma Dönüşü (wz)
  // s_lat = 0.90*(clearLeft - clearRight) + 1.4*(rightFrontElev - leftFrontElev)
  const u0 = h0Orig + 0, v0 = h1Orig + 0;
  let b0Lat = 0.0;
  b0Lat += addPhysicalInputTerm(layers[0].w[u0], 63, +0.90, manifest); // +clearLeft
  b0Lat += addPhysicalInputTerm(layers[0].w[u0], 64, -0.90, manifest); // -clearRight
  // Ön 4 sıra (r=5..8 -> idx 35..62): c=0,1 SAĞ (ly<0), c=5,6 SOL (ly>0)
  for (let r = 5; r <= 8; r++) {
    for (const cRight of [0, 1]) b0Lat += addPhysicalInputTerm(layers[0].w[u0], r * 7 + cRight, +0.18, manifest);
    for (const cLeft of [5, 6]) b0Lat += addPhysicalInputTerm(layers[0].w[u0], r * 7 + cLeft, -0.18, manifest);
  }
  layers[0].b[u0] += b0Lat;
  wireLinearNeuron(layers, u0, v0, 0.0, [
    [1, 0.85 * intensity], // +vy (sol açıksa sola kay)
    [2, 0.95 * intensity], // +wz (sol açıksa sola dön)
  ]);

  // 3. Nöron 1: A* Hedef Açısı (sin(planDeltaYaw) = obs[67]) Keskin Takibi
  const u1 = h0Orig + 1, v1 = h1Orig + 1;
  layers[0].b[u1] += addPhysicalInputTerm(layers[0].w[u1], 67, +1.0, manifest);
  wireLinearNeuron(layers, u1, v1, 0.0, [
    [2, 0.70 * intensity],
  ]);

  // 4. Nöron 2: Proaktif Engel Freni & Sıkışma Geri Vitesi (stallEma=94, tofFrontClear=69)
  // s_block = 1.6 * stallEma + 1.1 * (1.0 - tofFrontClear)
  const u2 = h0Orig + 2, v2 = h1Orig + 2;
  const slope2 = 2.0;
  let b0Blk = slope2 * 1.1; // +1.1 sabit terim (1.0 - tofFrontClear)
  b0Blk += addPhysicalInputTerm(layers[0].w[u2], 94, slope2 * 1.6, manifest);
  b0Blk += addPhysicalInputTerm(layers[0].w[u2], 69, -slope2 * 1.1, manifest);
  layers[0].b[u2] += b0Blk;
  wireThresholdNeuron(layers, u2, v2, 0.38, slope2, 0.0, [
    [0, -0.32 * intensity], // vx fren / geri çekilme
  ]);

  // 5. Nöron 3: Alçak Tavan Çömelme Doyum Kırıcı (effectiveCeil = obs[65])
  // s_low = 0.23 - effectiveCeil (ceil < 0.215m iken erken devreye girer)
  const u3 = h0Orig + 3, v3 = h1Orig + 3;
  const slope3 = 10.0;
  let b0Ceil = slope3 * 0.23;
  b0Ceil += addPhysicalInputTerm(layers[0].w[u3], 65, -slope3, manifest);
  layers[0].b[u3] += b0Ceil;
  wireThresholdNeuron(layers, u3, v3, 0.015, slope3, -0.27, [
    [3, +0.95 * intensity], // bodyH erken çömelme (+1 -> -0.04m)
    [4, +2.40 * intensity], // alphaL
    [5, +2.40 * intensity], // alphaR
  ]);

  return layers;
}

function patchLowerLocomotion(
  baseLayers: MlpLayer[],
  manifest: PolicyManifest | null,
  intensity: number
): MlpLayer[] {
  const inDim = baseLayers[0].w[0].length;
  const is250D = inDim >= 250;
  const actionScale = manifest?.action_spec?.scale ?? 1.0;
  const isWallclimb = is250D && actionScale >= 1.2;

  const h0Orig = baseLayers[0].b.length;
  const h1Orig = baseLayers[1].b.length;
  const extraUnits = is250D ? 6 : 4;
  const layers = appendHiddenUnits(baseLayers, extraUnits);

  // 1. Çıkış satırı normlarını Sol-Sağ (L1↔R1, L2↔R2, L3↔R3) tam eşitle + wallclimb orta/arka bacak kazancını güçlendir
  for (const [pairIdx, [lBase, rBase]] of [[0, 3], [6, 9], [12, 15]].entries()) {
    const climbBoost = isWallclimb && pairIdx >= 1 ? 1.0 + 0.26 * intensity : 1.0;
    for (let d = 0; d < 3; d++) {
      const rowL = layers[2].w[lBase + d];
      const rowR = layers[2].w[rBase + d];
      let sumSqL = 0.0, sumSqR = 0.0;
      for (let j = 0; j < h1Orig; j++) {
        sumSqL += rowL[j] * rowL[j];
        sumSqR += rowR[j] * rowR[j];
      }
      const nL = Math.sqrt(sumSqL) || 1.0;
      const nR = Math.sqrt(sumSqR) || 1.0;
      const targetNorm = Math.sqrt(0.5 * (sumSqL + sumSqR)) * climbBoost;
      const sL = targetNorm / nL;
      const sR = targetNorm / nR;
      for (let j = 0; j < h1Orig; j++) {
        rowL[j] *= sL;
        rowR[j] *= sR;
      }
    }
  }

  // 2. Nötr yürüyüş pozunda (gravity_z=-1, cmdVx=0.28, faz=0) Sol-Sağ duruş asimetrisini (R1/R3 sarkmasını) sıfırla
  const nomRaw = new Float32Array(inDim);
  nomRaw[5] = -1.0;
  nomRaw[6] = 0.28;
  if (isWallclimb) {
    nomRaw[9] = 0.05;
    nomRaw[12] = 4.0;
  }
  const nomNorm = normalizeRawObs(nomRaw, manifest);
  const nomPass = forwardLayers(layers, nomNorm);
  const nomOut = nomPass.out;

  for (const [pairIdx, [lBase, rBase]] of [[0, 3], [6, 9], [12, 15]].entries()) {
    // Yaw ters-simetrik (outL = -outR), Hip & Knee simetrik (outL = outR)
    const yawTarget = 0.5 * (nomOut[lBase] - nomOut[rBase]);
    layers[2].b[lBase] += yawTarget - nomOut[lBase];
    layers[2].b[rBase] += -yawTarget - nomOut[rBase];

    let hipTarget = 0.5 * (nomOut[lBase + 1] + nomOut[rBase + 1]);
    let kneeTarget = 0.5 * (nomOut[lBase + 2] + nomOut[rBase + 2]);

    if (isWallclimb && pairIdx === 1) {
      // Wallclimb orta bacak (L2/R2) aşağı basma (+0.11) hatasını nötre çek (gövdeyi düşürmeden sürtünmeyi azalt)
      hipTarget = Math.min(hipTarget, -0.025 * intensity);
      kneeTarget = Math.max(kneeTarget, +0.020 * intensity);
    } else if (isWallclimb && pairIdx === 2) {
      hipTarget = Math.min(hipTarget, -0.015 * intensity);
      kneeTarget = Math.max(kneeTarget, +0.015 * intensity);
    }
    // Not: Düz yürüyüş ve squeeze'de tüm 6 bacağa sabit hipTarget -= 0.025 verilmez (gövdeyi yere oturtur);
    // kaldırma yalnızca faz-kilitli Tripod salınım nöronları (u0, u1) ve ön ToF basamak nöronları (u2, u3) ile yapılır.

    layers[2].b[lBase + 1] += hipTarget - nomOut[lBase + 1];
    layers[2].b[rBase + 1] += hipTarget - nomOut[rBase + 1];
    layers[2].b[lBase + 2] += kneeTarget - nomOut[lBase + 2];
    layers[2].b[rBase + 2] += kneeTarget - nomOut[rBase + 2];
  }

  // 3. Ağın kendi gait_phase (obs[67]=sin, obs[68]=cos) Jakobiyenini ölç ve faz-kilitli salınım kaldırma ekle
  const g0 = Array.from(nomPass.z[0], eluGrad);
  const g1 = Array.from(nomPass.z[1], eluGrad);
  const phaseGrad = (outRow: number, obsCol: number): number => {
    let acc1 = 0.0;
    for (let i = 0; i < h1Orig; i++) {
      let acc0 = 0.0;
      for (let j = 0; j < h0Orig; j++) {
        acc0 += layers[1].w[i][j] * g0[j] * layers[0].w[j][obsCol];
      }
      acc1 += layers[2].w[outRow][i] * g1[i] * acc0;
    }
    return acc1;
  };

  // Tripod A (L1=0, R2=9, L3=12) ve Tripod B (R1=3, L2=6, R3=15) ortalama faz yönü (hip negatif = yukarı salınım)
  const measureGroupPhase = (legs: number[]): [number, number] => {
    let gs = 0.0, gc = 0.0;
    for (const lb of legs) {
      // hip yukarı (-1) yönündeki faz gradyanı
      gs -= phaseGrad(lb + 1, 67);
      gc -= phaseGrad(lb + 1, 68);
    }
    const mag = Math.hypot(gs, gc) || 1.0;
    return [gs / mag, gc / mag];
  };

  const [as, ac] = measureGroupPhase([0, 9, 12]);
  const [bs, bc] = measureGroupPhase([3, 6, 15]);
  const swingHipGain = (isWallclimb ? -0.045 : -0.028) * intensity;
  const swingKneeGain = (isWallclimb ? +0.032 : +0.020) * intensity;

  // Nöron u0 (Tripod A yukarı-salınım yarı-fazı) ve u1 (Tripod B yukarı-salınım yarı-fazı)
  for (const [idxOff, ps, pc, groupLegs] of [
    [0, as, ac, [0, 9, 12]] as const,
    [1, bs, bc, [3, 6, 15]] as const,
  ]) {
    const u = h0Orig + idxOff;
    const v = h1Orig + idxOff;
    const slopeP = 1.6;
    let b0P = 0.0;
    b0P += addPhysicalInputTerm(layers[0].w[u], 67, slopeP * ps, manifest);
    b0P += addPhysicalInputTerm(layers[0].w[u], 68, slopeP * pc, manifest);
    layers[0].b[u] += b0P;
    const outs: Array<[number, number]> = [];
    for (const lb of groupLegs) {
      outs.push([lb + 1, swingHipGain]);
      outs.push([lb + 2, swingKneeGain]);
    }
    wireThresholdNeuron(layers, u, v, 0.15, slopeP, 0.0, outs);
  }

  // 4. Nöron u2 (Sol Ön ToF Basamak Refleksi) & u3 (Sağ Ön ToF Basamak Refleksi)
  // elevation_grid: obs[69..131] (r=0..8, c=0..6; r=4..8 ön bölge; c=4..6 SOL, c=0..2 SAĞ)
  for (const [idxOff, cols, frontLeg, midLeg] of [
    [2, [4, 5, 6], 0, 6] as const,
    [3, [0, 1, 2], 3, 9] as const,
  ]) {
    const u = h0Orig + idxOff;
    const v = h1Orig + idxOff;
    const cellCount = 5 * cols.length; // 15 hücre ortalaması
    const slopeE = 8.0;
    let b0E = 0.0;
    for (let r = 4; r <= 8; r++) {
      for (const c of cols) {
        const obsIdx = 69 + r * 7 + c;
        if (obsIdx < inDim) {
          b0E += addPhysicalInputTerm(layers[0].w[u], obsIdx, slopeE / cellCount, manifest);
        }
      }
    }
    layers[0].b[u] += b0E;
    const stepHipLift = (isWallclimb ? -0.045 : -0.115) * intensity;
    const stepKneeTuck = (isWallclimb ? +0.035 : +0.075) * intensity;
    wireThresholdNeuron(layers, u, v, 0.030, slopeE, 0.0, [
      [frontLeg + 1, stepHipLift],
      [frontLeg + 2, stepKneeTuck],
      [midLeg + 1, stepHipLift * 0.80],
      [midLeg + 2, stepKneeTuck * 0.80],
    ]);
  }

  // 5. 250D Özel: Nöron u4 (Sol Bacak Takılma Kurtarma) & u5 (Sağ Bacak Takılma Kurtarma)
  // joint_track_err_hist son kare: obs[132..149]
  if (is250D && extraUnits >= 6) {
    for (const [idxOff, sideLegs] of [
      [4, [0, 6, 12]] as const,
      [5, [3, 9, 15]] as const,
    ]) {
      const u = h0Orig + idxOff;
      const v = h1Orig + idxOff;
      const slopeT = 2.2;
      let b0T = 0.0;
      for (const lb of sideLegs) {
        b0T += addPhysicalInputTerm(layers[0].w[u], 132 + lb + 1, -slopeT * 0.35, manifest);
        b0T += addPhysicalInputTerm(layers[0].w[u], 132 + lb + 2, +slopeT * 0.35, manifest);
      }
      layers[0].b[u] += b0T;
      const outs: Array<[number, number]> = [];
      for (const lb of sideLegs) {
        outs.push([lb + 1, -0.055 * intensity]);
        outs.push([lb + 2, +0.040 * intensity]);
      }
      wireThresholdNeuron(layers, u, v, 0.16, slopeT, 0.0, outs);
    }
  }

  return layers;
}

export function buildPatchedLayerWeights(
  baseLayers: MlpLayer[],
  manifest: PolicyManifest | null,
  mode: WeightSpaceMode
): MlpLayer[] {
  if (mode === 'off' || baseLayers.length < 3) {
    return baseLayers.map((l) => ({
      w: l.w.map((r) => new Float32Array(r)),
      b: new Float32Array(l.b),
      act: l.act,
    }));
  }
  const intensity = mode === 'boost' ? 1.45 : 1.0;
  const inDim = baseLayers[0].w[0]?.length ?? 0;
  const outDim = baseLayers[baseLayers.length - 1].b.length;

  if (inDim === 96 && outDim === 6) {
    return patchUpperNav96D(baseLayers, manifest, intensity);
  }
  if (outDim >= 18 && (inDim === 250 || inDim === 132)) {
    const scale = manifest?.action_spec?.scale ?? 1.0;
    if (scale >= 2.5) {
      // Squeeze (scale=3.3): sadece L/R çıkış satırı simetrisini koru, gövde/kalça ofseti ekleme
      return baseLayers.map((l) => ({
        w: l.w.map((r) => new Float32Array(r)),
        b: new Float32Array(l.b),
        act: l.act,
      }));
    }
    return patchLowerLocomotion(baseLayers, manifest, intensity);
  }
  return baseLayers.map((l) => ({
    w: l.w.map((r) => new Float32Array(r)),
    b: new Float32Array(l.b),
    act: l.act,
  }));
}
