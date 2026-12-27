/**
 * 2.5D Prosedürel Zemin ve Yükseklik Sorgulama Motoru (Web Demo)
 * Python 'packages/algos/motion_engine/terrain_generator.py' ile 1-e-1 matematiksel eşdeğerdir.
 * Çift Ön ST VL53L8CX (45°x45° konik FoV, -15° pitch, ±20° yaw) 8x8 ray-grid eşdeğeri
 * 63 noktalı konik izdüşüm ve gerçekçi Gauss ToF sensör gürültüsü (sigma = 8mm, 1mm kuantizasyon) üretir.
 */

import { maskFrontLegSelfHits3D } from './sensor_filter.ts';

export interface TerrainAABB {
  cx: number;
  cy: number;
  topZ: number;
  hx: number;
  hy: number;
}

export interface TerrainOBB {
  cx: number;
  cy: number;
  topZ: number;
  hx: number;
  hy: number;
  cosYaw: number;
  sinYaw: number;
}

export interface TerrainPit {
  cx: number;
  cy: number;
  hx: number;
  hy: number;
  bottomZ: number;
}

export class UsarTerrainCourse {
  private aabbs: TerrainAABB[] = [];
  private obbs: TerrainOBB[] = [];
  private dynamicObbs: TerrainOBB[] = [];
  private pits: TerrainPit[] = [];

  // Çift VL53L8CX Konik 8x8 Ray-Grid izdüşümü -> 63 noktalı perspektif zemin yerel koordinatları
  public readonly gridLocalX: Float32Array = new Float32Array(63);
  public readonly gridLocalY: Float32Array = new Float32Array(63);
  public readonly gridCellSource: Uint8Array = new Uint8Array(63); // 0=görülmemiş, 1=odometri hafıza, 2=canlı ön ToF
  public readonly gridConfidence: Float32Array = new Float32Array(63); // [0.0..1.0] hücre güven skoru (0=görülmemiş, 1=canlı ToF)
  public readonly frontTofRays: Float32Array = new Float32Array(64 * 7); // [ox,oy,oz, hx,hy,hz, kind]
  public readonly frontTofRanges: Float32Array = new Float32Array(64);
  public readonly frontTofValidMask: Float32Array = new Float32Array(64);
  public frontTofRayCount: number = 0;
  public readonly tofNoiseSigmaM: number = 0.008; // Gerçek ST VL53L8CX gürültüsü: 8 mm
  private readonly rawRangeMaskBuf: Float32Array = new Float32Array(64);
  private readonly rayHitXBuf: Float32Array = new Float32Array(64);
  private readonly rayHitYBuf: Float32Array = new Float32Array(64);
  private readonly rayHitZBuf: Float32Array = new Float32Array(64);
  private readonly rayHitTBuf: Float32Array = new Float32Array(64);
  private readonly rayMaskIdxBuf: Uint8Array = new Uint8Array(64);

  // Toroidal Kayan Odometri Yükseklik Hafızası (160x160 x 2.5 cm = 4m x 4m gövde çevresi)
  private readonly memN = 160;
  private readonly memRes = 0.025;
  private readonly memIx = new Int32Array(160 * 160);
  private readonly memIy = new Int32Array(160 * 160);
  private readonly memZ = new Float32Array(160 * 160);
  private readonly memStamp = new Float32Array(160 * 160).fill(-999.0);
  private readonly memQuality = new Uint8Array(160 * 160); // 0=boş, 1=komşu yumuşak dolgu, 2=doğrudan ToF, 3=başlangıç tohumu
  private memLastSimTime: number = 0.0;
  private memSeeded: boolean = false;

  constructor() {
    this.buildCourse();
    this.initGridPoints();
  }

  public resetToFMemory(): void {
    this.memStamp.fill(-999.0);
    this.memQuality.fill(0);
    this.gridCellSource.fill(0);
    this.gridConfidence.fill(0);
    this.frontTofRanges.fill(-1.0);
    this.frontTofValidMask.fill(0.0);
    this.frontTofRayCount = 0;
    this.memLastSimTime = 0.0;
    this.memSeeded = false;
  }

  /**
   * Mini-Spider gövde merkezli 9x7 = 63 noktalı 2.5D yükseklik tarama konisini kurar.
   * x_local in [-0.10, +0.30] m (arka ayaklardan ön pençe ve ön basamağa kadar kör noktasız tarama)
   * y_local in [-0.15, +0.15] m (robot genişliği boyunca yan ayak ve duvar kenarları)
   */
  private initGridPoints(): void {
    let idx = 0;
    for (let r = 0; r < 9; r++) {
      const lx = -0.10 + (r / 8) * 0.40;
      for (let c = 0; c < 7; c++) {
        const ly = -0.15 + (c / 6) * 0.30;
        this.gridLocalX[idx] = lx;
        this.gridLocalY[idx] = ly;
        idx++;
      }
    }
  }

  /** Box-Muller dönüşümü ile sıfır ortalamalı Gauss ToF mesafe gürültüsü (sigma = 8 mm). */
  private sampleGaussianNoise(sigma: number = this.tofNoiseSigmaM): number {
    const u1 = Math.max(1e-7, Math.random());
    const u2 = Math.random();
    const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    return z0 * sigma;
  }

  public addAABBManual(cx: number, cy: number, topZ: number, hx: number, hy: number): void {
    this.addAABB(cx, cy, topZ, hx, hy);
  }

  public addOBBManual(cx: number, cy: number, topZ: number, hx: number, hy: number, yawRad: number): void {
    this.addOBB(cx, cy, topZ, hx, hy, yawRad);
  }

  private addAABB(cx: number, cy: number, topZ: number, hx: number, hy: number): void {
    // Fiziksel boyutları +20mm şişirmemek yarıkların (örn. 10cm köprü boşluğu) gridde kaybolmasını önler
    this.aabbs.push({ cx, cy, topZ, hx, hy });
  }

  private addOBB(cx: number, cy: number, topZ: number, hx: number, hy: number, yawRad: number): void {
    this.obbs.push({
      cx,
      cy,
      topZ,
      hx,
      hy,
      cosYaw: Math.cos(yawRad),
      sinYaw: Math.sin(yawRad),
    });
  }

  public setDynamicOBBs(obbs: TerrainOBB[]): void {
    this.dynamicObbs = obbs;
  }

  public addPit(cx: number, cy: number, hx: number, hy: number, bottomZ: number): void {
    this.pits.push({ cx, cy, hx, hy, bottomZ });
  }

  public clear(): void {
    this.aabbs = [];
    this.obbs = [];
    this.dynamicObbs = [];
    this.pits = [];
  }

  private buildCourse(): void {
    this.clear();
  }

  /**
   * MuJoCo fizik modeli yüklendiğinde; tüm engeller UsarEnvironmentLibrary kütüphanesi tarafından yönetilir.
   */
  public syncFromMujoco(_model: any, _data: any, _mujoco: any): void {
    // Statik zemin haritası UsarEnvironmentLibrary tarafından güncellenir.
  }

  public getTerrainHeight(x: number, y: number): number {
    let z = 0.0;

    // 1. AABB Basamaklar ve Platformlar
    for (let i = 0; i < this.aabbs.length; i++) {
      const b = this.aabbs[i];
      if (Math.abs(x - b.cx) <= b.hx && Math.abs(y - b.cy) <= b.hy) {
        if (b.topZ > z) z = b.topZ;
      }
    }

    // 2. OBB Moloz Taşları
    for (let i = 0; i < this.obbs.length; i++) {
      const b = this.obbs[i];
      const dx = x - b.cx;
      const dy = y - b.cy;
      const lx = b.cosYaw * dx + b.sinYaw * dy;
      const ly = -b.sinYaw * dx + b.cosYaw * dy;
      if (Math.abs(lx) <= b.hx && Math.abs(ly) <= b.hy) {
        if (b.topZ > z) z = b.topZ;
      }
    }

    // 2b. Dinamik Fiziksel Tuğlalar (Canlı MuJoCo Pozisyonundan Güncellenir)
    for (let i = 0; i < this.dynamicObbs.length; i++) {
      const b = this.dynamicObbs[i];
      const dx = x - b.cx;
      const dy = y - b.cy;
      const lx = b.cosYaw * dx + b.sinYaw * dy;
      const ly = -b.sinYaw * dx + b.cosYaw * dy;
      if (Math.abs(lx) <= b.hx && Math.abs(ly) <= b.hy) {
        if (b.topZ > z) z = b.topZ;
      }
    }

    // 3. Çukurlar
    for (let i = 0; i < this.pits.length; i++) {
      const p = this.pits[i];
      if (Math.abs(x - p.cx) <= p.hx && Math.abs(y - p.cy) <= p.hy) {
        z = p.bottomZ;
      }
    }

    return z;
  }

  /** Tek ışının AABB, OBB, dinamik tuğlalar ve çukurlarla analitik kesişimini hesaplar (sıfır çöp tahsisi). */
  private raycastTerrainHit(
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    maxRange: number
  ): { t: number; z: number; kind: number } {
    let bestT = maxRange;
    let bestZ = oz + dz * maxRange;
    let bestKind = 0; // 0=zemin, 1=basamak/taş, 2=dik duvar (>14cm), 3=çukur/yarık

    // 1. Zemin (z = 0)
    if (dz < -1e-4) {
      const tFloor = (0.0 - oz) / dz;
      if (tFloor > 0.02 && tFloor < bestT) {
        const hx = ox + dx * tFloor;
        const hy = oy + dy * tFloor;
        let inPit = false;
        for (let i = 0; i < this.pits.length; i++) {
          const p = this.pits[i];
          if (Math.abs(hx - p.cx) <= p.hx && Math.abs(hy - p.cy) <= p.hy) {
            // Işının yarık [cx±hx, cy±hy] hacminden çıkış mesafesini aşmasını engelle (yarık ötesine hayalet uçurum yazmaz)
            let tExit = maxRange;
            if (Math.abs(dx) > 1e-6) {
              const tx = ((dx > 0 ? p.cx + p.hx : p.cx - p.hx) - ox) / dx;
              if (tx > tFloor && tx < tExit) tExit = tx;
            }
            if (Math.abs(dy) > 1e-6) {
              const ty = ((dy > 0 ? p.cy + p.hy : p.cy - p.hy) - oy) / dy;
              if (ty > tFloor && ty < tExit) tExit = ty;
            }
            const tPit = Math.min(maxRange, tExit, (p.bottomZ - oz) / dz);
            if (tPit > 0.02 && tPit < bestT) {
              bestT = tPit;
              bestZ = Math.max(p.bottomZ, oz + dz * tPit);
              bestKind = 3;
            }
            inPit = true;
            break;
          }
        }
        if (!inPit) {
          bestT = tFloor;
          bestZ = 0.0;
          bestKind = 0;
        }
      }
    }

    const testLocalBox = (
      lox: number,
      loy: number,
      loz: number,
      ldx: number,
      ldy: number,
      ldz: number,
      hx: number,
      hy: number,
      topZ: number
    ) => {
      if (topZ <= 0.002) return;
      let tmin = 0.02;
      let tmax = bestT;

      if (Math.abs(ldx) < 1e-6) {
        if (Math.abs(lox) > hx) return;
      } else {
        const inv = 1.0 / ldx;
        let t1 = (-hx - lox) * inv;
        let t2 = (hx - lox) * inv;
        if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return;
      }

      if (Math.abs(ldy) < 1e-6) {
        if (Math.abs(loy) > hy) return;
      } else {
        const inv = 1.0 / ldy;
        let t1 = (-hy - loy) * inv;
        let t2 = (hy - loy) * inv;
        if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return;
      }

      let hitTop = false;
      if (Math.abs(ldz) < 1e-6) {
        if (loz < -0.02 || loz > topZ) return;
      } else {
        const inv = 1.0 / ldz;
        let t1 = (-0.02 - loz) * inv;
        let t2 = (topZ - loz) * inv;
        let enterZ = -1;
        if (t1 > t2) {
          const tmp = t1; t1 = t2; t2 = tmp;
          enterZ = 1; // +Z üst yüzden giriş
        }
        if (t1 > tmin) {
          tmin = t1;
          hitTop = enterZ === 1;
        }
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return;
      }

      if (tmin > 0.02 && tmin < bestT) {
        bestT = tmin;
        const hz = loz + ldz * tmin;
        bestZ = hitTop ? topZ : topZ > 0.14 ? Math.max(hz, 0.22) : Math.max(hz, topZ * 0.85);
        bestKind = topZ > 0.14 && !hitTop ? 2 : 1;
      }
    };

    // 2. Statik AABB basamak & duvarlar
    for (let i = 0; i < this.aabbs.length; i++) {
      const b = this.aabbs[i];
      testLocalBox(ox - b.cx, oy - b.cy, oz, dx, dy, dz, b.hx, b.hy, b.topZ);
    }

    // 3. Statik OBB molozlar
    for (let i = 0; i < this.obbs.length; i++) {
      const b = this.obbs[i];
      const rx = ox - b.cx;
      const ry = oy - b.cy;
      testLocalBox(
        b.cosYaw * rx + b.sinYaw * ry,
        -b.sinYaw * rx + b.cosYaw * ry,
        oz,
        b.cosYaw * dx + b.sinYaw * dy,
        -b.sinYaw * dx + b.cosYaw * dy,
        dz,
        b.hx,
        b.hy,
        b.topZ
      );
    }

    // 4. Dinamik MuJoCo blokları
    for (let i = 0; i < this.dynamicObbs.length; i++) {
      const b = this.dynamicObbs[i];
      const rx = ox - b.cx;
      const ry = oy - b.cy;
      testLocalBox(
        b.cosYaw * rx + b.sinYaw * ry,
        -b.sinYaw * rx + b.cosYaw * ry,
        oz,
        b.cosYaw * dx + b.sinYaw * dy,
        -b.sinYaw * dx + b.cosYaw * dy,
        dz,
        b.hx,
        b.hy,
        b.topZ
      );
    }

    return { t: bestT, z: bestZ, kind: bestKind };
  }

  private writeMemoryCell(ix: number, iy: number, zVal: number, stamp: number, quality: number): void {
    if (!Number.isFinite(zVal) || !Number.isFinite(stamp)) return;
    const N = this.memN;
    const sx = ((ix % N) + N) % N;
    const sy = ((iy % N) + N) % N;
    const slot = sx * N + sy;
    const sameCoord = this.memIx[slot] === ix && this.memIy[slot] === iy;
    if (quality === 2 && sameCoord && this.memQuality[slot] === 2 && Math.abs(stamp - this.memStamp[slot]) < 1e-6) {
      if (zVal > this.memZ[slot]) this.memZ[slot] = zVal;
      return;
    }
    if (quality === 1 && sameCoord && this.memQuality[slot] > 0) {
      const dt = stamp - this.memStamp[slot];
      // Bug T2 fix: never overwrite fresh direct ToF hits (quality=2, age < 0.5 s)
      if (this.memQuality[slot] === 2 && dt < 0.50) {
        return;
      }
      // Bug T2 fix: never smear a higher deck/edge value over a deeper measured gap/pit cell
      if (dt >= -0.01 && dt <= 12.0 && this.memZ[slot] < zVal - 0.045) {
        return;
      }
      if (Math.abs(dt) < 1e-6 && this.memQuality[slot] === 1) {
        // Same-tick smear collision: prefer deeper/lower zVal so gap/drop cells are never masked upward
        if (zVal < this.memZ[slot]) {
          this.memZ[slot] = zVal;
        }
        return;
      }
      if (dt < 0.35) {
        return;
      }
    }
    this.memIx[slot] = ix;
    this.memIy[slot] = iy;
    this.memZ[slot] = zVal;
    this.memStamp[slot] = stamp;
    this.memQuality[slot] = quality;
  }

  /**
   * Çift -15° öne-aşağı eğik ST VL53L8CX 8x8 ToF sensörlerinden gerçek konik ışın taraması yapar,
   * temas noktalarını gürültülü ölçüm olarak odometri hafızasına yazar.
   */
  public updateFromFrontTofRays(
    torsoX: number,
    torsoY: number,
    torsoZ: number,
    yawRad: number,
    pitchRad: number,
    rollRad: number,
    simTimeSec: number,
    seedSupportZ?: number,
    addSensorNoise: boolean = true,
    jointPos?: Float32Array | number[]
  ): void {
    if (
      !Number.isFinite(torsoX) ||
      !Number.isFinite(torsoY) ||
      !Number.isFinite(torsoZ) ||
      !Number.isFinite(yawRad) ||
      !Number.isFinite(pitchRad) ||
      !Number.isFinite(rollRad) ||
      !Number.isFinite(simTimeSec)
    ) {
      return;
    }
    if (this.memSeeded && simTimeSec < this.memLastSimTime - 0.05) {
      this.resetToFMemory();
    }
    if (this.memSeeded && Math.abs(simTimeSec - this.memLastSimTime) < 1e-6) return;
    this.memLastSimTime = simTimeSec;

    if (!this.memSeeded) {
      const baseZ = seedSupportZ !== undefined && Number.isFinite(seedSupportZ) ? seedSupportZ : 0.0;
      const rCells = 8;
      const cix = Math.round(torsoX / this.memRes);
      const ciy = Math.round(torsoY / this.memRes);
      for (let dx = -rCells; dx <= rCells; dx++) {
        for (let dy = -rCells; dy <= rCells; dy++) {
          if (dx * dx + dy * dy <= rCells * rCells) {
            this.writeMemoryCell(cix + dx, ciy + dy, baseZ, simTimeSec - 0.5, 3);
          }
        }
      }
      this.memSeeded = true;
    }

    const cy = Math.cos(yawRad), sy = Math.sin(yawRad);
    const cp = Math.cos(pitchRad), sp = Math.sin(pitchRad);
    const cr = Math.cos(rollRad), sr = Math.sin(rollRad);

    // ZYX gövde->dünya rotasyon matrisi
    const r00 = cy * cp, r01 = cy * sp * sr - sy * cr, r02 = cy * sp * cr + sy * sr;
    const r10 = sy * cp, r11 = sy * sp * sr + cy * cr, r12 = sy * sp * cr - cy * sr;
    const r20 = -sp, r21 = cp * sr, r22 = cp * cr;

    const invRes = 1.0 / this.memRes;
    const deg2rad = Math.PI / 180.0;
    let rayIdx = 0;
    const hitIx = new Int32Array(64);
    const hitIy = new Int32Array(64);
    const hitNoisyZ = new Float32Array(64);
    let hitCount = 0;

    for (let side = 0; side < 2; side++) {
      const signY = side === 0 ? 1.0 : -1.0; // Sol (+Y) ve Sağ (-Y)
      const lx0 = 0.098;
      const ly0 = signY * 0.0198;
      const lz0 = 0.004;
      const ox = torsoX + r00 * lx0 + r01 * ly0 + r02 * lz0;
      const oy = torsoY + r10 * lx0 + r11 * ly0 + r12 * lz0;
      const oz = torsoZ + r20 * lx0 + r21 * ly0 + r22 * lz0;
      const toeYaw = signY * 6.0 * deg2rad;

      for (let row = 0; row < 4; row++) {
        const pitchLocal = (-37.0 + row * 13.0) * deg2rad; // -37° .. +2° (-15° merkezli 45° koni; tof_memory.py 1:1)
        const cpl = Math.cos(pitchLocal);
        const spl = Math.sin(pitchLocal);
        for (let col = 0; col < 8; col++) {
          const yawLocal = toeYaw + (-21.0 + (col / 7) * 42.0) * deg2rad;
          const bdx = cpl * Math.cos(yawLocal);
          const bdy = cpl * Math.sin(yawLocal);
          const bdz = spl;

          const wdx = r00 * bdx + r01 * bdy + r02 * bdz;
          const wdy = r10 * bdx + r11 * bdy + r12 * bdz;
          const wdz = r20 * bdx + r21 * bdy + r22 * bdz;

          const hit = this.raycastTerrainHit(ox, oy, oz, wdx, wdy, wdz, 0.92);
          const hx = ox + wdx * hit.t;
          const hy = oy + wdy * hit.t;
          const hz = oz + wdz * hit.t;

          const p7 = rayIdx * 7;
          this.frontTofRays[p7 + 0] = ox;
          this.frontTofRays[p7 + 1] = oy;
          this.frontTofRays[p7 + 2] = oz;
          this.frontTofRays[p7 + 3] = hx;
          this.frontTofRays[p7 + 4] = hy;
          this.frontTofRays[p7 + 5] = hz;
          this.frontTofRays[p7 + 6] = hit.kind;

          // Map physically LEFT (+Y, col=7) -> maskCol=0..2 (L1) and RIGHT (-Y, col=0) -> maskCol=5..7 (R1)
          const maskIdx = side * 32 + row * 8 + (7 - col);
          this.rawRangeMaskBuf[maskIdx] = hit.t;
          this.rayHitXBuf[rayIdx] = hx;
          this.rayHitYBuf[rayIdx] = hy;
          this.rayHitZBuf[rayIdx] = hit.z;
          this.rayHitTBuf[rayIdx] = hit.t;
          this.rayMaskIdxBuf[rayIdx] = maskIdx;
          rayIdx++;
        }
      }
    }

    // Bug T2 fix: Dual-sensor FK-aware raised L1/R1 front-leg self-hit rejection (-1.0 sentinel).
    // side=0 (LEFT sensor) is masked ONLY by raised L1; side=1 (RIGHT sensor) ONLY by raised R1.
    // row=0 (-37 deg) looks down at the flat floor (~0.106 m < 0.14 m) and is excluded so flat floor is never falsely masked.
    const leftJointOnly =
      jointPos && jointPos.length >= 3 ? [jointPos[0], jointPos[1], jointPos[2], 0, 0, 0] : undefined;
    const rightJointOnly =
      jointPos && jointPos.length >= 6 ? [0, 0, 0, jointPos[3], jointPos[4], jointPos[5]] : undefined;
    const maskedLeft = maskFrontLegSelfHits3D(this.rawRangeMaskBuf.subarray(0, 32), leftJointOnly);
    const maskedRight = maskFrontLegSelfHits3D(this.rawRangeMaskBuf.subarray(32, 64), rightJointOnly);

    this.frontTofRanges.set(maskedLeft.ranges, 0);
    this.frontTofValidMask.set(maskedLeft.validMask, 0);
    this.frontTofRanges.set(maskedRight.ranges, 32);
    this.frontTofValidMask.set(maskedRight.validMask, 32);

    // Preserve row=0 (-37 deg floor-facing row) on both sensors when ray range is valid
    for (let side = 0; side < 2; side++) {
      const row0Base = side * 32;
      for (let c = 0; c < 8; c++) {
        const mIdx = row0Base + c;
        const rawR = this.rawRangeMaskBuf[mIdx];
        if (Number.isFinite(rawR) && rawR >= 0.0) {
          this.frontTofRanges[mIdx] = rawR;
          this.frontTofValidMask[mIdx] = 1.0;
        }
      }
    }

    for (let r = 0; r < rayIdx; r++) {
      const mIdx = this.rayMaskIdxBuf[r];
      if (this.frontTofValidMask[mIdx] < 0.5 || this.frontTofRanges[mIdx] < 0.0) continue;
      if (this.rayHitTBuf[r] < 0.88) {
        const noisyZ = addSensorNoise
          ? this.rayHitZBuf[r] + this.sampleGaussianNoise(this.tofNoiseSigmaM)
          : this.rayHitZBuf[r];
        const ix = Math.round(this.rayHitXBuf[r] * invRes);
        const iy = Math.round(this.rayHitYBuf[r] * invRes);
        this.writeMemoryCell(ix, iy, noisyZ, simTimeSec, 2);
        hitIx[hitCount] = ix;
        hitIy[hitCount] = iy;
        hitNoisyZ[hitCount] = noisyZ;
        hitCount++;
      }
    }
    for (let h = 0; h < hitCount; h++) {
      const ix = hitIx[h];
      const iy = hitIy[h];
      const nz = hitNoisyZ[h];
      this.writeMemoryCell(ix + 1, iy, nz, simTimeSec, 1);
      this.writeMemoryCell(ix - 1, iy, nz, simTimeSec, 1);
      this.writeMemoryCell(ix, iy + 1, nz, simTimeSec, 1);
      this.writeMemoryCell(ix, iy - 1, nz, simTimeSec, 1);
    }
    this.frontTofRayCount = rayIdx;
  }

  /**
   * Robotun gövde konumu, yönelimi ve (opsiyonel) gövde pitch/roll eğimine göre
   * 63 noktalı konik 2.5D yükseklik vektörünü hesaplar.
   * Canlı modda ön ToF konisi + odometri hafızasından okur; görülmemiş hücreler düz zemin önkabulu alır.
   */
  public computeElevationGrid(
    torsoX: number,
    torsoY: number,
    torsoZ: number,
    yawRad: number,
    outGrid?: Float32Array,
    addSensorNoise: boolean = true,
    minClamp: number = -0.22,
    maxClamp: number = 0.35,
    pitchRad: number = 0.0,
    rollRad: number = 0.0,
    supportGroundZ?: number,
    useRollingMemory: boolean = true
  ): Float32Array {
    const grid = outGrid || new Float32Array(63);
    const safeTorsoX = Number.isFinite(torsoX) ? torsoX : 0.0;
    const safeTorsoY = Number.isFinite(torsoY) ? torsoY : 0.0;
    const safeTorsoZ = Number.isFinite(torsoZ) ? torsoZ : 0.06;
    const safeYaw = Number.isFinite(yawRad) ? yawRad : 0.0;
    const safePitch = Number.isFinite(pitchRad) ? pitchRad : 0.0;
    const safeRoll = Number.isFinite(rollRad) ? rollRad : 0.0;
    const cy = Math.cos(safeYaw);
    const sy = Math.sin(safeYaw);
    const baseRefZ =
      supportGroundZ !== undefined && Number.isFinite(supportGroundZ)
        ? supportGroundZ
        : safeTorsoZ - 0.060;
    const tiltDx = -Math.sin(safePitch);
    const tiltDy = Math.cos(safePitch) * Math.sin(safeRoll);
    const invRes = 1.0 / this.memRes;
    const N = this.memN;
    const useMem = useRollingMemory && this.memSeeded;

    for (let i = 0; i < 63; i++) {
      const lx = this.gridLocalX[i];
      const ly = this.gridLocalY[i];

      const wx = safeTorsoX + cy * lx - sy * ly;
      const wy = safeTorsoY + sy * lx + cy * ly;
      const refZAtPoint = baseRefZ + lx * tiltDx + ly * tiltDy;

      let groundZ = 0.0;
      let noiseAddedAlready = false;
      if (useMem) {
        const ix = Math.round(wx * invRes);
        const iy = Math.round(wy * invRes);
        const sx = ((ix % N) + N) % N;
        const syi = ((iy % N) + N) % N;
        const slot = sx * N + syi;
        const age = this.memLastSimTime - this.memStamp[slot];
        if (this.memIx[slot] === ix && this.memIy[slot] === iy && age >= -0.01 && age <= 12.0) {
          groundZ = this.memZ[slot];
          noiseAddedAlready = true;
          this.gridCellSource[i] = age <= 0.16 ? 2 : 1;
          const ageClamped = Math.max(0.0, age);
          const ageFactor = ageClamped <= 0.16 ? 1.0 : Math.max(0.10, Math.exp(-(ageClamped - 0.16) / 3.5));
          const q = this.memQuality[slot];
          const qMult = q === 2 ? 1.0 : q === 1 ? 0.80 : 0.50;
          this.gridConfidence[i] = Math.max(0.0, Math.min(1.0, qMult * ageFactor));
        } else {
          // Görülmemiş / süresi dolmuş hücreler: eğimden bağımsız tam sıfır (hayalet duvar/gürültü yok)
          groundZ = refZAtPoint;
          noiseAddedAlready = true;
          this.gridCellSource[i] = 0;
          this.gridConfidence[i] = 0.0;
        }
      } else {
        groundZ = this.getTerrainHeight(wx, wy);
        this.gridCellSource[i] = lx >= 0.14 ? 2 : 1;
        this.gridConfidence[i] = lx >= 0.14 ? 1.0 : 0.75;
      }

      const rawDeltaZ = Number.isFinite(groundZ) ? groundZ - refZAtPoint : 0.0;
      const noisyDeltaZ = addSensorNoise && !noiseAddedAlready
        ? rawDeltaZ + this.sampleGaussianNoise(this.tofNoiseSigmaM)
        : rawDeltaZ;
      const quantizedDeltaZ = Math.round(noisyDeltaZ * 1000.0) / 1000.0;
      grid[i] = Math.max(minClamp, Math.min(maxClamp, quantizedDeltaZ));
    }

    return grid;
  }
}

