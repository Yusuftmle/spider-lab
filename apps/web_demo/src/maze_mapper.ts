/**
 * Yerleşik (Onboard) 2D ToF Doluluk Haritası & İyimser A* Kaçış Planlayıcısı
 *
 * Sıfır harici/ground-truth bilgi kullanır; yalnızca robotun 63-noktalı ToF ızgarası,
 * yan ToF mesafeleri ve odometrisiyle gerçek zamanlı lokal harita örer.
 * - Açık alanlarda/alçak basamaklarda (<= 0.135 m) doğrudan hedefe giden çizgiyi korur.
 * - U-çıkmazı veya çok odalı labirentlerde engelleri belleğe işler, 8-komşulu A* ile
 *   çıkış/yan koridor ara hedefleri üretir.
 * - Tamamen çıkışsız kapalı alanlarda ulaşılabilir en az ziyaret edilmiş iç hücreye
 *   devriye (patrol) hedefi vererek çıkış olmadığını sistematik doğrular.
 */
export class OnboardTofMazeMapper {
  public readonly res: number;
  public readonly minX: number;
  public readonly maxX: number;
  public readonly minY: number;
  public readonly maxY: number;
  public readonly nx: number;
  public readonly ny: number;

  private readonly occ: Float32Array;
  private readonly elevCost: Float32Array;
  private readonly seenFree: Uint8Array;
  private readonly visits: Float32Array;

  // Sıfır GC ayırmalı A* çalışma tamponları
  private readonly blocked: Uint8Array;
  private readonly closed: Uint8Array;
  private readonly gCost: Float32Array;
  private readonly parent: Int32Array;
  private readonly visitedList: Int32Array;
  private readonly pathBuf: Int32Array;
  private readonly heapKey: Float32Array;
  private readonly heapIdx: Int32Array;

  public lastPathLen: number = 0;
  public lastSubgoalX: number = 0;
  public lastSubgoalY: number = 0;
  public lastDetourActive: boolean = false;
  public lastSealed: boolean = false;

  constructor(cellSize = 0.05, minX = -2.5, maxX = 8.5, minY = -3.5, maxY = 3.5) {
    this.res = cellSize;
    this.minX = minX;
    this.maxX = maxX;
    this.minY = minY;
    this.maxY = maxY;
    this.nx = Math.round((maxX - minX) / cellSize);
    this.ny = Math.round((maxY - minY) / cellSize);
    const total = this.nx * this.ny;

    this.occ = new Float32Array(total);
    this.elevCost = new Float32Array(total);
    this.seenFree = new Uint8Array(total);
    this.visits = new Float32Array(total);

    this.blocked = new Uint8Array(total);
    this.closed = new Uint8Array(total);
    this.gCost = new Float32Array(total);
    this.parent = new Int32Array(total);
    this.visitedList = new Int32Array(total);
    this.pathBuf = new Int32Array(total);
    this.heapKey = new Float32Array(total * 4);
    this.heapIdx = new Int32Array(total * 4);
  }

  public reset(): void {
    this.occ.fill(0);
    this.elevCost.fill(0);
    this.seenFree.fill(0);
    this.visits.fill(0);
    this.lastPathLen = 0;
    this.lastSubgoalX = 0;
    this.lastSubgoalY = 0;
    this.lastDetourActive = false;
    this.lastSealed = false;
  }

  public clearLastPath(): void {
    this.lastPathLen = 0;
    this.lastDetourActive = false;
    this.lastSealed = false;
  }

  public getGridData(): {
    occ: Float32Array;
    seenFree: Uint8Array;
    visits: Float32Array;
    nx: number;
    ny: number;
    minX: number;
    minY: number;
    res: number;
  } {
    return {
      occ: this.occ,
      seenFree: this.seenFree,
      visits: this.visits,
      nx: this.nx,
      ny: this.ny,
      minX: this.minX,
      minY: this.minY,
      res: this.res,
    };
  }

  public getLastPath(): { buf: Int32Array; len: number } {
    return { buf: this.pathBuf, len: this.lastPathLen };
  }

  private worldToCell(x: number, y: number): [number, number] {
    let ix = Math.floor((x - this.minX) / this.res);
    let iy = Math.floor((y - this.minY) / this.res);
    if (ix < 0) ix = 0;
    else if (ix >= this.nx) ix = this.nx - 1;
    if (iy < 0) iy = 0;
    else if (iy >= this.ny) iy = this.ny - 1;
    return [ix, iy];
  }

  private cellToWorld(ix: number, iy: number): [number, number] {
    return [
      this.minX + (ix + 0.5) * this.res,
      this.minY + (iy + 0.5) * this.res,
    ];
  }

  public updateFromToF(
    posX: number,
    posY: number,
    yaw: number,
    gridLocalX: Float32Array,
    gridLocalY: Float32Array,
    el63: Float32Array,
    clearLeft: number,
    clearRight: number,
    fwdRays?: ReadonlyArray<{ relAng: number; dist: number }>,
    markDeepCliffs: boolean = true
  ): void {
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const [rcx, rcy] = this.worldToCell(posX, posY);
    const rCenter = rcx * this.ny + rcy;
    this.visits[rCenter] += 1.0;

    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const nx = rcx + dx;
        const ny = rcy + dy;
        if (nx >= 0 && nx < this.nx && ny >= 0 && ny < this.ny) {
          const idx = nx * this.ny + ny;
          this.seenFree[idx] = 1;
          if (dx === 0 && dy === 0) {
            this.occ[idx] = Math.max(0.0, this.occ[idx] - 0.5);
          }
        }
      }
    }

    const el63Blocked: number[] = [];
    for (let i = 0; i < 63; i++) {
      const wx = posX + cy * gridLocalX[i] - sy * gridLocalY[i];
      const wy = posY + sy * gridLocalX[i] + cy * gridLocalY[i];
      const [ix, iy] = this.worldToCell(wx, wy);
      const idx = ix * this.ny + iy;
      const val = el63[i];
      if (val > 0.135) {
        this.occ[idx] = Math.min(5.0, this.occ[idx] + 1.5);
        this.elevCost[idx] = 2.5;
        el63Blocked.push(idx);
      } else if (markDeepCliffs && val < -0.145 && gridLocalX[i] >= 0.05) {
        // Bacak boyunu aşan dik uçurumları (>14.5 cm) da duvar gibi geçilmez engel olarak haritaya işle
        this.occ[idx] = Math.min(5.0, this.occ[idx] + 1.5);
        this.elevCost[idx] = 2.5;
        el63Blocked.push(idx);
      } else if (val > 0.025) {
        // Traversability cost: prefer lower/flatter terrain over high step edges (0.025..0.135 m)
        const stepPenalty = Math.min(2.2, (val - 0.025) * 20.0);
        this.elevCost[idx] = Math.max(this.elevCost[idx] * 0.9, stepPenalty);
      } else if (val >= -0.04) {
        this.elevCost[idx] *= 0.7;
      } else if (val > -0.10) {
        this.seenFree[idx] = 1;
        this.occ[idx] = Math.max(0.0, this.occ[idx] - 0.35);
      }
    }

    // Ön çok bölgeli VL53L8CX ToF ışınları (0.80 m menzile kadar koridor duvarlarını çarpmadan haritalar)
    if (fwdRays) {
      const blockedSet = el63Blocked.length > 0 ? new Set<number>(el63Blocked) : null;
      for (let r = 0; r < fwdRays.length; r++) {
        const { relAng, dist } = fwdRays[r];
        const rayAng = yaw + relAng;
        const ca = Math.cos(rayAng);
        const sa = Math.sin(rayAng);
        const maxFree = Math.max(0.0, Math.min(dist, 0.80) - 0.06);
        const steps = Math.floor(maxFree / (this.res * 0.7));
        for (let k = 1; k <= steps; k++) {
          const d = k * this.res * 0.7;
          const [ix, iy] = this.worldToCell(posX + ca * d, posY + sa * d);
          const idx = ix * this.ny + iy;
          if (blockedSet && blockedSet.has(idx)) continue;
          this.seenFree[idx] = 1;
          this.occ[idx] = Math.max(0.0, this.occ[idx] - 0.20);
        }
        if (dist < 0.78) {
          const [ix, iy] = this.worldToCell(posX + ca * (dist + 0.04), posY + sa * (dist + 0.04));
          const idx = ix * this.ny + iy;
          this.occ[idx] = Math.min(5.0, this.occ[idx] + 1.4);
        }
      }
      // Ardışık ToF ışın çarpma noktaları <0.24m ise arayı doldur (5cm grid'de duvar sızıntısını önler, >=25cm deliği açık bırakır)
      for (let i = 0; i < fwdRays.length - 1; i++) {
        const a0 = fwdRays[i].relAng;
        const d0 = fwdRays[i].dist;
        const a1 = fwdRays[i + 1].relAng;
        const d1 = fwdRays[i + 1].dist;
        if (d0 < 0.78 && d1 < 0.78) {
          const x0 = posX + Math.cos(yaw + a0) * (d0 + 0.04);
          const y0 = posY + Math.sin(yaw + a0) * (d0 + 0.04);
          const x1 = posX + Math.cos(yaw + a1) * (d1 + 0.04);
          const y1 = posY + Math.sin(yaw + a1) * (d1 + 0.04);
          if (Math.hypot(x1 - x0, y1 - y0) < 0.24) {
            for (const tFrac of [0.25, 0.5, 0.75]) {
              const [ixm, iym] = this.worldToCell(x0 + (x1 - x0) * tFrac, y0 + (y1 - y0) * tFrac);
              const idxm = ixm * this.ny + iym;
              this.occ[idxm] = Math.min(5.0, this.occ[idxm] + 1.4);
            }
          }
        }
      }
    }

    // Yan ToF ışınlarından yanal açıklık işaretleme (köşelerde sahte duvar üretmez)
    const sideAngles = [Math.PI * 0.5, -Math.PI * 0.5];
    const sideDists = [clearLeft, clearRight];
    for (let s = 0; s < 2; s++) {
      const ang = yaw + sideAngles[s];
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const maxFree = Math.max(0.0, Math.min(sideDists[s], 0.45) - 0.08);
      const stepsFree = Math.floor(maxFree / (this.res * 0.8));
      for (let k = 1; k <= stepsFree; k++) {
        const d = k * this.res * 0.8;
        const [ix, iy] = this.worldToCell(posX + ca * d, posY + sa * d);
        const idx = ix * this.ny + iy;
        this.seenFree[idx] = 1;
        this.occ[idx] = Math.max(0.0, this.occ[idx] - 0.15);
      }
    }
  }

  private runAstar(
    sx: number,
    sy: number,
    gx: number,
    gy: number,
    rCells: number
  ): { reachable: boolean; pathLen: number; sealed: boolean } {
    const total = this.nx * this.ny;
    this.blocked.fill(0);

    for (let ix = 0; ix < this.nx; ix++) {
      const rowOff = ix * this.ny;
      for (let iy = 0; iy < this.ny; iy++) {
        if (this.occ[rowOff + iy] >= 1.2) {
          const x0 = Math.max(0, ix - rCells);
          const x1 = Math.min(this.nx - 1, ix + rCells);
          const y0 = Math.max(0, iy - rCells);
          const y1 = Math.min(this.ny - 1, iy + rCells);
          for (let bx = x0; bx <= x1; bx++) {
            const bOff = bx * this.ny;
            for (let by = y0; by <= y1; by++) {
              this.blocked[bOff + by] = 1;
            }
          }
        }
      }
    }
    const startIdx = sx * this.ny + sy;
    const goalIdx = gx * this.ny + gy;
    this.blocked[startIdx] = 0;
    this.blocked[goalIdx] = 0;

    this.closed.fill(0);
    this.gCost.fill(1e9);
    this.parent.fill(-1);
    this.gCost[startIdx] = 0.0;

    let heapSize = 0;
    const pushHeap = (key: number, idx: number) => {
      if (heapSize >= this.heapKey.length) return;
      let i = heapSize++;
      this.heapKey[i] = key;
      this.heapIdx[i] = idx;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (this.heapKey[p] <= this.heapKey[i]) break;
        const tk = this.heapKey[p];
        const ti = this.heapIdx[p];
        this.heapKey[p] = this.heapKey[i];
        this.heapIdx[p] = this.heapIdx[i];
        this.heapKey[i] = tk;
        this.heapIdx[i] = ti;
        i = p;
      }
    };
    const popHeap = (): number => {
      const top = this.heapIdx[0];
      heapSize--;
      if (heapSize > 0) {
        this.heapKey[0] = this.heapKey[heapSize];
        this.heapIdx[0] = this.heapIdx[heapSize];
        let i = 0;
        while (true) {
          const l = 2 * i + 1;
          const r = l + 1;
          let smallest = i;
          if (l < heapSize && this.heapKey[l] < this.heapKey[smallest]) smallest = l;
          if (r < heapSize && this.heapKey[r] < this.heapKey[smallest]) smallest = r;
          if (smallest === i) break;
          const tk = this.heapKey[i];
          const ti = this.heapIdx[i];
          this.heapKey[i] = this.heapKey[smallest];
          this.heapIdx[i] = this.heapIdx[smallest];
          this.heapKey[smallest] = tk;
          this.heapIdx[smallest] = ti;
          i = smallest;
        }
      }
      return top;
    };

    pushHeap(Math.hypot(gx - sx, gy - sy), startIdx);

    const dxArr = [1, -1, 0, 0, 1, 1, -1, -1];
    const dyArr = [0, 0, 1, -1, 1, -1, 1, -1];
    const stepCostArr = [1.0, 1.0, 1.0, 1.0, 1.414, 1.414, 1.414, 1.414];

    let expansions = 0;
    let closedCount = 0;
    const maxExpansions = Math.min(total, 3200);
    let pops = 0;
    const maxPops = maxExpansions * 4;

    while (heapSize > 0 && expansions < maxExpansions && pops < maxPops) {
      pops++;
      const cur = popHeap();
      if (this.closed[cur]) continue;
      this.closed[cur] = 1;
      this.visitedList[closedCount++] = cur;
      expansions++;

      if (cur === goalIdx) {
        let len = 0;
        let trace = goalIdx;
        while (trace !== -1 && trace !== startIdx && len < total) {
          this.pathBuf[len++] = trace;
          trace = this.parent[trace];
        }
        for (let i = 0; i < (len >> 1); i++) {
          const tmp = this.pathBuf[i];
          this.pathBuf[i] = this.pathBuf[len - 1 - i];
          this.pathBuf[len - 1 - i] = tmp;
        }
        return { reachable: true, pathLen: len, sealed: false };
      }

      const cx = Math.floor(cur / this.ny);
      const cy = cur - cx * this.ny;
      const gc = this.gCost[cur];

      for (let d = 0; d < 8; d++) {
        const nx = cx + dxArr[d];
        const ny = cy + dyArr[d];
        if (nx < 0 || nx >= this.nx || ny < 0 || ny >= this.ny) continue;
        const nIdx = nx * this.ny + ny;
        if (this.blocked[nIdx] || this.closed[nIdx]) continue;
        if (dxArr[d] !== 0 && dyArr[d] !== 0 && (this.blocked[(cx + dxArr[d]) * this.ny + cy] || this.blocked[cx * this.ny + (cy + dyArr[d])])) continue;

        let adjWall = 0.0;
        if (nx + 1 < this.nx && this.occ[(nx + 1) * this.ny + ny] >= 1.2) adjWall += 0.75;
        if (nx - 1 >= 0 && this.occ[(nx - 1) * this.ny + ny] >= 1.2) adjWall += 0.75;
        if (ny + 1 < this.ny && this.occ[nx * this.ny + ny + 1] >= 1.2) adjWall += 0.75;
        if (ny - 1 >= 0 && this.occ[nx * this.ny + ny - 1] >= 1.2) adjWall += 0.75;
        if (nx + 2 < this.nx && this.occ[(nx + 2) * this.ny + ny] >= 1.2) adjWall += 0.35;
        if (nx - 2 >= 0 && this.occ[(nx - 2) * this.ny + ny] >= 1.2) adjWall += 0.35;
        if (ny + 2 < this.ny && this.occ[nx * this.ny + ny + 2] >= 1.2) adjWall += 0.35;
        if (ny - 2 >= 0 && this.occ[nx * this.ny + ny - 2] >= 1.2) adjWall += 0.35;

        const ng = gc + stepCostArr[d] + adjWall + this.elevCost[nIdx];
        if (ng < this.gCost[nIdx]) {
          this.gCost[nIdx] = ng;
          this.parent[nIdx] = cur;
          const h = Math.hypot(gx - nx, gy - ny);
          pushHeap(ng + h, nIdx);
        }
      }
    }

    // Çıkışsız/kapalı oda: hedefe yol yok -> en az ziyaret edilen iç hücreye devriye hedefi ver
    const sealed = heapSize === 0;
    let bestPatrol = startIdx;
    let bestScore = 1e9;
    for (let i = 0; i < closedCount; i++) {
      const cIdx = this.visitedList[i];
      if (cIdx === startIdx) continue;
      const cx = Math.floor(cIdx / this.ny);
      const cy = cIdx - cx * this.ny;
      const sc = this.visits[cIdx] * 2.0 - 0.15 * Math.hypot(cx - sx, cy - sy);
      if (sc < bestScore) {
        bestScore = sc;
        bestPatrol = cIdx;
      }
    }

    let len = 0;
    let trace = bestPatrol;
    while (trace !== -1 && trace !== startIdx && len < total) {
      this.pathBuf[len++] = trace;
      trace = this.parent[trace];
    }
    for (let i = 0; i < (len >> 1); i++) {
      const tmp = this.pathBuf[i];
      this.pathBuf[i] = this.pathBuf[len - 1 - i];
      this.pathBuf[len - 1 - i] = tmp;
    }
    return { reachable: false, pathLen: len, sealed };
  }

  public hasHighCostOnSegment(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    minCost = 0.75
  ): boolean {
    const dist = Math.hypot(x1 - x0, y1 - y0);
    const steps = Math.max(2, Math.ceil(dist / (this.res * 0.75)));
    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      const [ix, iy] = this.worldToCell(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
      if (this.elevCost[ix * this.ny + iy] >= minCost) return true;
    }
    return false;
  }

  public planSubgoal(
    posX: number,
    posY: number,
    targetX: number,
    targetY: number
  ): { subX: number; subY: number; sealed: boolean; detourActive: boolean } {
    const [sx, sy] = this.worldToCell(posX, posY);
    const [gx, gy] = this.worldToCell(targetX, targetY);

    const calcMaxDev = (pathArr: Int32Array, len: number): number => {
      if (len <= 0) return 0.0;
      const seg = Math.hypot(targetX - posX, targetY - posY);
      if (seg < 1e-3) return 0.0;
      const ux = (targetX - posX) / seg;
      const uy = (targetY - posY) / seg;
      let md = 0.0;
      for (let i = 0; i < len; i++) {
        const cell = pathArr[i];
        const cxi = Math.floor(cell / this.ny);
        const cyi = cell - cxi * this.ny;
        const [wx, wy] = this.cellToWorld(cxi, cyi);
        const dPerp = Math.abs((wx - posX) * uy - (wy - posY) * ux);
        if (dPerp > md) md = dPerp;
      }
      return md;
    };

    let res = this.runAstar(sx, sy, gx, gy, 3);
    const path3 = this.pathBuf.slice(0, res.pathLen);
    const dev3 = res.reachable ? calcMaxDev(path3, res.pathLen) : 0.0;
    if (!res.reachable || dev3 > 0.28) {
      const res1 = this.runAstar(sx, sy, gx, gy, 1);
      const dev1 = res1.reachable ? calcMaxDev(this.pathBuf, res1.pathLen) : 0.0;

      if (
        res1.reachable &&
        (!res.reachable || res1.pathLen * 1.30 + 6 < res.pathLen || dev3 > dev1 + 0.18)
      ) {
        res = res1;
      } else {
        this.pathBuf.set(path3, 0);
      }
    }

    if (!res.reachable && res.pathLen < 2) {
      const savedPath = this.pathBuf.slice(0, res.pathLen);
      const res0 = this.runAstar(sx, sy, gx, gy, 0);
      if (res0.reachable && res0.pathLen > 0) {
        res = res0;
      } else {
        this.pathBuf.set(savedPath, 0);
      }
    }

    if (res.pathLen === 0) {
      this.lastPathLen = 0;
      this.lastSubgoalX = targetX;
      this.lastSubgoalY = targetY;
      this.lastDetourActive = false;
      this.lastSealed = res.sealed;
      return { subX: targetX, subY: targetY, sealed: res.sealed, detourActive: false };
    }

    const lookIdx = Math.min(res.pathLen - 1, 9);
    const cell = this.pathBuf[lookIdx];
    const cx = Math.floor(cell / this.ny);
    const cy = cell - cx * this.ny;
    const [wx, wy] = this.cellToWorld(cx, cy);
    const detourActive = res.sealed || res.reachable;
    this.lastPathLen = res.pathLen;
    this.lastSubgoalX = wx;
    this.lastSubgoalY = wy;
    this.lastDetourActive = detourActive;
    this.lastSealed = res.sealed;
    return { subX: wx, subY: wy, sealed: res.sealed, detourActive };
  }

  /**
   * Hedef yönünde haritalanmış gerçek bir duvar engeli olup olmadığını doğrular.
   * Açık arazide/düz parkurda false dönerek RL yönlendirmesini nicemlemeden korur.
   */
  public markObstaclePoint(x: number, y: number, boost: number = 1.8): void {
    const [ix, iy] = this.worldToCell(x, y);
    const idx = ix * this.ny + iy;
    this.occ[idx] = Math.min(5.0, this.occ[idx] + boost);
  }

  public hasObstacleOnSegment(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    maxCheckDist: number = 1.8
  ): boolean {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const totalDist = Math.hypot(dx, dy);
    if (totalDist < 0.15) return false;
    const checkDist = Math.min(totalDist, maxCheckDist);
    const ux = dx / totalDist;
    const uy = dy / totalDist;
    for (let d = 0.18; d <= checkDist; d += 0.05) {
      const [ix, iy] = this.worldToCell(x0 + ux * d, y0 + uy * d);
      if (this.occ[ix * this.ny + iy] >= 1.2) return true;
      if (ix + 1 < this.nx && this.occ[(ix + 1) * this.ny + iy] >= 1.2) return true;
      if (ix - 1 >= 0 && this.occ[(ix - 1) * this.ny + iy] >= 1.2) return true;
      if (iy + 1 < this.ny && this.occ[ix * this.ny + iy + 1] >= 1.2) return true;
      if (iy - 1 >= 0 && this.occ[ix * this.ny + iy - 1] >= 1.2) return true;
    }
    return false;
  }
}
