/**
 * Pure TypeScript JSON-MLP Policy Runner
 * Sıfır bağımlılık: Tarayıcı ve Node.js ortamlarında tam f32 determinizmi sağlar.
 */

import type { PolicyArtifact, PolicyPort, PolicyManifest } from '../contracts';
import { buildPatchedLayerWeights, type MlpLayer, type WeightSpaceMode } from './weight_space_patch.ts';

interface CompiledDenseLayer {
  kind: 'dense';
  w: Float32Array[];
  b: Float32Array;
  act: string;
}

interface CompiledGruLayer {
  kind: 'gru';
  wIh: Float32Array[];
  wHh: Float32Array[];
  bIh: Float32Array;
  bHh: Float32Array;
  hiddenSize: number;
  inDim: number;
  hiddenState: Float32Array;
  gateIhBuf: Float32Array;
  gateHhBuf: Float32Array;
}

type CompiledLayer = CompiledDenseLayer | CompiledGruLayer;

function sigmoid(x: number): number {
  return x >= 0 ? 1.0 / (1.0 + Math.exp(-x)) : Math.exp(x) / (1.0 + Math.exp(x));
}

export class JsonMlpPolicyRunner implements PolicyPort {
  private manifest: PolicyManifest | null = null;
  private weights: Record<string, number[] | number[][]> = {};
  private compiledLayers: CompiledLayer[] = [];
  private hasGru = false;
  private layerWeights: MlpLayer[] = [];
  private baseLayerWeights: MlpLayer[] | null = null;
  private normBuf: Float32Array | null = null;
  private layerOutBufs: Float32Array[] = [];
  private actionOutBuf: Float32Array | null = null;
  private activationsBuf: Float32Array[] = [];
  private wspMode: WeightSpaceMode = 'off';
  private adapterGate: { w: Float32Array; b: number } | null = null;
  private adapterLayers: CompiledDenseLayer[] = [];
  private adapterOutBufs: Float32Array[] = [];

  public reset(): void {
    for (let l = 0; l < this.compiledLayers.length; l++) {
      const layer = this.compiledLayers[l];
      if (layer.kind === 'gru') {
        layer.hiddenState.fill(0);
      }
    }
  }

  /**
   * Veri-Odaklı Weight-Space Programming (10 Hz Üst Beyin + 50 Hz Alt Uzmanlar):
   *  - 'off'     : bit-birebir orijinal MLP ağırlıklarını geri yükler
   *  - 'surgical': 10 Hz nav sapma/koridor/fren/çömelme + 50 Hz L/R simetri, wallclimb orta/arka bacak kaldırma ve ToF basamak nöronları
   *  - 'boost'   : aynı cerrahi ağırlık devrelerinin 1.45× güçlendirilmiş modu
   */
  public setWeightSpaceMode(mode: WeightSpaceMode): void {
    if (this.hasGru) {
      this.wspMode = 'off';
      return;
    }
    this.wspMode = mode;
    if (this.layerWeights.length === 0) return;
    if (!this.baseLayerWeights) {
      this.baseLayerWeights = this.layerWeights.map((l) => ({
        w: l.w.map((r) => new Float32Array(r)),
        b: new Float32Array(l.b),
        act: l.act,
      }));
    }
    this.layerWeights = buildPatchedLayerWeights(this.baseLayerWeights, this.manifest, mode);
    this.compiledLayers = this.layerWeights.map((l) => ({
      kind: 'dense',
      w: l.w,
      b: l.b,
      act: l.act,
    }));
    this.layerOutBufs = this.layerWeights.map((l) => new Float32Array(l.b.length));
    this.activationsBuf = new Array(this.layerWeights.length + 1);
  }

  public setWeightSpacePatch(enable: boolean): void {
    this.setWeightSpaceMode(enable ? 'surgical' : 'off');
  }

  public getWeightSpaceMode(): WeightSpaceMode {
    return this.wspMode;
  }

  load(artifact: PolicyArtifact, expectedRobotHash?: string): void {
    if (!artifact.manifest || !artifact.weights) {
      throw new Error('Geçersiz politika artifact: manifest veya weights eksik.');
    }

    if (expectedRobotHash && artifact.manifest.robot_hash !== expectedRobotHash) {
      throw new Error(
        `Robot Hash Uyuşmazlığı! Artifact: ${artifact.manifest.robot_hash} !== Beklenen: ${expectedRobotHash}`
      );
    }

    this.manifest = artifact.manifest;
    this.weights = artifact.weights;
    this.baseLayerWeights = null;
    this.compileNetwork();
    if (this.wspMode !== 'off') {
      this.setWeightSpaceMode(this.wspMode);
    }
  }

  private compileNetwork(): void {
    if (!this.manifest) return;
    this.layerWeights = [];
    this.compiledLayers = [];
    this.hasGru = false;
    this.adapterGate = null;
    this.adapterLayers = [];
    this.adapterOutBufs = [];

    let layers: { type: 'dense' | 'gru'; act: string; hidden_size?: number }[] = [];
    if (this.manifest.network && Array.isArray(this.manifest.network.layers)) {
      layers = this.manifest.network.layers.map((l: any) => ({
        type: l.type === 'gru' ? 'gru' : 'dense',
        act: l.act || 'linear',
        hidden_size: l.hidden_size,
      }));
    } else if ((this.manifest as any).architecture && Array.isArray((this.manifest as any).architecture.layers)) {
      const arch = (this.manifest as any).architecture;
      const act = (arch.activation || 'elu').toLowerCase();
      const numLayers = arch.layers.length - 1;
      for (let i = 0; i < numLayers; i++) {
        const isOutput = i === numLayers - 1;
        layers.push({
          type: 'dense',
          act: isOutput ? ((arch.output_activation || 'linear').toLowerCase()) : act,
        });
      }
    } else {
      let i = 0;
      while (this.weights[`layer_${i}_w`] || this.weights[`layer_${i}_w_ih`]) {
        if (this.weights[`layer_${i}_w_ih`]) {
          layers.push({ type: 'gru', act: 'tanh' });
        } else {
          layers.push({
            type: 'dense',
            act: (this.weights[`layer_${i + 1}_w`] || this.weights[`layer_${i + 1}_w_ih`]) ? 'elu' : 'linear',
          });
        }
        i++;
      }
    }

    for (let i = 0; i < layers.length; i++) {
      const layerConfig = layers[i];
      if (layerConfig.type === 'gru') {
        this.hasGru = true;
        const wIhRaw = this.weights[`layer_${i}_w_ih`] as number[][];
        const wHhRaw = this.weights[`layer_${i}_w_hh`] as number[][];
        const bIhRaw = this.weights[`layer_${i}_b_ih`] as number[];
        const bHhRaw = this.weights[`layer_${i}_b_hh`] as number[];
        if (!wIhRaw || !wHhRaw || !bIhRaw || !bHhRaw) {
          throw new Error(`GRU katmanı ${i} için w_ih/w_hh/b_ih/b_hh verisi bulunamadı.`);
        }
        const hiddenSize = layerConfig.hidden_size ?? wHhRaw[0]?.length ?? Math.floor(bIhRaw.length / 3);
        const inDim = wIhRaw[0]?.length ?? 0;
        this.compiledLayers.push({
          kind: 'gru',
          wIh: wIhRaw.map((r) => new Float32Array(r)),
          wHh: wHhRaw.map((r) => new Float32Array(r)),
          bIh: new Float32Array(bIhRaw),
          bHh: new Float32Array(bHhRaw),
          hiddenSize,
          inDim,
          hiddenState: new Float32Array(hiddenSize),
          gateIhBuf: new Float32Array(3 * hiddenSize),
          gateHhBuf: new Float32Array(3 * hiddenSize),
        });
      } else {
        const wRaw = this.weights[`layer_${i}_w`] as number[][];
        const bRaw = this.weights[`layer_${i}_b`] as number[];

        if (!wRaw || !bRaw) {
          throw new Error(`Katman ${i} için ağırlık veya bias verisi bulunamadı.`);
        }

        const wFloat = wRaw.map((row) => new Float32Array(row));
        const bFloat = new Float32Array(bRaw);

        this.layerWeights.push({
          w: wFloat,
          b: bFloat,
          act: layerConfig.act || 'linear',
        });
        this.compiledLayers.push({
          kind: 'dense',
          w: wFloat,
          b: bFloat,
          act: layerConfig.act || 'linear',
        });
      }
    }

    const firstLayer = this.compiledLayers[0];
    const inDim = firstLayer ? (firstLayer.kind === 'gru' ? firstLayer.inDim : (firstLayer.w[0]?.length ?? 0)) : 0;
    this.normBuf = inDim > 0 ? new Float32Array(inDim) : null;
    this.layerOutBufs = this.compiledLayers.map((l) =>
      new Float32Array(l.kind === 'gru' ? l.hiddenSize : l.b.length)
    );
    const lastLayer = this.compiledLayers[this.compiledLayers.length - 1];
    const outDim = lastLayer ? (lastLayer.kind === 'gru' ? lastLayer.hiddenSize : lastLayer.b.length) : 0;
    this.actionOutBuf = outDim > 0 ? new Float32Array(outDim) : null;
    this.activationsBuf = new Array(this.compiledLayers.length + 1);

    const adapterCfg = (this.manifest.network as any)?.residual_adapter;
    if (adapterCfg && Array.isArray(adapterCfg.layers) && this.weights['adapter_gate_w']) {
      const gwRaw = this.weights['adapter_gate_w'] as number[][];
      const gbRaw = this.weights['adapter_gate_b'] as number[];
      this.adapterGate = {
        w: new Float32Array(gwRaw[0] || []),
        b: Number(gbRaw?.[0] ?? 0),
      };
      for (let i = 0; i < adapterCfg.layers.length; i++) {
        const wRaw = this.weights[`adapter_${i}_w`] as number[][];
        const bRaw = this.weights[`adapter_${i}_b`] as number[];
        if (!wRaw || !bRaw) break;
        const layerObj: CompiledDenseLayer = {
          kind: 'dense',
          w: wRaw.map((r) => new Float32Array(r)),
          b: new Float32Array(bRaw),
          act: adapterCfg.layers[i]?.act || 'linear',
        };
        this.adapterLayers.push(layerObj);
        this.adapterOutBufs.push(new Float32Array(bRaw.length));
      }
    }
  }

  normalizeObs(obs: Float32Array): Float32Array {
    if (!this.manifest) return obs;
    const normalizer = this.manifest.normalizer || (this.manifest as any).normalizer;
    if (!normalizer) return obs;

    const { mean, var: variance, eps = 1e-8 } = normalizer;
    const out =
      this.normBuf && this.normBuf.length === obs.length
        ? this.normBuf
        : new Float32Array(obs.length);

    for (let i = 0; i < obs.length; i++) {
      const m = mean[i] ?? 0.0;
      const v = variance[i] ?? 1.0;
      let val = (obs[i] - m) / Math.sqrt(v + eps);
      // Clip (-5, 5)
      val = Math.max(-5.0, Math.min(5.0, val));
      out[i] = val;
    }
    return out;
  }

  act(rawObs: Float32Array): { action: Float32Array; activations: Float32Array[] } {
    if (!this.manifest || this.compiledLayers.length === 0) {
      throw new Error('Politika yüklenmedi!');
    }

    const firstLayer = this.compiledLayers[0];
    const expectedInDim = firstLayer ? (firstLayer.kind === 'gru' ? firstLayer.inDim : (firstLayer.w[0]?.length ?? 0)) : 0;
    if (expectedInDim > 0 && rawObs.length !== expectedInDim) {
      throw new Error(`Politika giriş boyutu uyuşmazlığı: Gelen ${rawObs.length}, Beklenen ${expectedInDim}`);
    }

    const normObs = this.normalizeObs(rawObs);
    this.activationsBuf[0] = normObs;
    let current = normObs;

    for (let l = 0; l < this.compiledLayers.length; l++) {
      const layer = this.compiledLayers[l];
      if (layer.kind === 'gru') {
        const H = layer.hiddenSize;
        const next =
          this.layerOutBufs[l] && this.layerOutBufs[l].length === H
            ? this.layerOutBufs[l]
            : new Float32Array(H);
        const h = layer.hiddenState;
        const gateIh = layer.gateIhBuf;
        const gateHh = layer.gateHhBuf;
        const threeH = 3 * H;

        for (let k = 0; k < threeH; k++) {
          let sumIh = layer.bIh[k];
          const rowIh = layer.wIh[k];
          for (let j = 0; j < current.length; j++) {
            sumIh += rowIh[j] * current[j];
          }
          gateIh[k] = sumIh;

          let sumHh = layer.bHh[k];
          const rowHh = layer.wHh[k];
          for (let j = 0; j < H; j++) {
            sumHh += rowHh[j] * h[j];
          }
          gateHh[k] = sumHh;
        }

        for (let i = 0; i < H; i++) {
          const r = sigmoid(gateIh[i] + gateHh[i]);
          const z = sigmoid(gateIh[H + i] + gateHh[H + i]);
          const n = Math.tanh(gateIh[2 * H + i] + r * gateHh[2 * H + i]);
          const hNew = (1.0 - z) * n + z * h[i];
          h[i] = hNew;
          next[i] = hNew;
        }

        current = next;
        this.activationsBuf[l + 1] = current;
        continue;
      }

      const { w, b, act } = layer;
      const outDim = b.length;
      const next =
        this.layerOutBufs[l] && this.layerOutBufs[l].length === outDim
          ? this.layerOutBufs[l]
          : new Float32Array(outDim);

      // Matris çarpımı: next = w * current + b
      // w: [outDim][inDim]
      for (let i = 0; i < outDim; i++) {
        let sum = b[i];
        const row = w[i];
        for (let j = 0; j < current.length; j++) {
          sum += row[j] * current[j];
        }

        // Aktivasyon fonksiyonu
        if (act === 'elu') {
          next[i] = sum > 0 ? sum : Math.expm1(sum);
        } else if (act === 'relu') {
          next[i] = Math.max(0, sum);
        } else if (act === 'tanh') {
          next[i] = Math.tanh(sum);
        } else {
          next[i] = sum; // linear / none
        }
      }

      current = next;
      this.activationsBuf[l + 1] = current;
    }

    // Opsiyonel öğrenilmiş gated residual adapter (örn. dar geçit / squeeze adaptörü)
    let adapterResidual: Float32Array | null = null;
    let adapterGateVal = 0;
    if (this.adapterGate && this.adapterLayers.length > 0) {
      let gSum = this.adapterGate.b;
      const gw = this.adapterGate.w;
      for (let j = 0; j < normObs.length && j < gw.length; j++) {
        gSum += gw[j] * normObs[j];
      }
      adapterGateVal = sigmoid(gSum);
      let adCur = normObs;
      for (let l = 0; l < this.adapterLayers.length; l++) {
        const { w, b, act } = this.adapterLayers[l];
        const outDim = b.length;
        const next =
          this.adapterOutBufs[l] && this.adapterOutBufs[l].length === outDim
            ? this.adapterOutBufs[l]
            : new Float32Array(outDim);
        for (let i = 0; i < outDim; i++) {
          let sum = b[i];
          const row = w[i];
          for (let j = 0; j < adCur.length; j++) {
            sum += row[j] * adCur[j];
          }
          if (act === 'elu') {
            next[i] = sum > 0 ? sum : Math.expm1(sum);
          } else if (act === 'relu') {
            next[i] = Math.max(0, sum);
          } else if (act === 'tanh') {
            next[i] = Math.tanh(sum);
          } else {
            next[i] = sum;
          }
        }
        adCur = next;
      }
      adapterResidual = adCur;
    }

    // Aksiyon ölçekleme ve kırpma (action_spec)
    const actionSpec = this.manifest.action_spec;
    const action =
      this.actionOutBuf && this.actionOutBuf.length === current.length
        ? this.actionOutBuf
        : new Float32Array(current.length);
    for (let i = 0; i < current.length; i++) {
      let a = current[i] + (adapterResidual ? adapterGateVal * adapterResidual[i] : 0);
      if (actionSpec && typeof actionSpec.clip === 'number') {
        a = Math.max(-actionSpec.clip, Math.min(actionSpec.clip, a));
      }
      action[i] = a;
    }

    return { action, activations: this.activationsBuf };
  }
}
