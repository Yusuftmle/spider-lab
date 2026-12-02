/**
 * Pure TypeScript JSON-MLP Policy Runner
 * Sıfır bağımlılık: Tarayıcı ve Node.js ortamlarında tam f32 determinizmi sağlar.
 */

import type { PolicyArtifact, PolicyPort, PolicyManifest } from '../contracts';
import { buildPatchedLayerWeights, type MlpLayer, type WeightSpaceMode } from './weight_space_patch.ts';

export class JsonMlpPolicyRunner implements PolicyPort {
  private manifest: PolicyManifest | null = null;
  private weights: Record<string, number[] | number[][]> = {};
  private layerWeights: MlpLayer[] = [];
  private baseLayerWeights: MlpLayer[] | null = null;
  private normBuf: Float32Array | null = null;
  private layerOutBufs: Float32Array[] = [];
  private actionOutBuf: Float32Array | null = null;
  private activationsBuf: Float32Array[] = [];
  private wspMode: WeightSpaceMode = 'off';

  /**
   * Veri-Odaklı Weight-Space Programming (10 Hz Üst Beyin + 50 Hz Alt Uzmanlar):
   *  - 'off'     : bit-birebir orijinal MLP ağırlıklarını geri yükler
   *  - 'surgical': 10 Hz nav sapma/koridor/fren/çömelme + 50 Hz L/R simetri, wallclimb orta/arka bacak kaldırma ve ToF basamak nöronları
   *  - 'boost'   : aynı cerrahi ağırlık devrelerinin 1.45× güçlendirilmiş modu
   */
  public setWeightSpaceMode(mode: WeightSpaceMode): void {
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

    let layers: { act: string }[] = [];
    if (this.manifest.network && Array.isArray(this.manifest.network.layers)) {
      layers = this.manifest.network.layers.map((l: any) => ({ act: l.act || 'linear' }));
    } else if ((this.manifest as any).architecture && Array.isArray((this.manifest as any).architecture.layers)) {
      const arch = (this.manifest as any).architecture;
      const act = (arch.activation || 'elu').toLowerCase();
      const numLayers = arch.layers.length - 1;
      for (let i = 0; i < numLayers; i++) {
        const isOutput = i === numLayers - 1;
        layers.push({ act: isOutput ? ((arch.output_activation || 'linear').toLowerCase()) : act });
      }
    } else {
      let i = 0;
      while (this.weights[`layer_${i}_w`]) {
        layers.push({ act: this.weights[`layer_${i + 1}_w`] ? 'elu' : 'linear' });
        i++;
      }
    }

    for (let i = 0; i < layers.length; i++) {
      const layerConfig = layers[i];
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
    }

    const inDim = this.layerWeights[0]?.w[0]?.length ?? 0;
    this.normBuf = inDim > 0 ? new Float32Array(inDim) : null;
    this.layerOutBufs = this.layerWeights.map((l) => new Float32Array(l.b.length));
    const outDim =
      this.layerWeights.length > 0 ? this.layerWeights[this.layerWeights.length - 1].b.length : 0;
    this.actionOutBuf = outDim > 0 ? new Float32Array(outDim) : null;
    this.activationsBuf = new Array(this.layerWeights.length + 1);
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
    if (!this.manifest || this.layerWeights.length === 0) {
      throw new Error('Politika yüklenmedi!');
    }

    const expectedInDim = this.layerWeights[0]?.w[0]?.length ?? 0;
    if (expectedInDim > 0 && rawObs.length !== expectedInDim) {
      throw new Error(`Politika giriş boyutu uyuşmazlığı: Gelen ${rawObs.length}, Beklenen ${expectedInDim}`);
    }

    const normObs = this.normalizeObs(rawObs);
    this.activationsBuf[0] = normObs;
    let current = normObs;

    for (let l = 0; l < this.layerWeights.length; l++) {
      const { w, b, act } = this.layerWeights[l];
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

    // Aksiyon ölçekleme ve kırpma (action_spec)
    const actionSpec = this.manifest.action_spec;
    const action =
      this.actionOutBuf && this.actionOutBuf.length === current.length
        ? this.actionOutBuf
        : new Float32Array(current.length);
    for (let i = 0; i < current.length; i++) {
      let a = current[i];
      if (actionSpec && typeof actionSpec.clip === 'number') {
        a = Math.max(-actionSpec.clip, Math.min(actionSpec.clip, a));
      }
      action[i] = a;
    }

    return { action, activations: this.activationsBuf };
  }
}
