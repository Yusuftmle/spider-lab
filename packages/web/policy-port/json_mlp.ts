/**
 * Pure TypeScript JSON-MLP Policy Runner
 * Sıfır bağımlılık: Tarayıcı ve Node.js ortamlarında tam f32 determinizmi sağlar.
 */

import { PolicyArtifact, PolicyPort, PolicyManifest } from '../contracts';

export class JsonMlpPolicyRunner implements PolicyPort {
  private manifest: PolicyManifest | null = null;
  private weights: Record<string, number[] | number[][]> = {};
  private layerWeights: { w: Float32Array[]; b: Float32Array; act: string }[] = [];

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
    this.compileNetwork();
  }

  private compileNetwork(): void {
    if (!this.manifest) return;
    this.layerWeights = [];

    const layers = this.manifest.network.layers;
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
  }

  normalizeObs(obs: Float32Array): Float32Array {
    if (!this.manifest) return obs;
    const { mean, var: variance, eps } = this.manifest.normalizer;
    const out = new Float32Array(obs.length);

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

    const normObs = this.normalizeObs(rawObs);
    const activations: Float32Array[] = [normObs];
    let current = normObs;

    for (let l = 0; l < this.layerWeights.length; l++) {
      const { w, b, act } = this.layerWeights[l];
      const outDim = b.length;
      const next = new Float32Array(outDim);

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
      activations.push(current);
    }

    // Aksiyon ölçekleme ve kırpma (action_spec)
    const actionSpec = this.manifest.action_spec;
    const action = new Float32Array(current.length);
    for (let i = 0; i < current.length; i++) {
      let a = current[i];
      if (actionSpec.clip) {
        a = Math.max(-actionSpec.clip, Math.min(actionSpec.clip, a));
      }
      action[i] = a;
    }

    return { action, activations };
  }
}
