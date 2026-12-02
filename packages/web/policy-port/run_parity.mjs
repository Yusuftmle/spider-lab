/**
 * Node.js Parity Test Runner
 * Python tarafindan uretilen 1000 gozlem uzerinde inference kosup sonuclari stdout'a basar.
 */

import fs from 'fs';

class JsonMlpPolicyRunner {
  constructor(manifest, weights) {
    this.manifest = manifest;
    this.weights = weights;
    this.compileNetwork();
  }

  compileNetwork() {
    this.layerWeights = [];
    const layers = this.manifest.network.layers;
    for (let i = 0; i < layers.length; i++) {
      const layerConfig = layers[i];
      const wRaw = this.weights[`layer_${i}_w`];
      const bRaw = this.weights[`layer_${i}_b`];

      const wFloat = wRaw.map((row) => new Float32Array(row));
      const bFloat = new Float32Array(bRaw);

      this.layerWeights.push({
        w: wFloat,
        b: bFloat,
        act: layerConfig.act || 'linear',
      });
    }
  }

  normalizeObs(obs) {
    const { mean, var: variance, eps = 1e-8 } = this.manifest.normalizer;
    const out = new Float32Array(obs.length);
    for (let i = 0; i < obs.length; i++) {
      const m = mean[i] ?? 0.0;
      const v = variance[i] ?? 1.0;
      let val = (obs[i] - m) / Math.sqrt(v + eps);
      val = Math.max(-5.0, Math.min(5.0, val));
      out[i] = val;
    }
    return out;
  }

  act(rawObs) {
    const normObs = this.normalizeObs(rawObs);
    let current = normObs;

    for (let l = 0; l < this.layerWeights.length; l++) {
      const { w, b, act } = this.layerWeights[l];
      const outDim = b.length;
      const next = new Float32Array(outDim);

      for (let i = 0; i < outDim; i++) {
        let sum = b[i];
        const row = w[i];
        for (let j = 0; j < current.length; j++) {
          sum += row[j] * current[j];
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
      current = next;
    }

    const actionSpec = this.manifest.action_spec;
    const action = new Float32Array(current.length);
    for (let i = 0; i < current.length; i++) {
      let a = current[i];
      if (actionSpec.clip) {
        a = Math.max(-actionSpec.clip, Math.min(actionSpec.clip, a));
      }
      action[i] = a;
    }

    return action;
  }
}

// Argüman kontrolü
const dataPath = process.argv[2];
if (!dataPath) {
  console.error("Lutfen JSON veri dosya yolunu belirtin.");
  process.exit(1);
}

const inputData = JSON.parse(fs.readFileSync(dataPath, 'utf-8'));
const runner = new JsonMlpPolicyRunner(inputData.artifact.manifest, inputData.artifact.weights);

const results = [];
for (const obs of inputData.observations) {
  const act = runner.act(new Float32Array(obs));
  results.push(Array.from(act));
}

// JSON olarak ciktila
process.stdout.write(JSON.stringify({ actions: results }));
