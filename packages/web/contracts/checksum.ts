/**
 * Web Cryptographic Verification (Microduck & ADR-0001 Standard)
 * Tarayıcı Web Crypto API (crypto.subtle) kullanarak:
 * 1. robot.yaml içeriğinin SHA-256 özetini (robot_hash)
 * 2. Politika ağırlık tensörlerinin SHA-256 özetini (weights_sha256)
 * deterministik ve kriptografik olarak doğrular.
 */

import type { PolicyArtifact } from './index';

/**
 * Metin içeriğinin SHA-256 özetini döner ("sha256:<hex>").
 */
export async function computeTextSha256(text: string): Promise<string> {
  const encoder = new TextEncoder();
  const data = encoder.encode(text);
  const hashBuffer = await crypto.subtle.digest('SHA-256', data);
  const hashArray = Array.from(new Uint8Array(hashBuffer));
  const hashHex = hashArray.map((b) => b.toString(16).padStart(2, '0')).join('');
  return `sha256:${hashHex}`;
}

/**
 * Deterministik JSON sıralaması ile sözlük/nesne hash'ini döner.
 */
export async function computeDictSha256(obj: any): Promise<string> {
  const canonicalJson = JSON.stringify(sortKeysRecursively(obj));
  return computeTextSha256(canonicalJson);
}

function sortKeysRecursively(val: any): any {
  if (val === null || typeof val !== 'object') {
    return val;
  }
  if (Array.isArray(val)) {
    return val.map(sortKeysRecursively);
  }
  const sorted: Record<string, any> = {};
  const keys = Object.keys(val).sort();
  for (const k of keys) {
    sorted[k] = sortKeysRecursively(val[k]);
  }
  return sorted;
}

export interface VerificationResult {
  valid: boolean;
  robotHashValid: boolean;
  weightsHashValid: boolean;
  computedRobotHash: string;
  computedWeightsHash: string;
  expectedRobotHash: string;
  expectedWeightsHash: string;
  errors: string[];
}

/**
 * Bir politika artifact'ını robot.yaml içeriğiyle birebir doğrular (ADR-0001 Kuralı).
 */
export async function verifyPolicyIntegrity(
  artifact: PolicyArtifact,
  robotYamlContent: string
): Promise<VerificationResult> {
  const errors: string[] = [];

  const computedRobotHash = await computeTextSha256(robotYamlContent);
  const expectedRobotHash = artifact.manifest.robot_hash;
  const robotHashValid = computedRobotHash === expectedRobotHash;

  if (!robotHashValid) {
    errors.push(
      `Robot Hash Uyuşmazlığı! Manifest: ${expectedRobotHash} !== Hesaplanan: ${computedRobotHash}`
    );
  }

  const computedWeightsHash = await computeDictSha256(artifact.weights);
  const expectedWeightsHash = artifact.manifest.weights_sha256 || '';
  const weightsHashValid = expectedWeightsHash ? computedWeightsHash === expectedWeightsHash : true;

  if (!weightsHashValid) {
    errors.push(
      `Ağırlık Hash Uyuşmazlığı! Manifest: ${expectedWeightsHash} !== Hesaplanan: ${computedWeightsHash}`
    );
  }

  return {
    valid: robotHashValid && weightsHashValid,
    robotHashValid,
    weightsHashValid,
    computedRobotHash,
    computedWeightsHash,
    expectedRobotHash,
    expectedWeightsHash,
    errors,
  };
}
