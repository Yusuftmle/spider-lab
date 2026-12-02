/**
 * Sözleşme-Öncelikli Dinamik Gözlem İnşa Edici (Web ObsBuilder)
 * Python 'packages/envs/observations/builder.py' ile 1-e-1 matematiksel eşdeğerdir.
 * Asla indisleri elle çakmaz; manifest'teki obs_spec sırasını, ölçeklerini ve clip limitlerini dinamik uygular.
 */

import type { ObsTermSpec, NormalizerSpec } from '../contracts';

export interface WebRobotState {
  baseAngVel: [number, number, number];
  baseQuat: [number, number, number, number]; // [w, x, y, z]
  jointPos: Float32Array;
  jointVel: Float32Array;
}

export interface WebCommand {
  linVelX: number;
  linVelY: number;
  angVelYaw: number;
  bodyHeight?: number;
  bodyPitch?: number;
  bodyRoll?: number;
  postureMode?: number;
}

export interface WebObservationContext {
  state: WebRobotState;
  command: WebCommand;
  defaultPose: Float32Array | number[];
  lastAction: Float32Array;
  simTime: number;
  numDof: number;
  elevationGrid?: Float32Array | number[];
  elevationConfidence?: Float32Array | number[];
  jointTrackErrHist?: Float32Array | number[];
  gaitPhaseRad?: number;
  lastPhaseWarp?: number;
  tofClearances?: Float32Array | number[];
}

function safeFinite(v: number | undefined | null, fallback: number = 0.0): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

/**
 * Terim ismine göre ham durumdan vektör parçasını üretir.
 */
export function getTermVector(
  termName: string,
  ctx: WebObservationContext,
  termSpec?: ObsTermSpec
): number[] {
  if (termName === 'base_ang_vel') {
    return [ctx.state.baseAngVel[0], ctx.state.baseAngVel[1], ctx.state.baseAngVel[2]];
  } else if (termName === 'projected_gravity') {
    // Dünya yerçekimi vektörünü ([0, 0, -1]) robot gövde eksenine projekte eder
    // R(q)^T * [0, 0, -1]
    const [w, x, y, z] = ctx.state.baseQuat;
    const gx = -2.0 * (x * z - w * y);
    const gy = -2.0 * (y * z + w * x);
    const gz = -(w * w - x * x - y * y + z * z);
    return [gx, gy, gz];
  } else if (termName === 'command_vel') {
    return [ctx.command.linVelX, ctx.command.linVelY, ctx.command.angVelYaw];
  } else if (termName === 'command_pose') {
    return [
      ctx.command.bodyHeight ?? 0.0,
      ctx.command.bodyPitch ?? 0.0,
      ctx.command.bodyRoll ?? 0.0,
      ctx.command.postureMode ?? 0.0,
    ];
  } else if (termName === 'joint_pos_rel') {
    const rel: number[] = new Array(ctx.numDof);
    for (let i = 0; i < ctx.numDof; i++) {
      rel[i] = ctx.state.jointPos[i] - ctx.defaultPose[i];
    }
    return rel;
  } else if (termName === 'joint_vel') {
    const vel: number[] = new Array(ctx.numDof);
    for (let i = 0; i < ctx.numDof; i++) {
      vel[i] = ctx.state.jointVel[i];
    }
    return vel;
  } else if (termName === 'last_action') {
    const act: number[] = new Array(ctx.numDof);
    for (let i = 0; i < ctx.numDof; i++) {
      act[i] = ctx.lastAction[i] ?? 0.0;
    }
    return act;
  } else if (termName === 'gait_phase') {
    // Manifest obs_spec.real_sensor.frequency_hz frekans saati (varsayılan 1.5 Hz): Duruşta [0.0, 1.0]
    const cmdAct = Math.max(
      Math.abs(safeFinite(ctx.command.linVelX)),
      Math.abs(safeFinite(ctx.command.linVelY)),
      Math.abs(safeFinite(ctx.command.angVelYaw))
    );
    if (cmdAct < 0.03) {
      return [0.0, 1.0];
    }
    if (typeof ctx.gaitPhaseRad === 'number' && Number.isFinite(ctx.gaitPhaseRad)) {
      return [Math.sin(ctx.gaitPhaseRad), Math.cos(ctx.gaitPhaseRad)];
    }
    const rawFreq = termSpec?.real_sensor?.frequency_hz;
    const freq =
      typeof rawFreq === 'number' && Number.isFinite(rawFreq) && rawFreq > 0.0
        ? rawFreq
        : 1.5;
    const phase = 2.0 * Math.PI * freq * ctx.simTime;
    return [Math.sin(phase), Math.cos(phase)];
  } else if (termName === 'elevation_grid') {
    if (ctx.elevationGrid && ctx.elevationGrid.length === 63) {
      const out: number[] = new Array(63);
      for (let i = 0; i < 63; i++) out[i] = safeFinite(ctx.elevationGrid[i]);
      return out;
    }
    return new Array(63).fill(0.0);
  } else if (termName === 'joint_track_err_hist') {
    const expectedDim = termSpec?.dim ?? 3 * ctx.numDof;
    if (ctx.jointTrackErrHist && ctx.jointTrackErrHist.length === expectedDim) {
      const out: number[] = new Array(expectedDim);
      for (let i = 0; i < expectedDim; i++) out[i] = safeFinite(ctx.jointTrackErrHist[i]);
      return out;
    }
    return new Array(expectedDim).fill(0.0);
  } else if (termName === 'elevation_confidence') {
    const expectedDim = termSpec?.dim ?? 63;
    if (ctx.elevationConfidence && ctx.elevationConfidence.length === expectedDim) {
      const out: number[] = new Array(expectedDim);
      for (let i = 0; i < expectedDim; i++) {
        out[i] = Math.max(0.0, Math.min(1.0, safeFinite(ctx.elevationConfidence[i])));
      }
      return out;
    }
    return new Array(expectedDim).fill(0.0);
  } else if (termName === 'last_phase_warp') {
    return [Math.max(-1.0, Math.min(1.0, safeFinite(ctx.lastPhaseWarp)))];
  } else if (termName === 'tof_clearances') {
    const tc = ctx.tofClearances;
    if (tc && tc.length === 3) {
      return [
        Math.max(0.02, Math.min(1.0, safeFinite(tc[0], 1.0))),
        Math.max(0.02, Math.min(1.0, safeFinite(tc[1], 1.0))),
        Math.max(0.02, Math.min(1.0, safeFinite(tc[2], 1.0))),
      ];
    }
    return [1.0, 1.0, 1.0];
  } else {
    throw new Error(`Bilinmeyen gözlem terimi: '${termName}'`);
  }
}

/**
 * Manifestteki obs_spec listesini dinamik olarak gezer, ölçekler, kırpar ve normalize eder.
 */
export function buildObservationVector(
  obsSpec: ObsTermSpec[],
  ctx: WebObservationContext,
  normalizer?: NormalizerSpec,
  outBuf?: Float32Array
): Float32Array {
  let totalDim = 0;
  for (let s = 0; s < obsSpec.length; s++) {
    totalDim += obsSpec[s].dim;
  }

  const out = outBuf && outBuf.length === totalDim ? outBuf : new Float32Array(totalDim);
  let ptr = 0;

  const writeVal = (v: number, scale: number | null | undefined, clip: number | null | undefined): void => {
    if (!Number.isFinite(v)) {
      v = 0.0;
    }
    if (scale !== undefined && scale !== null) {
      v *= scale;
    }
    if (clip !== undefined && clip !== null) {
      v = Math.max(-clip, Math.min(clip, v));
    }
    out[ptr++] = v;
  };

  for (let s = 0; s < obsSpec.length; s++) {
    const spec = obsSpec[s];
    const termName = spec.term;
    const scale = spec.scale;
    const clip = spec.clip;

    if (termName === 'base_ang_vel') {
      if (spec.dim !== 3) throw new Error(`Terim '${termName}' dönen boyut: 3, beklenen: ${spec.dim}`);
      writeVal(ctx.state.baseAngVel[0], scale, clip);
      writeVal(ctx.state.baseAngVel[1], scale, clip);
      writeVal(ctx.state.baseAngVel[2], scale, clip);
    } else if (termName === 'projected_gravity') {
      if (spec.dim !== 3) throw new Error(`Terim '${termName}' dönen boyut: 3, beklenen: ${spec.dim}`);
      const [w, x, y, z] = ctx.state.baseQuat;
      writeVal(-2.0 * (x * z - w * y), scale, clip);
      writeVal(-2.0 * (y * z + w * x), scale, clip);
      writeVal(-(w * w - x * x - y * y + z * z), scale, clip);
    } else if (termName === 'command_vel') {
      if (spec.dim !== 3) throw new Error(`Terim '${termName}' dönen boyut: 3, beklenen: ${spec.dim}`);
      writeVal(ctx.command.linVelX, scale, clip);
      writeVal(ctx.command.linVelY, scale, clip);
      writeVal(ctx.command.angVelYaw, scale, clip);
    } else if (termName === 'command_pose') {
      if (spec.dim !== 4) throw new Error(`Terim '${termName}' dönen boyut: 4, beklenen: ${spec.dim}`);
      writeVal(ctx.command.bodyHeight ?? 0.0, scale, clip);
      writeVal(ctx.command.bodyPitch ?? 0.0, scale, clip);
      writeVal(ctx.command.bodyRoll ?? 0.0, scale, clip);
      writeVal(ctx.command.postureMode ?? 0.0, scale, clip);
    } else if (termName === 'joint_pos_rel') {
      if (ctx.numDof !== spec.dim) throw new Error(`Terim '${termName}' dönen boyut: ${ctx.numDof}, beklenen: ${spec.dim}`);
      for (let i = 0; i < ctx.numDof; i++) {
        writeVal(ctx.state.jointPos[i] - ctx.defaultPose[i], scale, clip);
      }
    } else if (termName === 'joint_vel') {
      if (ctx.numDof !== spec.dim) throw new Error(`Terim '${termName}' dönen boyut: ${ctx.numDof}, beklenen: ${spec.dim}`);
      for (let i = 0; i < ctx.numDof; i++) {
        writeVal(ctx.state.jointVel[i], scale, clip);
      }
    } else if (termName === 'last_action') {
      if (ctx.numDof !== spec.dim) throw new Error(`Terim '${termName}' dönen boyut: ${ctx.numDof}, beklenen: ${spec.dim}`);
      for (let i = 0; i < ctx.numDof; i++) {
        writeVal(ctx.lastAction[i] ?? 0.0, scale, clip);
      }
    } else if (termName === 'gait_phase') {
      if (spec.dim !== 2) throw new Error(`Terim '${termName}' dönen boyut: 2, beklenen: ${spec.dim}`);
      const cmdAct = Math.max(
        Math.abs(safeFinite(ctx.command.linVelX)),
        Math.abs(safeFinite(ctx.command.linVelY)),
        Math.abs(safeFinite(ctx.command.angVelYaw))
      );
      if (cmdAct < 0.03) {
        writeVal(0.0, scale, clip);
        writeVal(1.0, scale, clip);
      } else if (typeof ctx.gaitPhaseRad === 'number' && Number.isFinite(ctx.gaitPhaseRad)) {
        writeVal(Math.sin(ctx.gaitPhaseRad), scale, clip);
        writeVal(Math.cos(ctx.gaitPhaseRad), scale, clip);
      } else {
        const rawFreq = spec.real_sensor?.frequency_hz;
        const freq =
          typeof rawFreq === 'number' && Number.isFinite(rawFreq) && rawFreq > 0.0
            ? rawFreq
            : 1.5;
        const phase = 2.0 * Math.PI * freq * ctx.simTime;
        writeVal(Math.sin(phase), scale, clip);
        writeVal(Math.cos(phase), scale, clip);
      }
    } else if (termName === 'elevation_grid') {
      if (spec.dim !== 63) throw new Error(`Terim '${termName}' dönen boyut: 63, beklenen: ${spec.dim}`);
      const grid = ctx.elevationGrid;
      if (grid && grid.length === 63) {
        for (let i = 0; i < 63; i++) {
          writeVal(safeFinite(grid[i]), scale, clip);
        }
      } else {
        for (let i = 0; i < 63; i++) {
          writeVal(0.0, scale, clip);
        }
      }
    } else if (termName === 'joint_track_err_hist') {
      const hist = ctx.jointTrackErrHist;
      if (hist && hist.length === spec.dim) {
        for (let i = 0; i < spec.dim; i++) {
          writeVal(safeFinite(hist[i]), scale, clip);
        }
      } else {
        for (let i = 0; i < spec.dim; i++) {
          writeVal(0.0, scale, clip);
        }
      }
    } else if (termName === 'elevation_confidence') {
      if (spec.dim !== 63) throw new Error(`Terim '${termName}' dönen boyut: 63, beklenen: ${spec.dim}`);
      const conf = ctx.elevationConfidence;
      if (conf && conf.length === 63) {
        for (let i = 0; i < 63; i++) {
          writeVal(Math.max(0.0, Math.min(1.0, safeFinite(conf[i]))), scale, clip);
        }
      } else {
        for (let i = 0; i < 63; i++) {
          writeVal(0.0, scale, clip);
        }
      }
    } else if (termName === 'last_phase_warp') {
      if (spec.dim !== 1) throw new Error(`Terim '${termName}' dönen boyut: 1, beklenen: ${spec.dim}`);
      writeVal(Math.max(-1.0, Math.min(1.0, safeFinite(ctx.lastPhaseWarp))), scale, clip);
    } else if (termName === 'tof_clearances') {
      if (spec.dim !== 3) throw new Error(`Terim '${termName}' dönen boyut: 3, beklenen: ${spec.dim}`);
      const tc = ctx.tofClearances;
      writeVal(Math.max(0.02, Math.min(1.0, safeFinite(tc?.[0], 1.0))), scale, clip);
      writeVal(Math.max(0.02, Math.min(1.0, safeFinite(tc?.[1], 1.0))), scale, clip);
      writeVal(Math.max(0.02, Math.min(1.0, safeFinite(tc?.[2], 1.0))), scale, clip);
    } else {
      const vals = getTermVector(termName, ctx, spec);
      if (vals.length !== spec.dim) {
        throw new Error(`Terim '${termName}' dönen boyut: ${vals.length}, beklenen: ${spec.dim}`);
      }
      for (let i = 0; i < vals.length; i++) {
        writeVal(vals[i], scale, clip);
      }
    }
  }

  // Normalizer varsa uygula: (x - mean) / sqrt(var + eps)
  if (normalizer && normalizer.mean && normalizer.var) {
    const { mean, var: variance, eps } = normalizer;
    for (let i = 0; i < totalDim; i++) {
      const m = mean[i] ?? 0.0;
      const v = variance[i] ?? 1.0;
      let normVal = (out[i] - m) / Math.sqrt(v + eps);
      normVal = Math.max(-5.0, Math.min(5.0, normVal));
      out[i] = normVal;
    }
  }

  return out;
}
