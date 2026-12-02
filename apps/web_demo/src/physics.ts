/**
 * MuJoCo WASM Physics Runtime Port
 * Python CpuReferenceBackend ile %100 PD ve kinematik eşdeğerliği sağlar.
 */

// @ts-ignore
import loadMujoco from '@mujoco/mujoco';

export interface RobotPhysicsState {
  basePos: [number, number, number];
  baseQuat: [number, number, number, number]; // [w, x, y, z]
  baseLinVel: [number, number, number];
  baseAngVel: [number, number, number];
  jointPos: Float32Array;
  jointVel: Float32Array;
  feetContact: boolean[];
}

export class MujocoWasmPhysics {
  public mujoco: any = null;
  public model: any = null;
  public data: any = null;

  public numDof: number = 8;
  public defaultPose: Float32Array = new Float32Array(8);
  public jointKps: Float32Array = new Float32Array(8);
  public jointKds: Float32Array = new Float32Array(8);
  public jointEffortMaxs: Float32Array = new Float32Array(8);
  public decimation: number = 4;
  public footGeomIds: number[] = [];
  public footNames: string[] = [];
  public jointTorques: Float32Array = new Float32Array(18);
  public legSnagTimer: Float32Array = new Float32Array(6);
  private lastValidPos: [number, number, number] = [0.0, 0.0, 0.062];
  private lastValidQuat: [number, number, number, number] = [1.0, 0.0, 0.0, 0.0];

  // Zero-allocation state cache & dirty flag for WASM contact queries
  private stateBasePos: [number, number, number] = [0, 0, 0];
  private stateBaseQuat: [number, number, number, number] = [1, 0, 0, 0];
  private stateBaseLinVel: [number, number, number] = [0, 0, 0];
  private stateBaseAngVel: [number, number, number] = [0, 0, 0];
  private stateJointPos: Float32Array = new Float32Array(18);
  private stateJointVel: Float32Array = new Float32Array(18);
  private stateFeetContact: boolean[] = [];
  private contactsDirty: boolean = true;
  private cachedState: RobotPhysicsState = {
    basePos: this.stateBasePos,
    baseQuat: this.stateBaseQuat,
    baseLinVel: this.stateBaseLinVel,
    baseAngVel: this.stateBaseAngVel,
    jointPos: this.stateJointPos,
    jointVel: this.stateJointVel,
    feetContact: this.stateFeetContact,
  };

  // Dinamik Ağır Darbe Topu (Heavy Cannonball) İndeksleri
  public heavyBallBodyId: number = -1;
  public heavyBallJointId: number = -1;
  public heavyBallQposAdr: number = -1;
  public heavyBallDofAdr: number = -1;

  private disposeModelData(): void {
    if (this.data && typeof this.data.delete === 'function') {
      try {
        this.data.delete();
      } catch {
        // ignore double-delete
      }
    }
    this.data = null;
    if (this.model && typeof this.model.delete === 'function') {
      try {
        this.model.delete();
      } catch {
        // ignore double-delete
      }
    }
    this.model = null;
  }

  public dispose(): void {
    this.disposeModelData();
    this.footGeomIds = [];
    this.footNames = [];
    this.stateFeetContact = [];
    this.contactsDirty = true;
  }

  async init(xmlContent: string, yamlText: string): Promise<void> {
    if (!this.mujoco) {
      this.mujoco = await loadMujoco();
    }
    this.disposeModelData();
    this.model = this.mujoco.MjModel.from_xml_string(xmlContent);
    this.data = new this.mujoco.MjData(this.model);

    this.numDof = this.model.nu;
    if (this.stateJointPos.length !== this.numDof) {
      this.stateJointPos = new Float32Array(this.numDof);
      this.stateJointVel = new Float32Array(this.numDof);
      this.cachedState.jointPos = this.stateJointPos;
      this.cachedState.jointVel = this.stateJointVel;
    }
    this.parseRobotYaml(yamlText);

    // Ayak geom id'lerini dinamik tespit et (_foot ile bitenler)
    this.identifyFootGeoms();
    this.identifyHeavyBall();

    this.reset();
  }

  /**
   * Modüler USAR parkuru değiştiğinde fizik modelini ve statik sınırları yeniden derler.
   */
  reloadModel(xmlContent: string, yamlText?: string): void {
    if (!this.mujoco) return;
    try {
      this.disposeModelData();
      this.model = this.mujoco.MjModel.from_xml_string(xmlContent);
      this.data = new this.mujoco.MjData(this.model);
      this.numDof = this.model.nu;
      if (this.stateJointPos.length !== this.numDof) {
        this.stateJointPos = new Float32Array(this.numDof);
        this.stateJointVel = new Float32Array(this.numDof);
        this.cachedState.jointPos = this.stateJointPos;
        this.cachedState.jointVel = this.stateJointVel;
      }
      if (yamlText) {
        this.parseRobotYaml(yamlText);
      }
      this.identifyFootGeoms();
      this.identifyHeavyBall();
      this.reset();
    } catch (e) {
      console.error('[MujocoWasmPhysics] Model yeniden derlenirken hata:', e);
    }
  }

  private parseRobotYaml(yamlText: string): void {
    this.defaultPose = new Float32Array(this.numDof);
    this.jointKps = new Float32Array(this.numDof).fill(48.0);
    this.jointKds = new Float32Array(this.numDof).fill(1.6);
    this.jointEffortMaxs = new Float32Array(this.numDof).fill(18.0);
    this.jointTorques = new Float32Array(this.numDof);
    this.legSnagTimer = new Float32Array(Math.max(1, Math.floor(this.numDof / 3)));

    // default_pose çıkar (CRLF ve LF tam uyumlu)
    const defaultPoseMatch = yamlText.match(/default_pose:\s*\r?\n((?:\s*-\s*[-0-9.]+\r?\n?)+)/);
    if (defaultPoseMatch) {
      const poses = defaultPoseMatch[1]
        .split(/\r?\n/)
        .map((line) => line.trim().replace(/^-\s*/, ''))
        .filter((line) => line.length > 0)
        .map(Number);
      if (poses.length === this.numDof) {
        this.defaultPose.set(poses);
      }
    }

    // decimation çıkar
    const decimationMatch = yamlText.match(/decimation:\s*(\d+)/);
    if (decimationMatch) {
      this.decimation = parseInt(decimationMatch[1], 10);
    }

    // Her eklemin kp, kd, effort_max değerlerini satır satır çıkar
    const jointBlocks = yamlText.split(/-\s*name:/).slice(1);
    for (let i = 0; i < Math.min(jointBlocks.length, this.numDof); i++) {
      const block = jointBlocks[i];
      const kpM = block.match(/kp:\s*([0-9.]+)/);
      const kdM = block.match(/kd:\s*([0-9.]+)/);
      const effortM = block.match(/effort_max:\s*([0-9.]+)/);

      if (kpM) this.jointKps[i] = parseFloat(kpM[1]);
      if (kdM) this.jointKds[i] = parseFloat(kdM[1]);
      if (effortM) this.jointEffortMaxs[i] = parseFloat(effortM[1]);
    }
  }

  private identifyFootGeoms(): void {
    this.footGeomIds = [];
    this.footNames = [];
    const ngeom = this.model.ngeom;

    for (let i = 0; i < ngeom; i++) {
      try {
        const name = this.mujoco.mj_id2name(this.model, 5, i); // 5 = mjOBJ_GEOM
        if (name && name.endsWith('_foot')) {
          this.footGeomIds.push(i);
          this.footNames.push(name.replace('_foot', ''));
        }
      } catch {
        // Devam
      }
    }
    this.stateFeetContact = new Array(this.footGeomIds.length).fill(false);
    this.cachedState.feetContact = this.stateFeetContact;
    this.contactsDirty = true;
  }

  public identifyHeavyBall(): void {
    if (!this.mujoco || !this.model) return;
    try {
      this.heavyBallBodyId = this.mujoco.mj_name2id(this.model, 1, 'heavy_cannonball'); // 1 = mjOBJ_BODY
      this.heavyBallJointId = this.mujoco.mj_name2id(this.model, 3, 'heavy_cannonball_joint'); // 3 = mjOBJ_JOINT
      if (this.heavyBallJointId >= 0 && this.model.jnt_qposadr && this.model.jnt_dofadr) {
        this.heavyBallQposAdr = this.model.jnt_qposadr[this.heavyBallJointId];
        this.heavyBallDofAdr = this.model.jnt_dofadr[this.heavyBallJointId];
      }
    } catch {
      this.heavyBallBodyId = -1;
      this.heavyBallJointId = -1;
      this.heavyBallQposAdr = -1;
      this.heavyBallDofAdr = -1;
    }
  }

  reset(): RobotPhysicsState {
    if (this.model?.dof_frictionloss) {
      for (let j = 0; j < this.model.dof_frictionloss.length; j++) {
        this.model.dof_frictionloss[j] = 0.0;
      }
    }
    this.mujoco.mj_resetData(this.model, this.data);
    this.isBallGrabbed = false;

    // Default pose qpos: [0..2: pos, 3..6: quat, 7..14: joints]
    this.data.qpos[0] = 0.0;
    this.data.qpos[1] = 0.0;
    // XML'deki nominal gövde spawn yüksekliğini kullan (0.16m)
    const torsoId = this.mujoco.mj_name2id(this.model, 1, 'torso'); // 1 = mjOBJ_BODY
    let spawnZ = 0.16;
    if (torsoId >= 0 && this.model.body_pos) {
      const zFromModel = this.model.body_pos[torsoId * 3 + 2];
      if (zFromModel > 0.05) spawnZ = zFromModel;
    }
    this.data.qpos[2] = spawnZ;

    // Quaternion identity [w, x, y, z] = [1, 0, 0, 0]
    this.data.qpos[3] = 1.0;
    this.data.qpos[4] = 0.0;
    this.data.qpos[5] = 0.0;
    this.data.qpos[6] = 0.0;

    for (let i = 0; i < this.numDof; i++) {
      this.data.qpos[7 + i] = this.defaultPose[i];
      this.data.qvel[6 + i] = 0.0;
    }
    this.jointTorques.fill(0);
    this.legSnagTimer.fill(0);
    this.lastValidPos = [0.0, 0.0, spawnZ];
    this.lastValidQuat = [1.0, 0.0, 0.0, 0.0];
    this.resetBamV2State();

    this.mujoco.mj_forward(this.model, this.data);
    this.contactsDirty = true;
    return this.getState();
  }

  public bamV2Mode: boolean = false;
  private bamV2PrevTargets: Float32Array | null = null;
  private bamV2LastBattCurr: number = 0.50;

  public resetBamV2State(): void {
    this.bamV2PrevTargets = null;
    this.bamV2LastBattCurr = 0.50;
  }

  /**
   * Gövdeye anlık dış kuvvet (itme/perturbation) uygular (Microduck Roboduck Standardı)
   */
  public grabActive: boolean = false;
  public grabTarget: [number, number, number] = [0, 0, 0.25];

  setGrabTarget(x: number, y: number, z: number): void {
    this.grabActive = true;
    this.grabTarget = [
      Math.max(-3.5, Math.min(3.5, x)),
      Math.max(-3.5, Math.min(3.5, y)),
      Math.max(0.08, Math.min(1.8, z)),
    ];
  }

  releaseGrab(): void {
    this.grabActive = false;
    if (this.data && this.data.qfrc_applied) {
      for (let i = 0; i < 6; i++) {
        this.data.qfrc_applied[i] = 0.0;
      }
    }
  }

  applyTorsoImpulse(fx: number, fy: number, fz: number = 0.0): void {
    if (!this.data || !this.data.qvel) return;
    // Anlık gövde lineer hız değişimi
    this.data.qvel[0] += fx;
    this.data.qvel[1] += fy;
    this.data.qvel[2] += fz;
  }

  /**
   * 3.5 kg Ağır Darbe Topunu robota doğru dinamik olarak fırlatır!
   */
  throwHeavyBall(
    robotPos: [number, number, number],
    robotYaw: number,
    direction: 'front' | 'side' | 'drop' | 'diagonal' = 'front',
    speed: number = 4.8
  ): void {
    if (this.heavyBallQposAdr < 0 || this.heavyBallDofAdr < 0 || !this.data) return;

    const [rx, ry, rz] = robotPos;
    let spawnX = rx;
    let spawnY = ry;
    let spawnZ = Math.max(0.18, rz + 0.04);
    let velX = 0;
    let velY = 0;
    let velZ = 0;

    const dist = 1.6;

    if (direction === 'front') {
      spawnX = rx + Math.cos(robotYaw) * dist;
      spawnY = ry + Math.sin(robotYaw) * dist;
      velX = -Math.cos(robotYaw) * speed;
      velY = -Math.sin(robotYaw) * speed;
      velZ = 0.35;
    } else if (direction === 'side') {
      const sideAngle = robotYaw + Math.PI / 2;
      spawnX = rx + Math.cos(sideAngle) * dist;
      spawnY = ry + Math.sin(sideAngle) * dist;
      velX = -Math.cos(sideAngle) * speed;
      velY = -Math.sin(sideAngle) * speed;
      velZ = 0.35;
    } else if (direction === 'diagonal') {
      const diagAngle = robotYaw - Math.PI / 4;
      spawnX = rx + Math.cos(diagAngle) * dist;
      spawnY = ry + Math.sin(diagAngle) * dist;
      velX = -Math.cos(diagAngle) * speed;
      velY = -Math.sin(diagAngle) * speed;
      velZ = 0.35;
    } else if (direction === 'drop') {
      spawnX = rx;
      spawnY = ry;
      spawnZ = rz + 1.25;
      velX = 0.0;
      velY = 0.0;
      velZ = -1.5;
    }

    const qadr = this.heavyBallQposAdr;
    this.data.qpos[qadr + 0] = spawnX;
    this.data.qpos[qadr + 1] = spawnY;
    this.data.qpos[qadr + 2] = spawnZ;
    this.data.qpos[qadr + 3] = 1.0;
    this.data.qpos[qadr + 4] = 0.0;
    this.data.qpos[qadr + 5] = 0.0;
    this.data.qpos[qadr + 6] = 0.0;

    const dadr = this.heavyBallDofAdr;
    this.data.qvel[dadr + 0] = velX;
    this.data.qvel[dadr + 1] = velY;
    this.data.qvel[dadr + 2] = velZ;
    this.data.qvel[dadr + 3] = 0.0;
    this.data.qvel[dadr + 4] = 0.0;
    this.data.qvel[dadr + 5] = 0.0;
  }

  public isBallGrabbed: boolean = false;
  public ballGrabTarget: [number, number, number] = [0.65, -0.45, 0.09];
  public ballGrabVelocity: [number, number, number] = [0, 0, 0];

  /**
   * Fare ile 3.5 kg Ağır Topu tutup havaya kaldırma ve canlı taşıma
   */
  public setBallGrab(x: number, y: number, z: number, vx: number = 0, vy: number = 0, vz: number = 0): void {
    if (this.heavyBallQposAdr < 0 || !this.data) return;
    this.isBallGrabbed = true;
    this.ballGrabTarget = [x, y, z];
    this.ballGrabVelocity = [vx, vy, vz];

    const qadr = this.heavyBallQposAdr;
    this.data.qpos[qadr + 0] = x;
    this.data.qpos[qadr + 1] = y;
    this.data.qpos[qadr + 2] = Math.max(0.09, z);

    const dadr = this.heavyBallDofAdr;
    if (dadr >= 0) {
      this.data.qvel[dadr + 0] = vx;
      this.data.qvel[dadr + 1] = vy;
      this.data.qvel[dadr + 2] = vz;
      this.data.qvel[dadr + 3] = 0;
      this.data.qvel[dadr + 4] = 0;
      this.data.qvel[dadr + 5] = 0;
    }
  }

  /**
   * Tutulan topu fare hareketi hızıyla fırlat / serbest bırak
   */
  public releaseBallGrab(throwVx: number = 0, throwVy: number = 0, throwVz: number = 0): void {
    this.isBallGrabbed = false;
    if (this.heavyBallDofAdr >= 0 && this.data) {
      const dadr = this.heavyBallDofAdr;
      const maxSpd = 16.0;
      const spd = Math.hypot(throwVx, throwVy, throwVz);
      const scale = spd > maxSpd ? maxSpd / spd : 1.0;
      this.data.qvel[dadr + 0] = throwVx * scale;
      this.data.qvel[dadr + 1] = throwVy * scale;
      this.data.qvel[dadr + 2] = throwVz * scale;
    }
  }

  /**
   * Robotu belirtilen konuma taşır ve hızlarını sıfırlar (Mouse Pick & Teleport)
   */
  teleport(x: number, y: number, z: number = 0.22, quat?: [number, number, number, number]): void {
    if (!this.data) return;
    if (this.model?.dof_frictionloss) {
      for (let j = 0; j < this.model.dof_frictionloss.length; j++) {
        this.model.dof_frictionloss[j] = 0.0;
      }
    }
    this.data.qpos[0] = x;
    this.data.qpos[1] = y;
    this.data.qpos[2] = z;
    this.data.qpos[3] = quat ? quat[0] : 1.0;
    this.data.qpos[4] = quat ? quat[1] : 0.0;
    this.data.qpos[5] = quat ? quat[2] : 0.0;
    this.data.qpos[6] = quat ? quat[3] : 0.0;
    this.data.qvel.fill(0);
    for (let i = 0; i < this.numDof; i++) {
      this.data.qpos[7 + i] = this.defaultPose[i];
    }
    this.lastValidPos = [x, y, z];
    this.lastValidQuat = quat ? [quat[0], quat[1], quat[2], quat[3]] : [1.0, 0.0, 0.0, 0.0];
    this.resetBamV2State();
    this.mujoco.mj_forward(this.model, this.data);
    this.contactsDirty = true;
  }

  private isStateValid(): boolean {
    if (!this.data?.qpos || !this.data?.qvel || !this.data?.xpos || !this.data?.xmat) {
      return false;
    }
    const nq = Math.min(this.data.qpos.length, 7 + this.numDof);
    for (let i = 0; i < nq; i++) {
      if (!Number.isFinite(this.data.qpos[i])) return false;
    }
    if (this.data.qpos[2] < -0.45 || this.data.qpos[2] > 3.0) {
      return false;
    }
    const nv = Math.min(this.data.qvel.length, 6 + this.numDof);
    for (let i = 0; i < nv; i++) {
      const v = this.data.qvel[i];
      if (!Number.isFinite(v) || Math.abs(v) >= 200.0) return false;
    }
    if (
      !Number.isFinite(this.data.xpos[3]) ||
      !Number.isFinite(this.data.xpos[4]) ||
      !Number.isFinite(this.data.xpos[5])
    ) {
      return false;
    }
    const xm = this.data.xmat;
    const rNorm = xm[9] * xm[9] + xm[10] * xm[10] + xm[11] * xm[11];
    return Number.isFinite(rNorm) && rNorm > 0.5;
  }

  private recoverToLastValid(): void {
    if (!this.data || !this.model || !this.mujoco) return;
    if (this.model.dof_frictionloss) {
      for (let j = 0; j < this.model.dof_frictionloss.length; j++) {
        this.model.dof_frictionloss[j] = 0.0;
      }
    }
    this.mujoco.mj_resetData(this.model, this.data);
    this.data.qpos[0] = this.lastValidPos[0];
    this.data.qpos[1] = this.lastValidPos[1];
    this.data.qpos[2] = Math.max(0.065, Math.min(0.35, this.lastValidPos[2]));
    this.data.qpos[3] = this.lastValidQuat[0];
    this.data.qpos[4] = this.lastValidQuat[1];
    this.data.qpos[5] = this.lastValidQuat[2];
    this.data.qpos[6] = this.lastValidQuat[3];
    for (let i = 0; i < this.numDof; i++) {
      this.data.qpos[7 + i] = this.defaultPose[i];
    }
    this.data.qvel.fill(0);
    if (this.data.ctrl) this.data.ctrl.fill(0);
    this.jointTorques.fill(0);
    this.resetBamV2State();
    this.mujoco.mj_forward(this.model, this.data);
    this.contactsDirty = true;
  }

  /**
   * 50 Hz Decimated Step: Tam BAM M6 Elektromekanik Motor & Dişli Kutusu Fiziği
   * (V_in, V_drop batarya çökmesi, PWM Duty saturasyonu, kt/R sargı denklemi, doğal Back-EMF ve canlı dof_frictionloss)
   */
  step(pdTargets: Float32Array): RobotPhysicsState {
    const vinNom = 12.0;
    const vinMin = 9.6;
    const vinDropGain = 0.012;
    const kt = 1.65;
    const R = 1.05;
    const ke = 0.72;
    const nomStall = (vinNom * kt) / R; // ~18.857 Nm

    const useBamV2 = this.bamV2Mode && this.numDof === 18;
    const activeTargets = (useBamV2 && this.bamV2PrevTargets) ? this.bamV2PrevTargets : pdTargets;

    if (this.isStateValid()) {
      this.lastValidPos = [this.data.qpos[0], this.data.qpos[1], this.data.qpos[2]];
      this.lastValidQuat = [this.data.qpos[3], this.data.qpos[4], this.data.qpos[5], this.data.qpos[6]];
    }

    for (let d = 0; d < this.decimation; d++) {
      // Havada elle tutulurken (Microduck Pickup Dangle) bacak motor sertliğini düşür, yerçekimiyle serbest sarksın
      const grabSoftScale = this.grabActive && this.data.qpos[2] > 0.22 ? 0.14 : 1.0;

      if (useBamV2) {
        // Opt-in WiredWhite STS3215 BAM v2 (kp*0.35, kd*0.25, kt=1.09, R=4.44, ke=1.85, Stribeck + 4% gear loss, 20ms delay)
        const vEff = Math.max(9.0, 12.0 - 0.035 * this.bamV2LastBattCurr);
        let battCurr = 0.50;

        for (let i = 0; i < this.numDof; i++) {
          const q = this.data.qpos[7 + i];
          const qvel = this.data.qvel[6 + i];
          let target = activeTargets[i];
          if (!Number.isFinite(target)) {
            target = this.defaultPose[i];
          }

          const kpFw = (this.jointKps[i] ?? 48.0) * 0.35 * grabSoftScale;
          const kdFw = (this.jointKds[i] ?? 1.6) * 0.25;
          const duty = Math.max(-1.0, Math.min(1.0, (kpFw * (target - q) - kdFw * qvel) / 2.94));
          const iArm = (duty * vEff - 1.85 * qvel) / 4.44;
          battCurr += Math.max(0.0, duty * iArm);

          const tauElec = 1.09 * iArm;
          const tauGear = 0.04 * Math.abs(tauElec);
          const vRatio = qvel / 0.15;
          const tauFric = (0.035 + 0.025 * Math.exp(-(vRatio * vRatio))) * Math.tanh(qvel / 0.08);
          const tauNet = tauElec - Math.sign(tauElec) * Math.min(Math.abs(tauElec), tauGear) - tauFric;
          const tau = Number.isFinite(tauNet) ? Math.max(-2.94, Math.min(2.94, tauNet)) : 0.0;

          this.data.ctrl[i] = tau;
          this.jointTorques[i] = tau;
        }
        this.bamV2LastBattCurr = battCurr;
      } else {
        // 1. Anlık toplam tork yükünden batarya voltaj çökmesi (BAM vin_drop_gain modeli)
        let totalLoad = 0.0;
        for (let i = 0; i < this.numDof; i++) {
          totalLoad += Math.abs(this.data.ctrl[i] ?? 0.0);
        }
        const vEff = Math.max(vinMin, vinNom - vinDropGain * totalLoad);

        for (let i = 0; i < this.numDof; i++) {
          const q = this.data.qpos[7 + i];
          const qvel = this.data.qvel[6 + i];
          let target = pdTargets[i];
          if (!Number.isFinite(target)) {
            target = this.defaultPose[i];
          }

          const kpFw = (this.jointKps[i] ?? 48.0) * grabSoftScale;
          const kdFw = (this.jointKds[i] ?? 1.6) * 0.45;
          const effortMax = this.jointEffortMaxs[i] ?? 18.0;

          // 2. Dijital Servo Firmware PWM Duty Cycle [-1.0, +1.0]
          const rawDuty = (kpFw * (target - q) - kdFw * qvel) / effortMax;
          const duty = Math.max(-1.0, Math.min(1.0, rawDuty));

          // 3. Motor Sargı Denklemi: tau = (kt / R) * (V_motor - ke * dq)
          const vMotor = duty * vEff;
          const gearScale = effortMax / nomStall;
          let tau = gearScale * (kt / R) * (vMotor - ke * qvel);
          if (!Number.isFinite(tau)) {
            tau = 0.0;
          }
          const stallLimit = gearScale * ((vEff * kt) / R);
          tau = Math.max(-stallLimit, Math.min(stallLimit, tau));
          if (this.numDof === 18) {
            tau = Math.max(-2.94, Math.min(2.94, tau));
          }
          this.data.ctrl[i] = tau;
          this.jointTorques[i] = tau;

          // 4. Canlı BAM M6 Dişli Kutusu Sürtünme Bütçesi:
          // 1:1 CAD 18-DOF politikaları dof_frictionloss = 0.0 ile eğitildiği için model parametresini bozma.
          if (this.numDof !== 18 && this.model.dof_frictionloss) {
            const vRatio = Math.abs(qvel) / 0.15;
            const stribeck = 0.035 + 0.025 * Math.exp(-(vRatio * vRatio));
            const gearMeshLoss = 0.04 * Math.abs(tau);
            const floss = stribeck + gearMeshLoss;
            if (Number.isFinite(floss)) {
              this.model.dof_frictionloss[6 + i] = Math.max(0.0, Math.min(0.12, floss));
            }
          }
        }
      }

      // Sanal El (Microduck VirtualHand / Soft Spring-Damper Grip)
      if (this.data.qfrc_applied) {
        if (this.grabActive) {
          const [gx, gy, gz] = this.grabTarget;
          const px = this.data.qpos[0];
          const py = this.data.qpos[1];
          const pz = this.data.qpos[2];
          const vx = this.data.qvel[0];
          const vy = this.data.qvel[1];
          const vz = this.data.qvel[2];

          const kSpring = 220.0;
          const kDamp = 26.0;
          const fx = Math.max(-95.0, Math.min(95.0, kSpring * (gx - px) - kDamp * vx));
          const fy = Math.max(-95.0, Math.min(95.0, kSpring * (gy - py) - kDamp * vy));
          const fz = Math.max(-95.0, Math.min(120.0, kSpring * (gz - pz) - kDamp * vz + 32.0));

          this.data.qfrc_applied[0] = fx;
          this.data.qfrc_applied[1] = fy;
          this.data.qfrc_applied[2] = fz;

          // Yumuşak el tutuşu açısal sönümleme (havada aşırı fırıldak dönmeyi önler ama doğal salınıma izin verir)
          const qw = this.data.qpos[3];
          const qx = this.data.qpos[4];
          const qy = this.data.qpos[5];
          this.data.qfrc_applied[3] = -6.0 * (qw >= 0 ? qx : -qx) - 1.4 * this.data.qvel[3];
          this.data.qfrc_applied[4] = -6.0 * (qw >= 0 ? qy : -qy) - 1.4 * this.data.qvel[4];
          this.data.qfrc_applied[5] = -1.2 * this.data.qvel[5];
        } else {
          this.data.qfrc_applied[0] = 0.0;
          this.data.qfrc_applied[1] = 0.0;
          this.data.qfrc_applied[2] = 0.0;
          this.data.qfrc_applied[3] = 0.0;
          this.data.qfrc_applied[4] = 0.0;
          this.data.qfrc_applied[5] = 0.0;
        }
      }

      // Canlı Fare ile Ağır Topu Tutup Kaldırma & Fırlatma (Kinematic Spring-Lock)
      if (this.isBallGrabbed && this.heavyBallQposAdr >= 0) {
        const qadr = this.heavyBallQposAdr;
        this.data.qpos[qadr + 0] = this.ballGrabTarget[0];
        this.data.qpos[qadr + 1] = this.ballGrabTarget[1];
        this.data.qpos[qadr + 2] = this.ballGrabTarget[2];
        const dadr = this.heavyBallDofAdr;
        if (dadr >= 0) {
          this.data.qvel[dadr + 0] = this.ballGrabVelocity[0];
          this.data.qvel[dadr + 1] = this.ballGrabVelocity[1];
          this.data.qvel[dadr + 2] = this.ballGrabVelocity[2];
        }
      }

      this.mujoco.mj_step(this.model, this.data);
      if (!this.isStateValid()) {
        console.warn('[MujocoWasmPhysics] Solver reset / NaN algılandı, son geçerli poza kurtarılıyor.');
        this.recoverToLastValid();
        break;
      }
    }

    if (useBamV2) {
      if (!this.bamV2PrevTargets || this.bamV2PrevTargets.length !== this.numDof) {
        this.bamV2PrevTargets = new Float32Array(this.numDof);
      }
      this.bamV2PrevTargets.set(pdTargets);
    }

    if (this.isStateValid()) {
      this.lastValidPos[0] = this.data.qpos[0];
      this.lastValidPos[1] = this.data.qpos[1];
      this.lastValidPos[2] = this.data.qpos[2];
      this.lastValidQuat[0] = this.data.qpos[3];
      this.lastValidQuat[1] = this.data.qpos[4];
      this.lastValidQuat[2] = this.data.qpos[5];
      this.lastValidQuat[3] = this.data.qpos[6];
    }

    this.contactsDirty = true;
    const postState = this.getState();

    // 5. 500 Hz Swing-Fazı Snag / Sıkışma Algılayıcısı (STS3215 yüksek tork + düşük hız => Unjamming tetiği)
    const dtPolicy = this.decimation * 0.005;
    const numLegs = Math.min(this.legSnagTimer.length, Math.floor(this.numDof / 3));
    for (let k = 0; k < numLegs; k++) {
      if (this.legSnagTimer[k] > 0) {
        this.legSnagTimer[k] = Math.max(0.0, this.legSnagTimer[k] - dtPolicy);
      } else {
        const inContact = postState.feetContact[k] ?? false;
        const hipIdx = k * 3 + 1;
        const kneeIdx = k * 3 + 2;
        const hipStall = Math.abs(this.jointTorques[hipIdx] ?? 0) > 4.2 && Math.abs(postState.jointVel[hipIdx] ?? 0) < 0.30;
        const kneeStall = Math.abs(this.jointTorques[kneeIdx] ?? 0) > 4.2 && Math.abs(postState.jointVel[kneeIdx] ?? 0) < 0.30;
        if (!inContact && (hipStall || kneeStall)) {
          this.legSnagTimer[k] = 0.24; // 240 ms Snag-Release (Unjamming) penceresi
        }
      }
    }

    return postState;
  }

  private refreshFootContacts(): void {
    const feet = this.stateFeetContact;
    feet.fill(false);
    const numFeet = this.footGeomIds.length;
    if (numFeet === 0 || !this.data) return;

    const ncon = this.data.ncon ?? 0;
    if (ncon <= 0) return;

    const contactVec = this.data.contact;
    if (!contactVec) return;

    if (typeof contactVec.get === 'function') {
      try {
        const vecSize = typeof contactVec.size === 'function' ? contactVec.size() : ncon;
        const maxContacts = Math.min(ncon, vecSize, 96);
        let foundCount = 0;
        for (let i = 0; i < maxContacts; i++) {
          const contact = contactVec.get(i);
          if (!contact) continue;
          let g1 = -1;
          let g2 = -1;
          try {
            g1 = contact.geom1;
            g2 = contact.geom2;
          } finally {
            if (typeof contact.delete === 'function') contact.delete();
          }
          for (let f = 0; f < numFeet; f++) {
            if (feet[f]) continue;
            const footId = this.footGeomIds[f];
            if (footId !== -1 && (g1 === footId || g2 === footId)) {
              feet[f] = true;
              foundCount++;
            }
          }
          if (foundCount >= numFeet) break;
        }
      } finally {
        if (typeof contactVec.delete === 'function') contactVec.delete();
      }
    } else {
      const maxContacts = Math.min(ncon, 96);
      let foundCount = 0;
      for (let i = 0; i < maxContacts; i++) {
        const contact = contactVec[i];
        if (!contact) continue;
        const g1 = contact.geom1;
        const g2 = contact.geom2;
        for (let f = 0; f < numFeet; f++) {
          if (feet[f]) continue;
          const footId = this.footGeomIds[f];
          if (footId !== -1 && (g1 === footId || g2 === footId)) {
            feet[f] = true;
            foundCount++;
          }
        }
        if (foundCount >= numFeet) break;
      }
    }
  }

  getState(): RobotPhysicsState {
    if (!this.data?.qpos || !this.data?.qvel) {
      return this.cachedState;
    }
    const qpos = this.data.qpos;
    const qvel = this.data.qvel;

    this.stateBasePos[0] = qpos[0];
    this.stateBasePos[1] = qpos[1];
    this.stateBasePos[2] = qpos[2];

    this.stateBaseQuat[0] = qpos[3];
    this.stateBaseQuat[1] = qpos[4];
    this.stateBaseQuat[2] = qpos[5];
    this.stateBaseQuat[3] = qpos[6];

    this.stateBaseLinVel[0] = qvel[0];
    this.stateBaseLinVel[1] = qvel[1];
    this.stateBaseLinVel[2] = qvel[2];

    this.stateBaseAngVel[0] = qvel[3];
    this.stateBaseAngVel[1] = qvel[4];
    this.stateBaseAngVel[2] = qvel[5];

    if (this.stateJointPos.length !== this.numDof) {
      this.stateJointPos = new Float32Array(this.numDof);
      this.stateJointVel = new Float32Array(this.numDof);
      this.cachedState.jointPos = this.stateJointPos;
      this.cachedState.jointVel = this.stateJointVel;
    }
    for (let i = 0; i < this.numDof; i++) {
      this.stateJointPos[i] = qpos[7 + i];
      this.stateJointVel[i] = qvel[6 + i];
    }

    if (this.contactsDirty) {
      this.refreshFootContacts();
      this.contactsDirty = false;
    }

    this.cachedState.basePos = this.stateBasePos;
    this.cachedState.baseQuat = this.stateBaseQuat;
    this.cachedState.baseLinVel = this.stateBaseLinVel;
    this.cachedState.baseAngVel = this.stateBaseAngVel;
    this.cachedState.jointPos = this.stateJointPos;
    this.cachedState.jointVel = this.stateJointVel;
    this.cachedState.feetContact = this.stateFeetContact;

    return this.cachedState;
  }
}
