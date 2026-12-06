/**
 * Spider Robot - TypeScript Contracts & Ports
 * spec/schemas ve spec/conventions.md ile 1-e-1 eşleşir.
 */

export interface JointSpec {
  name: string;
  limit: [number, number];
  kp: number;
  kd: number;
  effort_max: number;
}

export interface ControlSpec {
  physics_dt: number;
  decimation: number;
}

export interface RobotSpec {
  name: string;
  schema_version: number;
  units: 'SI';
  frame: {
    up: '+Z' | '-Z' | '+Y' | '-Y';
    forward: '+X' | '-X' | '+Y' | '-Y' | '+Z' | '-Z';
  };
  joints: JointSpec[];
  default_pose: number[];
  feet: string[];
  control: ControlSpec;
}

export interface ObsTermSpec {
  term: string;
  dim: number;
  scale?: number;
  clip?: number;
  real_sensor?: {
    type?: string;
    frequency_hz?: number;
    [key: string]: unknown;
  };
}

export interface ActionSpec {
  type: 'pd_target_offset' | 'torque';
  scale: number;
  clip: number;
  dim: number;
}

export interface NormalizerSpec {
  mean: number[];
  var: number[];
  eps: number;
}

export interface NetworkLayerSpec {
  type: 'dense' | 'gru';
  units?: number;
  hidden_size?: number;
  gate_order?: 'rzn';
  in_dim?: number;
  out_dim?: number;
  act?: 'elu' | 'relu' | 'tanh' | 'linear' | 'identity';
}

export interface PolicyManifest {
  schema_version: number;
  robot?: string;
  robot_name?: string;
  robot_hash: string;
  kind?: 'perpetual' | 'episodic' | 'continuous';
  slot?: string;
  skill?: string;
  duration_s?: number;
  description?: string;
  obs_spec: ObsTermSpec[];
  action_spec?: ActionSpec;
  normalizer: NormalizerSpec;
  control?: ControlSpec;
  network?: {
    layers: NetworkLayerSpec[];
  };
  architecture?: {
    type?: string;
    layers: number[];
    activation?: string;
    output_activation?: string;
  };
  weights_sha256?: string;
}

export interface PolicyArtifact {
  manifest: PolicyManifest;
  weights: Record<string, number[] | number[][]>;
}

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface SimSnapshot {
  time: number;
  base_pos: [number, number, number];
  base_quat: [number, number, number, number]; // [w, x, y, z]
  joint_pos: Float32Array;
  joint_vel: Float32Array;
  feet_contact: boolean[];
}

export interface Command {
  lin_vel_x: number;
  lin_vel_y: number;
  ang_vel_yaw: number;
}

export interface FrameData {
  time: number;
  fps: number;
  snapshot: SimSnapshot;
  command: Command;
  action: Float32Array;
  activations?: Float32Array[];
}

export interface SceneSpec {
  terrain?: string;
  gravity?: [number, number, number];
}

export interface PhysicsPort {
  init(robot: RobotSpec, scene?: SceneSpec): Promise<void>;
  step(pdTargets: Float32Array): SimSnapshot;
  applyExternalForce(body: string, f: Vec3, durationMs: number): void;
  reset(seed?: number): SimSnapshot;
}

export interface PolicyPort {
  load(artifact: PolicyArtifact, expectedRobotHash?: string): void;
  act(obs: Float32Array): { action: Float32Array; activations?: Float32Array[] };
  reset?(): void;
}

export interface HudPanel {
  id: string;
  update(frame: FrameData): void;
}

export interface InputSource {
  poll(): Command;
}
