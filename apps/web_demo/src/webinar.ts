import gsap from 'gsap';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { JsonMlpPolicyRunner } from '../../../packages/web/policy-port/json_mlp';
import { ToFSensorFilter } from './sensor_filter';

type RealPolicySlot = 'walk' | 'climb' | 'prowl' | 'threat' | 'righting';

interface RealMujocoRolloutMode {
  id: string;
  label: string;
  stats: Record<string, number>;
  stepBoxes: Array<Array<[number, number, number, number, number]>> | null;
  envSpeeds: Array<[number, number]>;
  frames: number[][];
}

interface RealMujocoRolloutDataset {
  hz: number;
  numEnvs: number;
  numFrames: number;
  stride: number;
  modes: RealMujocoRolloutMode[];
}

interface RealCadCloneInstance {
  root: THREE.Group;
  pad: THREE.Mesh;
  padMat: THREE.MeshBasicMaterial;
  resetRing: THREE.Mesh;
  resetRingMat: THREE.MeshBasicMaterial;
  stepGroup: THREE.Group;
  yawPivots: THREE.Group[];
  hipPivots: THREE.Group[];
  kneePivots: THREE.Group[];
  baseYaws: number[];
  padMjX: number;
  padMjY: number;
  resetFlash: number;
  lastStatus: number;
  drPropGroup?: THREE.Group;
  pushArrow?: THREE.Group;
  origRootY?: number;
}

type CadLayerKey = 'base' | 'electronics' | 'servos' | 'legs' | 'top';
type LegSegmentKey = 'coxa' | 'femur' | 'tibia' | 'none';

interface CadPartRecord {
  mesh: THREE.Mesh;
  name: string;
  layer: CadLayerKey;
  subRank: number;
  legIdx: number; // 0..5 for L1, R1, L2, R2, L3, R3; -1 for non-leg
  legSegment: LegSegmentKey;
  isStaticWireHarness: boolean;
  isVisorGroup: boolean;
  basePos: THREE.Vector3; // in root local (mm)
  explodedPos: THREE.Vector3; // in root local (mm)
  origMaterial: THREE.Material | THREE.Material[];
}

interface LegPivotSpec {
  name: string;
  yawOriginMm: THREE.Vector3;
  hipOriginMm: THREE.Vector3;
  kneeOriginMm: THREE.Vector3;
  footTipRestMm: THREE.Vector3;
  baseYawRad: number;
  pitchAxisLocal: THREE.Vector3;
  sideSign: number;
}

interface SkeletonLegLines {
  coxaLine: THREE.Line;
  femurLine: THREE.Line;
  tibiaLine: THREE.Line;
  joints: THREE.Mesh[];
}

interface PinDef {
  worldPos: THREE.Vector3;
  text: string;
  colorClass: '' | 'orange' | 'green' | 'rose';
}

interface BeatSpec {
  chapterIdx: number;
  kicker: string;
  title: string;
  scriptHtml: string;
  speakerNotes: string;
  stageMode: 'multiplayer' | '3d' | 'ww-video' | 'live-sim';
  camPos?: [number, number, number];
  camTarget?: [number, number, number];
  badgeText: string;
  dockKicker?: string;
  dockPrompt?: string;
  dockCode?: string;
  showScope?: boolean;
}

const IDE_FILES: string[][] = [
  [
    '<span style="color:#71717a;"># cad/config.py — Architect Constraints (1:1 Datasheet)</span>',
    '<span style="color:#c084fc;">@dataclass</span>(frozen=<span style="color:#fb923c;">True</span>)',
    '<span style="color:#c084fc;">class</span> <span style="color:#7dd3fc;">ServoSpec</span>:',
    '    model: str = <span style="color:#86efac;">"Feetech STS3215 @ 12V"</span>',
    '    body_mm: tuple = (<span style="color:#fb923c;">45.4</span>, <span style="color:#fb923c;">24.8</span>, <span style="color:#fb923c;">39.6</span>)',
    '    stall_torque_nm: float = <span style="color:#fb923c;">2.94</span>  <span style="color:#71717a;"># Hard safety cap</span>',
    '    mass_g: float = <span style="color:#fb923c;">55.0</span>',
    '',
    '<span style="color:#c084fc;">class</span> <span style="color:#7dd3fc;">HexapodCadConfig</span>:',
    '    bay_mm = (<span style="color:#fb923c;">98.0</span>, <span style="color:#fb923c;">54.0</span>)  <span style="color:#71717a;"># 3S LiPo + ESP32-S3</span>',
    '    chassis_mm = (<span style="color:#fb923c;">180.0</span>, <span style="color:#fb923c;">128.0</span>)',
    '    links_mm = (<span style="color:#fb923c;">54.0</span>, <span style="color:#fb923c;">70.0</span>, <span style="color:#fb923c;">92.0</span>)  <span style="color:#71717a;"># Coxa, Femur, Tibia</span>',
  ],
  [
    '<span style="color:#71717a;">// wiredwhite/bamv2_1930g.json — Powertrain Verification</span>',
    '{',
    '  <span style="color:#7dd3fc;">"servos_18x_g"</span>: <span style="color:#fb923c;">990</span>,   <span style="color:#71717a;">// 18 x 55g STS3215 (R=4.44Ω, kt=1.09)</span>',
    '  <span style="color:#7dd3fc;">"battery_3s_lipo_g"</span>: <span style="color:#fb923c;">135</span>,',
    '  <span style="color:#7dd3fc;">"esp32_waveshare_ubec_g"</span>: <span style="color:#fb923c;">115</span>,',
    '  <span style="color:#7dd3fc;">"petg_and_tpu_frame_g"</span>: <span style="color:#fb923c;">687</span>,',
    '  <span style="color:#7dd3fc;">"total_mass_kg"</span>: <span style="color:#34d399;">1.93</span>,',
    '  <span style="color:#7dd3fc;">"bam_v2"</span>: <span style="color:#86efac;">"Stribeck + 20-40ms Bus Delay + 5V Isolated UBEC"</span>',
    '}',
  ],
  [
    '<span style="color:#71717a;"># train_hexapod_parkour_sim2real_bamv2.py — CUDA PPO + SHA-256 Gate</span>',
    '<span style="color:#c084fc;">def</span> <span style="color:#7dd3fc;">compute_reward</span>(state, torque):',
    '    r_vel = <span style="color:#fb923c;">2.4</span> * state.vx_match + <span style="color:#fb923c;">0.8</span> * state.smooth_tripod',
    '    p_soft = -<span style="color:#fb7185;">1.5</span> * np.maximum(<span style="color:#fb923c;">0</span>, abs(torque) - <span style="color:#fb923c;">2.40</span>)',
    '    <span style="color:#c084fc;">return</span> r_vel + p_soft  <span style="color:#71717a;"># + Mirror symmetry loss</span>',
    '',
    '<span style="color:#71717a;"># Export BAM v2 Lower (250D/132D) + Upper Nav (96D->6D)</span>',
    'export_json_mlp(policy, <span style="color:#86efac;">"policy_walk_bamv2_test.json"</span>)',
    'verify_sha256_contract(<span style="color:#86efac;">"model_cad_compact.xml"</span>)  <span style="color:#34d399;"># PASS</span>',
  ],
  [
    '<span style="color:#71717a;">// apps/web_demo/src/physics.ts — Browser WASM Runtime</span>',
    '<span style="color:#c084fc;">const</span> model = mujoco.MjModel.<span style="color:#7dd3fc;">from_xml_string</span>(cadXml);',
    '<span style="color:#c084fc;">const</span> navCmd = upperNav.<span style="color:#7dd3fc;">forward</span>(obs96); <span style="color:#71717a;">// 10 Hz + 6× ToF</span>',
    '',
    '<span style="color:#71717a;">// 50 Hz BAM v2 RL + 200 Hz Stribeck & 20-40ms Bus Delay</span>',
    '<span style="color:#c084fc;">function</span> <span style="color:#7dd3fc;">stepSim</span>(dt: number) {',
    '  <span style="color:#c084fc;">const</span> tof = tofFilter.<span style="color:#7dd3fc;">filter</span>(raw6xToF, jointPos); <span style="color:#71717a;">// Med3 + FK</span>',
    '  <span style="color:#c084fc;">const</span> targets18 = activeBamV2.<span style="color:#7dd3fc;">forward</span>(obs132, navCmd);',
    '  <span style="color:#7dd3fc;">stepBamV2_200Hz</span>(model, data, targets18, <span style="color:#fb923c;">2.94</span>);',
    '}',
  ],
  [
    '<span style="color:#71717a;">// packages/web/contracts/index.ts — Python ↔ TypeScript Parity Contract</span>',
    '<span style="color:#c084fc;">export interface</span> <span style="color:#7dd3fc;">PolicyManifest</span> {',
    '  robot_hash: <span style="color:#86efac;">string</span>;        <span style="color:#71717a;">// SHA-256 of CAD + MuJoCo XML</span>',
    '  obs_spec: <span style="color:#7dd3fc;">ObsTermSpec[]</span>;   <span style="color:#71717a;">// Exact order &amp; dims (96D / 250D / 132D)</span>',
    '  normalizer: { mean: <span style="color:#86efac;">number[]</span>; var: <span style="color:#86efac;">number[]</span> }; <span style="color:#71717a;">// Training RMS stats</span>',
    '  action_spec: { scale: <span style="color:#fb923c;">number</span>; clip: <span style="color:#fb923c;">number</span> };   <span style="color:#71717a;">// 0.75 / 1.65 / 3.30</span>',
    '}',
    '',
    '<span style="color:#71717a;">// Verified by automated parity tests: builder.py === builder.ts ✓</span>',
    '<span style="color:#34d399;">// node --test terrain_obs_parity.test.mjs sensor_filter.test.mjs</span>',
  ],
];

const WW_VIDEO_CHAPTERS: Array<{ id: number; label: string; timeSec: number }> = [
  { id: 0, label: '01 · Prompt (Antigravity)', timeSec: 0.0 },
  { id: 1, label: '02 · WiredWhite Solver', timeSec: 8.3 },
  { id: 2, label: '03 · Agent Builds BAM', timeSec: 26.1 },
  { id: 3, label: '04 · Live Calculator', timeSec: 35.0 },
];

const LEG_NAMES = ['L1', 'R1', 'L2', 'R2', 'L3', 'R3'] as const;

// Exact millimeter pivot geometry verified from trimesh bolt centers in hexapod_compact_assembly.glb:
// L1 Yaw center: (64.0, 46.5, 58.71)
// L1 Hip bolt midpoint: (113.335, 68.465, 58.71) -> coxa_len = 54.0 mm at z = 58.71 mm (0.00 mm hipUp!)
// L1 Knee bolt midpoint: (167.565, 92.610, 95.804) -> femur_len = 70.0 mm pitched +32.0 deg
// L1 TPU Foot center: (198.40, 106.17, 12.60) -> tibia_len = 92.0 mm pitched -100.0 deg relative to femur
const LEG_PIVOT_SPECS: LegPivotSpec[] = [
  { name: 'L1', yawOriginMm: new THREE.Vector3(64.0, 46.5, 58.71), baseYawRad: (24 * Math.PI) / 180, sideSign: 1 },
  { name: 'R1', yawOriginMm: new THREE.Vector3(64.0, -46.5, 58.71), baseYawRad: (-24 * Math.PI) / 180, sideSign: -1 },
  { name: 'L2', yawOriginMm: new THREE.Vector3(0.0, 49.0, 58.71), baseYawRad: (90 * Math.PI) / 180, sideSign: 1 },
  { name: 'R2', yawOriginMm: new THREE.Vector3(0.0, -49.0, 58.71), baseYawRad: (-90 * Math.PI) / 180, sideSign: -1 },
  { name: 'L3', yawOriginMm: new THREE.Vector3(-64.0, 46.5, 58.71), baseYawRad: (156 * Math.PI) / 180, sideSign: 1 },
  { name: 'R3', yawOriginMm: new THREE.Vector3(-64.0, -46.5, 58.71), baseYawRad: (-156 * Math.PI) / 180, sideSign: -1 },
].map((raw) => {
  const c = Math.cos(raw.baseYawRad);
  const s = Math.sin(raw.baseYawRad);
  const hipOriginMm = new THREE.Vector3(
    raw.yawOriginMm.x + 54.0 * c,
    raw.yawOriginMm.y + 54.0 * s,
    58.71
  );
  const hipPitch0 = (32.0 * Math.PI) / 180;
  const kneeOriginMm = new THREE.Vector3(
    hipOriginMm.x + 70.0 * Math.cos(hipPitch0) * c,
    hipOriginMm.y + 70.0 * Math.cos(hipPitch0) * s,
    58.71 + 70.0 * Math.sin(hipPitch0)
  );
  const totalPitch0 = ((32.0 - 100.0) * Math.PI) / 180;
  const footTipRestMm = new THREE.Vector3(
    kneeOriginMm.x + 92.0 * Math.cos(totalPitch0) * c,
    kneeOriginMm.y + 92.0 * Math.cos(totalPitch0) * s,
    kneeOriginMm.z + 92.0 * Math.sin(totalPitch0)
  );
  const pitchAxisLocal = new THREE.Vector3(s, -c, 0).normalize();
  return {
    ...raw,
    hipOriginMm,
    kneeOriginMm,
    footTipRestMm,
    pitchAxisLocal,
  };
});

const BEATS: BeatSpec[] = [
  // CHAPTER 1: TOOLS & SETUP FROM ZERO (Beat 0, 1, 2)
  {
    chapterIdx: 0,
    kicker: '01 / AGENT ORCHESTRATION & STACK',
    title: 'Building a Hexapod From an Empty Folder',
    scriptHtml:
      'Pipeline overview: <span class="hl-cyan">Python CAD</span> → <span class="hl-orange">WiredWhite Sizing</span> → <span class="hl-cyan">MuJoCo RL</span> → <span class="hl-green">Browser WASM</span>.',
    speakerNotes:
      "Hi everyone, I'm Yusuf Temel, a software developer working on interactive 3D simulations, and applied AI/RL pipelines. Today I'll walk you through how I built this 18-DOF hexapod simulation workflow and the engineering guardrails behind it.\n\nMy goal today is not to show you magic prompts. Instead, I want to share the core engineering logic, where we struggled, and how we turned critical engineering constraints into hard guardrails in code, manifests, and tests.\n\nIn this workflow, I lock the physical limits first and guide the AI assistant across four connected parts step by step: Python CAD, motor and battery sizing, MuJoCo reinforcement learning, and the browser simulator.\n\nTo keep changes across files from breaking each other, every trained policy carries a manifest contract with its sensor order, normalization stats, action scale, and a SHA-256 hash. Automated Python-to-TypeScript parity tests also check that the browser runs the exact same math as training.\n\nNow let us look at how we start on day one.",
    stageMode: 'multiplayer',
    badgeText: 'MULTI-AGENT PIPELINE · 4 MODULES',
  },
  {
    chapterIdx: 0,
    kicker: '01 / ZERO-HARDWARE STACK',
    title: 'Step 0: Start With a Simple Skeleton (Not CAD!)',
    scriptHtml:
      'Day 1 rule: lock the <span class="hl-cyan">wireframe skeleton</span> and <span class="hl-orange">lever lengths</span> before drawing any 3D plastic parts.',
    speakerNotes:
      "On day one, we do not draw any 3D-printed parts. We start with a simple wireframe skeleton on a grid.\n\nThe reason is simple: plastic brackets depend on servo size, and servo size depends on leg length. If you design 3D parts too early and find out the motors are too weak, you have to throw the CAD away.\n\nWhen guiding the AI agent here, we tell it to lock the stick lengths and joint axes first, and forbid any 3D meshes until the physics pass. Next, we need to pick the right learning algorithm for this skeleton.",
    stageMode: '3d',
    camPos: [0.42, 0.28, 0.44],
    camTarget: [0, 0.01, 0],
    badgeText: 'DAY 1 BLUEPRINT · WIREFRAME SKELETON',
    dockKicker: 'CORE TOOLCHAIN',
    dockPrompt: 'build123d + Trimesh + VTK (CAD)  →  WiredWhite BAM (Motors)  →  MuJoCo OpenMP + CUDA PPO (RL)  →  Three.js + WASM',
    dockCode: 'Rule #1: Lock the skeleton math → Verify motor torque in WiredWhite → Only then generate 3D CAD.',
  },
  {
    chapterIdx: 0,
    kicker: '01 / RL ALGORITHM CHOICE',
    title: 'Why PPO Instead of SAC or TD3?',
    scriptHtml:
      '<span class="hl-green">PPO</span> trains hundreds of parallel robots in minutes; <span class="hl-rose">SAC/TD3</span> bottlenecks on a heavy replay buffer.',
    speakerNotes:
      "For training, we picked PPO instead of SAC or TD3.\n\nSAC works well when you have one slow real robot and every step is costly. In simulation, we can run hundreds of robots at the same time, so PPO converges in minutes without a huge replay buffer, and adding left-right symmetry takes one line of code.\n\nWe also use an asymmetric critic that sees ground-truth contacts during training while the actor only uses real sensor inputs, plus simple penalties so the robot does not drag its feet. Next, let us see why we chose MuJoCo as the physics engine.",
    stageMode: '3d',
    camPos: [0.05, 0.92, 1.48],
    camTarget: [0.0, 0.04, 0.0],
    badgeText: 'PPO (PARALLEL) VS SAC/TD3 (REPLAY BUFFER)',
    dockKicker: 'WHY PPO OVER SAC/TD3?',
    dockPrompt: '512 parallel envs make on-policy data free → PPO converges fast with asymmetric critic & zero lazy shortcuts.',
    dockCode: 'Press [Space] next to see why we picked MuJoCo over Gazebo/Isaac.',
  },
  {
    chapterIdx: 0,
    kicker: '01 / PHYSICS ENGINE CHOICE',
    title: 'Why MuJoCo Instead of Gazebo or Isaac?',
    scriptHtml:
      '<span class="hl-green">MuJoCo</span> runs the exact same C physics core in Python training and <span class="hl-cyan">Browser WASM</span>—zero ROS/Docker install.',
    speakerNotes:
      "Why did we choose MuJoCo instead of Gazebo or Isaac?\n\nThere are two practical reasons: training speed and browser parity. MuJoCo has a fast C physics core for training, and that same core compiles directly to WebAssembly.\n\nBecause of this, anyone can open one link in a browser and test the real physics live with zero installation and no GPU server, instead of just trusting a short video. Next, here are the tools that actually build the 3D model.",
    stageMode: '3d',
    camPos: [0.15, 0.64, 1.05],
    camTarget: [0.0, 0.04, 0.0],
    badgeText: 'MUJOCO (1:1 WASM BRIDGE) VS GAZEBO / ISAAC',
    dockKicker: 'WHY MUJOCO?',
    dockPrompt: 'Python Training + Browser WASM share the exact same MuJoCo C engine (1:1 Sim-to-Web parity).',
    dockCode: 'Press [Space] next to see our Python CAD & Mesh library pipeline.',
  },
  {
    chapterIdx: 0,
    kicker: '01 / CAD & MESH TOOLCHAIN',
    title: 'Why build123d + Trimesh + VTK + MuJoCo Rollout?',
    scriptHtml:
      '<span class="hl-cyan">build123d</span> builds printable parts, <span class="hl-orange">Trimesh</span> checks inertia &amp; GLB, <span class="hl-green">VTK + C++ MuJoCo</span> smooth normals and simulate hundreds of robots in parallel.',
    speakerNotes:
      "Here is the toolchain behind the 3D robot.\n\nInstead of clicking shapes by hand in a GUI, we write parametric Python code with build123d. Then Trimesh checks that every mesh is closed and computes inertia, VTK smooths the surface normals, and MuJoCo with CUDA runs hundreds of parallel simulations.\n\nBecause everything comes from code, one script controls the whole robot. Now let us look at the body shape and walking pattern.",
    stageMode: '3d',
    camPos: [0.44, 0.34, 0.56],
    camTarget: [0.0, 0.02, 0.0],
    badgeText: 'BUILD123D → TRIMESH → VTK → MUJOCO',
    dockKicker: 'PYTHON CAD & MESH STACK',
    dockPrompt: 'build123d (Parametric CAD) → Trimesh (Inertia & GLB) → VTK (Normals) → C++ MuJoCo (Parallel Envs)',
    dockCode: 'One script updates every printable STL and physics shape in seconds.',
  },

  // CHAPTER 2: SHAPING THE BODY & 3-DOF KINEMATICS (Beat 3, 4, 5)
  {
    chapterIdx: 1,
    kicker: '02 / BODY & KINEMATICS',
    title: 'Why a Hexagonal Body & Tripod Gait?',
    scriptHtml:
      'Pizza-box footprint, under <span class="hl-green">2 kg</span>. Asymmetric <span class="hl-cyan">hexagon body</span> prevents leg collisions during a <span class="hl-green">3-leg tripod gait</span>.',
    speakerNotes:
      "To picture the size, the robot is roughly as wide as a large pizza box when standing, and it weighs under two kilos.\n\nWe made the center body a hexagon so neighboring legs have enough space and do not collide. For walking, we use a tripod gait: three legs stay on the floor in a stable triangle while the other three swing forward.\n\nThis keeps the robot balanced at all times while moving twice as fast as a single-leg wave gait. Next, let us zoom into one leg.",
    stageMode: '3d',
    camPos: [0.20, 0.62, 0.20],
    camTarget: [0, 0, 0],
    badgeText: 'REAL SCALE: PIZZA BOX SIZE · 1.93 KG',
    dockKicker: 'SCALE & TRIPOD GAIT CHOICE',
    dockPrompt: 'Span: ~40×40 cm (Large Pizza Box)  |  Weight: 1.93 kg (Under 2 kg)  |  3-leg Tripod Gait',
    dockCode: 'Tripod Gait keeps 3 feet on the floor in a stable triangle while moving twice as fast as a Wave gait.',
  },
  {
    chapterIdx: 1,
    kicker: '02 / BODY & KINEMATICS',
    title: 'One Leg: 3 Joints & Lever Arm Trade-off',
    scriptHtml:
      'Each leg has <span class="hl-cyan">3 joints</span>: Coxa (yaw), Femur (lift), Tibia (reach). Longer links climb higher but multiply <span class="hl-orange">hip torque</span>.',
    speakerNotes:
      "Each leg has three joints, which means three motors: the Coxa swings forward and back, the Femur lifts the body, and the Tibia reaches down to the floor.\n\nThree motors per leg is the minimum for rough ground. That third knee joint lets the foot land straight down without dragging across rocks, and lets the robot tuck its legs in for narrow tunnels.\n\nThere is a trade-off here: if you make the legs too long, the lever arm multiplies the torque on the hip motor. Now let us see how we compute those three angles.",
    stageMode: '3d',
    camPos: [0.34, 0.17, -0.32],
    camTarget: [0.08, 0.0, -0.05],
    badgeText: 'ISOLATED LEG · LEVER ARM TRADE-OFF',
    dockKicker: 'REACH VS. TORQUE',
    dockPrompt: 'Short Coxa clears the body; Femur + Tibia reach balance step climbing against servo limits.',
    dockCode: 'Drag the 3 sliders on the left to move Coxa, Femur, and Tibia live.',
  },
  {
    chapterIdx: 1,
    kicker: '02 / BODY & KINEMATICS',
    title: 'Why Analytic IK Instead of Iterative Jacobian IK?',
    scriptHtml:
      'Closed-form <span class="hl-green">trigonometry</span> solves foot targets in <span class="hl-cyan">zero loops</span>—deterministic and free of Jacobian singularities.',
    speakerNotes:
      "When we know where the foot should go, we need the three motor angles. Instead of an iterative Jacobian solver that loops and can jitter near limits, we use closed-form analytic inverse kinematics.\n\nWith simple trigonometry, atan2 gives the hip angle and the Law of Cosines solves the knee triangle in one step.\n\nLater, our RL policy outputs joint angles directly. Still, Analytic IK is essential at the start: it lets us test leg lengths, collisions, and motor strength in seconds before training, and gives us an exact calibration mode. Next, we test those motors against real power limits.",
    stageMode: '3d',
    camPos: [0.32, 0.15, -0.34],
    camTarget: [0.09, -0.01, -0.06],
    badgeText: 'ANALYTIC IK VS JACOBIAN IK',
    dockKicker: 'WHY CLOSED-FORM IK WINS',
    dockPrompt: 'Iterative Jacobian IK can stall near singularities. Law of Cosines is instant and deterministic.',
    dockCode: 'yaw = atan2(y, x);  cosKnee = (L1² + L2² - d²) / (2·L1·L2);',
  },

  // CHAPTER 3: WIREDWHITE POWERTRAIN & BAM ENGINE (Beat 8, 9)
  {
    chapterIdx: 2,
    kicker: '03 / WIREDWHITE POWERTRAIN & BAM',
    title: 'WiredWhite Sizing → BAM v2 Motor Physics → Visual Check',
    scriptHtml:
      'One seamless film: <span class="hl-cyan">Antigravity Prompt</span> → <span class="hl-orange">WiredWhite</span> → <span class="hl-cyan">BAM v2 (Stribeck + Delay)</span> → <span class="hl-green">1:1 Check</span>.',
    speakerNotes:
      "In this video, we send our hexapod specs to the WiredWhite calculator to check motor torque, current draw, and battery voltage drop. We test this with our deterministic Analytic IK gait because an untrained RL robot jumps randomly and cannot give clean power measurements.\n\nStandard simulators treat motors as ideal, with zero friction and zero delay. To keep the simulation realistic, we do not let it assume ideal motors: we lock the exact WiredWhite limits for gear friction, battery voltage sag, and 20 to 40 milliseconds of serial bus delay directly into MuJoCo.\n\nThis gives us a realistic Sim-to-Sim check before building hardware. Next, let us see what happens if the robot gets too heavy.",
    stageMode: 'ww-video',
    badgeText: 'WIREDWHITE POWERTRAIN & BAM v2 ENGINE',
  },
  {
    chapterIdx: 2,
    kicker: '03 / WIREDWHITE POWERTRAIN & BAM v2',
    title: 'Why We Stay Under 2 kg',
    scriptHtml:
      '<span class="hl-rose">Pi 5 → fan, bigger frame, bigger battery</span>. Fine on a table, but on <span class="hl-rose">stairs</span> 1–2 legs carry it while voltage drops. <span class="hl-green">ESP32-S3 + isolated 5V</span> keeps the margin.',
    speakerNotes:
      "Staying under two kilos is critical. A heavier computer like a Raspberry Pi 5 adds its own weight, and it also forces a bigger frame, an active fan, and a heavier battery.\n\nA heavy robot can still stand on a flat table. The problem shows up during movement: on stairs or hard landings, weight shifts onto one or two legs right as battery voltage drops, so torque margin disappears and motors overheat.\n\nBy using a light ESP32-S3 on an isolated 5V power rail, we keep plenty of safety margin.\n\nWe did not stop at the calculator. We put these WiredWhite numbers into our BAM motor model, so during RL training the simulated motors have the same torque limit, voltage sag, and delay. On top of that, the reward has a torque budget penalty. When the policy pushes a motor too hard, it loses reward. So the RL brain learns to walk with less motor effort, not only to walk. To guide the agent here, we told it: use the measured WiredWhite values as hard limits, do not tune them to make training easier. Next, let us open up the CAD design.",
    stageMode: '3d',
    camPos: [0.44, 0.20, 0.46],
    camTarget: [0, -0.01, 0],
    badgeText: 'WEIGHT VS TORQUE MARGIN',
    dockKicker: 'WHERE IT BREAKS',
    dockPrompt: 'Flat table: OK. Stairs or hard landing: weight shifts to 1–2 legs + battery sags → torque margin gone, motors overheat.',
    dockCode: 'Fix: light ESP32-S3 on an isolated 5V rail → 1.93 kg, no fan, safe margin.',
    showScope: true,
  },

  // CHAPTER 4: PARAMETRIC CAD & MUJOCO BRIDGE (Beat 10, 11, 12, 13)
  {
    chapterIdx: 3,
    kicker: '04 / PARAMETRIC CAD & MUJOCO',
    title: 'Code-First Parametric CAD: Real STEP Internals & Wiring',
    scriptHtml:
      'Open the hood → <span class="hl-cyan">ESP32-S3 pins</span>, <span class="hl-orange">Waveshare STEP</span>, <span class="hl-green">3S LiPo XT60</span>, and routed <span class="hl-cyan">cable channels</span>.',
    speakerNotes:
      "Instead of drawing by hand, we give the AI agent our real hardware parts: the ESP32-S3 pinout, the Waveshare board, the 3S LiPo battery, and the leg dimensions. We also instruct it to keep power and signal wires in separate channels away from screw holes, then it writes build123d Python code to assemble everything.\n\nIn Exploded View, you can see that real internal layout. To be clear, this CAD is verified digitally for indoor layout, and physical printing comes next. Before printing, we still need printer tolerances and stress fillets, because this pipeline focuses on fast code-driven iteration and simulation parity.\n\nNow let us see how this CAD connects directly to the physics engine.",
    stageMode: '3d',
    camPos: [0.62, 0.42, 0.64],
    camTarget: [0, 0.02, 0],
    badgeText: 'EXPLODED CAD · STEP + PIN-ACCURATE WIRING',
    dockKicker: 'REAL HARDWARE CAD & WIRE CHANNELS',
    dockPrompt: 'ESP32-S3 (GPIO 8/9 I2C, 17/18 UART1) + Waveshare STEP + 3S LiPo XT60 + printed channels built in build123d.',
    dockCode: 'Safe GPIO routing avoids Octal PSRAM (33–37) · 21.36 mm Hip-to-Knee femur spine cable bridge ✓',
  },
  {
    chapterIdx: 3,
    kicker: '04 / PARAMETRIC CAD & MUJOCO',
    title: 'Bridging CAD Models to MuJoCo Physics',
    scriptHtml:
      'Snap assembly emits <span class="hl-cyan">MuJoCo XML</span> + 1:1 visual <span class="hl-green">GLB skin</span> (exact <span class="hl-cyan">54/70/92 mm</span> links)—zero manual rigging.',
    speakerNotes:
      "There is no manual rigging between CAD and physics.\n\nThe same Python CAD script exports both the 3D visual meshes and the MuJoCo XML file, with matching link lengths, sensor positions, and motor limits from one source of truth.\n\nBecause they share one source, let us look at how we keep CAD, training, and the browser locked together.",
    stageMode: '3d',
    camPos: [0.48, 0.30, 0.50],
    camTarget: [0, 0.01, 0],
    badgeText: '5-LAYER SNAP → MUJOCO XML',
    dockKicker: 'SINGLE SOURCE OF TRUTH',
    dockPrompt: 'Python exports both the 1:1 visual GLB and fast MuJoCo collision capsules with exact joint frames.',
    dockCode: '<geom name="L1_femur_col" type="capsule" .../>  <!-- + BAM torque cap -->',
  },
  {
    chapterIdx: 3,
    kicker: '04 / PARAMETRIC CAD & MUJOCO',
    title: 'Pre-Print Check #1: Front ToF vs. L1 & Overhead Ceiling ToF',
    scriptHtml:
      '<span class="hl-green">±6° visor shroud</span> + FK masking clear L1; <span class="hl-cyan">front 8×8 ToF + IMU</span> project the 63-pt foot grid (<span class="hl-orange">no belly sensor</span>) + <span class="hl-cyan">top-lid ToF</span>.',
    speakerNotes:
      "Simulating sensors early caught two issues before printing. First, physical visors and joint-angle masking stop the front ToF sensors from seeing the robot's own swinging front legs, while the front housing holds the RGB and thermal cameras.\n\nSecond, there is no sensor under the belly, because rubble and stairs would smash it. Instead, the two angled front ToF sensors scan ahead, and our code projects those rays onto a height grid under the feet. We also added a sixth ToF sensor on the top lid so the robot sees low ceilings before hitting them.\n\nNext, let us look at the second hidden failure we guard against.",
    stageMode: '3d',
    camPos: [0.34, 0.22, -0.26],
    camTarget: [0.09, 0.01, -0.04],
    badgeText: 'CHECK #1 · 6× VL53L8CX COVERAGE & FK MASKING',
    dockKicker: 'SOLVED BEFORE 3D PRINTING',
    dockPrompt: '2× Front 8×8 ToF + IMU → 63-pt Projected Foot Grid (No Belly Sensor)  |  ±6° Shrouds + FK Mask  |  Top-Lid Ceiling ToF',
    dockCode: 'Optical visor stacks RGB (top) + Thermal (bottom); dual-zone top ToF checks overhead & ahead lintels.',
  },
  {
    chapterIdx: 3,
    kicker: '04 / PARAMETRIC CAD & MUJOCO',
    title: 'Geometry Drift & SHA-256 Gate',
    scriptHtml:
      'If <span class="hl-rose">CAD axes or link lengths</span> drift from the trained policy, legs collapse immediately. A <span class="hl-green">SHA-256 contract</span> blocks mismatched loads.',
    speakerNotes:
      "One critical risk in this pipeline is geometry drift between CAD, training, and the browser. If you change a leg length or joint axis, an old trained policy will twist and collapse the robot on frame one. I can toggle a simulated mismatch here so you can see that failure.\n\nTo block this, our SHA-256 gate hashes the robot spec and policy weights. If anything changes in CAD, the browser refuses to load the old brain until it is re-verified.\n\nNow that the hardware and safety checks are locked, let us look at how the RL brains actually train.",
    stageMode: '3d',
    camPos: [0.46, 0.28, 0.46],
    camTarget: [0, 0.01, 0],
    badgeText: 'CHECK #2 · SHA-256 CONTRACT GATE',
    dockKicker: 'AUTOMATIC CONTRACT CHECK',
    dockPrompt: 'Hashes robot.yaml & policy weights across CAD, RL training, and browser WASM to block silent drift.',
    dockCode: 'verifyPolicyIntegrity() -> PASS (Zero silent drift)',
  },

  // CHAPTER 5: RL BRAIN & SLAM (Beat 14, 15, 16, 17)
  {
    chapterIdx: 4,
    kicker: '05 / RL BRAIN & REAL MUJOCO',
    title: 'BAM v2 PPO Specialists: Walk, Climb, Descent & Self-Righting',
    scriptHtml:
      '512 parallel <span class="hl-green">MuJoCo + BAM v2</span> envs · <span class="hl-cyan">Asymmetric Critic</span> · <span class="hl-orange">Mirror Loss</span> · <span class="hl-cyan">4-Terrain Curriculum</span> (flat, rubble, tunnel, stairs+gap).',
    speakerNotes:
      "Here you can see 25 MuJoCo robots training in parallel with BAM v2 motor delay, gear friction, voltage sag, and random payload mass. Noisy robots trip and reset while converged policies walk smoothly.\n\nThree choices make this 50 Hz Lower Brain work: an asymmetric critic for better value estimates, mirror symmetry loss so both sides walk evenly, and domain randomization across rubble, tunnels, stairs, and gaps.\n\nWhen guiding the agent on rewards, we tell it to reward steady progress, end the episode immediately on falls, and keep slip and torque penalties light so the robot never freezes or drags its feet. Next, let us see how the Upper Brain guides these skills.",
    stageMode: '3d',
    camPos: [1.58, 1.04, 1.68],
    camTarget: [0, -0.02, 0],
    badgeText: 'BAM v2 50HZ SPECIALISTS · 512 CUDA ENVS',
    dockKicker: 'RL TRAINING ARCHITECTURE (512 PARALLEL MUJOCO ENVS)',
    dockPrompt: 'Asymmetric Critic (GT vs Real Obs) · Mirror Symmetry Loss · Anti-Slip/Stub/Gap Penalties · Unchained 20–40 ms Delay Curriculum',
    dockCode: '4 Specialists (walk, climb, descent, righting) trained across Flat, Rubble, Low Tunnel & Stair+Gap · Switch tabs above.',
    showScope: true,
  },
  {
    chapterIdx: 4,
    kicker: '05 / RL BRAIN & SENSORS',
    title: 'Two-Brain Loop: 6× VL53L8CX → 96D Upper RL → BAM v2 Lower RL',
    scriptHtml:
      '<span class="hl-cyan">6× VL53L8CX (Med-3 + FK)</span> → <span class="hl-cyan">10Hz 96D Upper RL</span> → <span class="hl-orange">U-Gap / Stair Bridge</span> → <span class="hl-green">50Hz BAM v2</span>.',
    speakerNotes:
      "Instead of a heavy spinning LiDAR, we use six small ToF sensors around the body and on the top lid, plus a front RGB camera for live video.\n\nThe slower 10 Hz Upper Brain builds a live 2D SLAM map, plans an A-star path, and separates deep gaps from normal stairs. Then it sends simple velocity, height, and tuck commands to the fast 50 Hz Lower Brain.\n\nBecause navigation and balance are separate layers, scaling to multiple robots later only requires updating the Upper Brain. Next, let us look closely at how the under-belly grid works without a belly sensor.",
    stageMode: '3d',
    camPos: [0.36, 0.42, -0.36],
    camTarget: [0.04, 0.0, 0.0],
    badgeText: 'TWO-BRAIN RL · 6× TOF → 96D UPPER → 250D/132D BAM v2',
    dockKicker: 'TWO-LAYER AUTONOMOUS BRAIN',
    dockPrompt: '6× Solid-State ToF (no heavy LiDAR) + RGB FPV → 10Hz Upper RL + 2D SLAM + A* → 50Hz BAM v2 · Swarm-ready decoupling',
    dockCode: 'Dual-zone top ToF (clearCeil + clearCeilAhead) + U-profile gap logic + Median-3 FK filter ✓',
  },
  {
    chapterIdx: 4,
    kicker: '05 / RL BRAIN & SENSORS',
    title: 'No Belly Sensor: Front 8×8 ToF → 63-pt Under-Belly Grid',
    scriptHtml:
      'Empty <span class="hl-cyan">X-Ray belly</span> · <span class="hl-cyan">2× Front VL53L8CX + IMU</span> scan ahead → odometry scrolls <span class="hl-orange">9×7 (63-pt) ΔZ</span> under all 6 feet.',
    speakerNotes:
      "We did not put a sensor under the belly because mud, rocks, and stair edges would break it.\n\nInstead, the two forward-tilted 8-by-8 ToF sensors measure steps and drop-offs before the front legs reach them. By combining those scans with IMU tilt and body motion, we shift a 63-point height map under the belly so every foot knows where the ground is.\n\nNext, let us see how we handle the side sensors when a leg lifts high.",
    stageMode: '3d',
    camPos: [0.35, 0.21, -0.35],
    camTarget: [0.08, -0.02, 0.0],
    badgeText: 'NO BELLY SENSOR · 9×7 (63-PT) ODOMETRY MEMORY',
    dockKicker: 'PROJECTED 63-PT FOOT ELEVATION CARPET',
    dockPrompt: 'Frosted X-Ray belly proves zero belly sensors. Front 2× 8×8 ToF + IMU project cyan heights ahead that slide into amber under-belly memory.',
    dockCode: 'Front 2× VL53L8CX (8×8) + IMU Tilt -> 9×7 (63-pt) ΔZ clamped [-0.22, +0.35] m',
  },
  {
    chapterIdx: 4,
    kicker: '05 / RL BRAIN & SENSORS',
    title: 'Canopy Side ToF: FK Leg Masking for Raised L1 & L2',
    scriptHtml:
      '<span class="hl-cyan">Canopy Side VL53L8CX</span> sees raised <span class="hl-orange">L1 / L2 legs</span> at &lt;14 cm → <span class="hl-green">FK Mask + Median-3</span> keeps true <span class="hl-cyan">0.23 m wall</span>.',
    speakerNotes:
      "While physical visors protect the front sensors, the left and right side sensors sit right above the front legs. When the robot climbs or lifts a leg high, that leg passes through the side beam and looks like a fake wall.\n\nOur smart servos have magnetic encoders that report the real live angle of every joint. Because of this, forward kinematics always knows each leg's exact 3D position, even if a foot snags on rubble.\n\nOur sensor filter uses those angles to ignore the robot's own legs while keeping real walls steady. Now let us run the whole stack live in the browser.",
    stageMode: '3d',
    camPos: [0.38, 0.19, -0.18],
    camTarget: [0.04, 0.01, -0.14],
    badgeText: 'SENSOR_FILTER.TS · CANOPY SIDE TOF FK MASKING',
    dockKicker: 'CANOPY SIDE TOF FK LEG MASKING (L1 & L2)',
    dockPrompt: 'When L1 or L2 lifts into the left Canopy Side ToF cone, FK masking + 3-sample median discards sudden <14 cm leg hits so the true 0.23 m wall stays rock-steady.',
    dockCode: 'sensor_filter.ts: (hip[L1] < -0.55 || hip[L2] < -0.55) && raw < 0.14m && Δ > 0.09m -> FK Mask + Median3 ✓',
  },

  // CHAPTER 6: LIVE SIM (Beat 18)
  {
    chapterIdx: 5,
    kicker: '06 / LIVE BROWSER DEMO',
    title: 'Live MuJoCo WASM Simulator, BAM v2 & 2D SLAM',
    scriptHtml:
      'Toggle <span class="hl-orange">TEST: BAM v2</span> in <span class="hl-green">WebAssembly</span>: press <span class="hl-cyan">F</span> for 6× ToF + grid, <span class="hl-green">G</span> for 2D SLAM, inspect Course 6/7/8.',
    speakerNotes:
      "Now let us drive the full stack live in WebAssembly. Every step here runs the real C physics engine, motor lag, and both brains right in the browser.\n\nPress F to see the ToF rays, G to open the live 2D SLAM map, or J to watch the live motor torque limits, showing how the policy stays within safe servo limits.\n\nAt the top, you will also see an experimental WSP toggle. With our AI assistant, we can do direct surgery on the neural network weights for quick fixes, instead of retraining from scratch.\n\nLooks like it got stuck here, let me help it out. The project is still under active development, and this live simulator is where we stress-test every change. Finally, let us wrap up with the full recipe.",
    stageMode: 'live-sim',
    badgeText: 'LIVE MUJOCO WASM · TEST: BAM v2 ACTIVE',
  },

  // CHAPTER 7: SUMMARY & Q&A (Beat 19)
  {
    chapterIdx: 6,
    kicker: '07 / SUMMARY & Q&A',
    title: 'Your 6-Step Recipe to Build Any Legged Robot',
    scriptHtml:
      '<span class="hl-cyan">1.</span> Skeleton &amp; IK → <span class="hl-orange">2.</span> BAM v2 Sizing → <span class="hl-cyan">3.</span> STEP/Pin CAD → <span class="hl-green">4.</span> 6× ToF Checks → <span class="hl-cyan">5.</span> Two-Brain RL → <span class="hl-green">6.</span> WASM.',
    speakerNotes:
      "To wrap up, here is the six-step workflow: first, lock a simple skeleton and Analytic IK; second, size motors and battery sag with BAM v2; third, generate parametric CAD with real wiring channels; fourth, fix sensor blind spots in simulation before printing; fifth, train the Two-Brain PPO policies; and sixth, test everything live in WebAssembly.\n\nWhile this is not a general robotics factory, it is a reusable pipeline built specifically for legged and kinematic systems like hexapods and quadrupeds. Thank you for joining, and I am happy to take your questions.\n\n--- Q&A CHEAT SHEET ---\n• Sim-to-Real challenges? The biggest gap is actuator dynamics and contact physics: serial bus delay, gear backlash, thermal drift, and voltage sag. That is why we model motor delay and sag in BAM and use domain randomization.\n• Servo & powertrain trade-offs (18-DOF)? Weight multiplies fast. Keep total mass under 2 kg, size for worst-case stair climbs, and isolate the 5V logic rail from the 12V motor bus so current spikes never reboot the controller.\n• RL training resources & generalization? With compact obs/actions and parallel CPU MuJoCo envs, flat walking emerges quickly while climbing takes longer curriculum stages. Domain randomization and our Two-Brain split help generalize across friction, mass, and obstacles.\n• How to start a robotics project? Start in simulation before buying hardware. Learn basic kinematics, MuJoCo, and clean code-to-spec contracts. First milestone: a simple stick-figure model with analytic IK and verified torque/battery limits.",
    stageMode: '3d',
    camPos: [0.46, 0.28, 0.48],
    camTarget: [0, 0.01, 0],
    badgeText: '6-STEP RECIPE',
    dockKicker: 'COMPLETE PIPELINE VERIFIED',
    dockPrompt: 'Skeleton & IK → BAM v2 Sizing → STEP/Pin CAD → 6× ToF Fixes → Two-Brain PPO → Browser WASM',
    dockCode: 'Ready to print CAD (top-lid VL53L8CX, ±6° visor shrouds, ESP32-S3 pin routing & cable channels).',
  },
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

class WebinarKeynote {
  private beatIdx = 0;
  private chapterTabs: HTMLButtonElement[] = [];

  // Timer
  private timerRunning = false;
  private timerSec = 0;

  // Persistent 3D Stage
  private scene!: THREE.Scene;
  private camera!: THREE.PerspectiveCamera;
  private renderer!: THREE.WebGLRenderer;
  private controls!: OrbitControls;
  private robotRoot: THREE.Object3D | null = null;
  private cadParts: CadPartRecord[] = [];
  private robotBaseY = 0;

  // From-Scratch 3D Kinematic Blueprint Skeleton
  private skeletonGroup!: THREE.Group;
  private skeletonLegs: SkeletonLegLines[] = [];
  private showCadOverlayOnSkeleton = false;

  // 3D Tripod & Horizontal ToF Laser Fan (Built in mm inside robotRoot so coordinates match 1:1!)
  private tripodGroup!: THREE.Group;
  private tripodMatA!: THREE.MeshBasicMaterial;
  private tripodMatB!: THREE.MeshBasicMaterial;

  private tofFanGroup!: THREE.Group;
  private tofFanWedgeMesh!: THREE.Mesh;
  private tofFanWedgeMat!: THREE.MeshBasicMaterial;
  private tofFanRaysLine!: THREE.LineSegments;
  private tofFanRaysMat!: THREE.LineBasicMaterial;
  private tofHitRing!: THREE.Mesh;

  private torqueRingMeshes: THREE.Mesh[] = [];
  private torqueRingBaseY: number[] = [];
  private activePins: PinDef[] = [];

  // Beat 2, 3, 4 (Chapter 1): 3D Tool Choices (PPO vs SAC, MuJoCo vs Gazebo, CAD Pipeline Lens)
  private toolBattleGroup!: THREE.Group;
  private mujocoBridgeGroup!: THREE.Group;
  private cadPipelineGroup!: THREE.Group;
  private mujocoWalker: { yawPivots: THREE.Group[]; hipPivots: THREE.Group[]; kneePivots: THREE.Group[]; baseYaws: number[] } | null = null;
  private mujocoPackets: Array<{ mesh: THREE.Mesh; start: THREE.Vector3; end: THREE.Vector3; offset: number }> = [];
  private cadPipeStage: 0 | 1 | 2 | 3 = 0;
  private cadPipeAuto = true;
  private cadPipeTimer = 0;
  private cadPipeBrepGroup: THREE.Group | null = null;
  private cadPipeTrimeshGroup: THREE.Group | null = null;
  private cadPipeVtkGroup: THREE.Group | null = null;
  private cadPipeMujocoGroup: THREE.Group | null = null;
  private cadPipeSprites: THREE.Sprite[] = [];
  private cadPipeWireMat!: THREE.MeshBasicMaterial;
  private cadPipeMeshMat!: THREE.MeshStandardMaterial;
  private cadPipeGhostMat!: THREE.MeshStandardMaterial;
  private toolPpoRobots: Array<{ yawPivots: THREE.Group[]; hipPivots: THREE.Group[]; kneePivots: THREE.Group[]; baseYaws: number[]; phase: number; homePos: THREE.Vector3 }> = [];
  private toolSacRobot: { root: THREE.Group; yawPivots: THREE.Group[]; hipPivots: THREE.Group[]; kneePivots: THREE.Group[]; baseYaws: number[] } | null = null;
  private toolDataPackets: Array<{ mesh: THREE.Mesh; start: THREE.Vector3; end: THREE.Vector3; offset: number }> = [];
  private toolSacBufferBlocks: THREE.Mesh[] = [];
  private toolBattleTime = 0;

  // Chapter 5: 25-Env Real Python MuJoCo + BAM Rollouts + Live JSON-MLP Inspector
  private rlSwarmGroup!: THREE.Group;
  private rlTerrainDotsInst!: THREE.InstancedMesh;
  private rlCadClones: RealCadCloneInstance[] = [];
  private rlRollouts: RealMujocoRolloutDataset | null = null;
  private rlStepBoxMat!: THREE.MeshStandardMaterial;
  private rlPlaybackTime = 0;
  private rlPolicyRunners = new Map<RealPolicySlot, JsonMlpPolicyRunner>();
  private rlHeroQPos = new Float32Array(18);
  private rlHeroPrevQPos = new Float32Array(18);
  private rlHeroLastAct = new Float32Array(18);
  private rlHeroObs132 = new Float32Array(132);
  private rlLastActivations: Float32Array[] | null = null;
  private rlPolicyStepAccum = 0;
  private rlStage: 0 | 1 | 2 | 3 | 4 | 5 = 0; // 0=Training Fall/Reset, 1=walk, 2=climb, 3=prowl+threat, 4=righting, 5=domain rand
  private readonly rlDummy = new THREE.Object3D();
  private readonly rlColor = new THREE.Color();
  private readonly rlQuatA = new THREE.Quaternion();
  private readonly rlQuatB = new THREE.Quaternion();

  // Interactive 3D State Flags & Angles
  private tripodMode: 'auto' | 'A' | 'B' = 'auto';
  private ikYawDeg = 0;
  private ikReachMm = 135;
  private ikLiftMm = -68;
  private ikAutoCycle = false;
  private massKg = 1.93;
  private visorFixed = false;
  private axisBugActive = false;
  private clockTime = 0;

  // Milestone 1–3 Zero-Clutter Interactive Flags & Visual Materials
  private fkMaskEnabled = true;
  private fkHighLiftDemo = true;
  private xrayBellyEnabled = true;
  private fkObstacleKind: 'step' | 'gap' = 'step';
  private fkObstacleX = 0.34;
  private fkRayHitCount = 0;
  private bamLagMs = 30;
  private bamVoltageV = 11.4;
  private bamShowGhost = true;
  private rlPushPulse = 0;

  private readonly tmpRayDir = new THREE.Vector3();
  private readonly tmpL1YawW = new THREE.Vector3();
  private readonly tmpL1HipW = new THREE.Vector3();
  private readonly tmpL1KneeW = new THREE.Vector3();
  private readonly tmpL1FootW = new THREE.Vector3();
  private readonly tmpL2YawW = new THREE.Vector3();
  private readonly tmpL2HipW = new THREE.Vector3();
  private readonly tmpL2KneeW = new THREE.Vector3();
  private readonly tmpL2FootW = new THREE.Vector3();
  private readonly tmpUpVec = new THREE.Vector3(0, 1, 0);
  private readonly tmpMjDeltas = new Float32Array(18);
  private readonly tmpMjDeltasLag = new Float32Array(18);
  private readonly xrayGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0x94a3b8,
    transparent: true,
    opacity: 0.14,
    roughness: 0.12,
    metalness: 0.1,
    depthWrite: false,
  });
  private readonly dimLegMat = new THREE.MeshStandardMaterial({
    color: 0x18181b,
    roughness: 0.85,
    metalness: 0.15,
    transparent: true,
    opacity: 0.35,
  });
  private thermalServoMatCache = new Map<THREE.Mesh, THREE.MeshStandardMaterial>();
  private bamGhostGroup: THREE.Group | null = null;
  private bamGhostLines: THREE.LineSegments | null = null;
  private bamGhostFeet: THREE.Mesh[] = [];
  private fkMotionTicks: THREE.LineSegments | null = null;

  // Reusable math temporaries
  private readonly tmpMatCoxa = new THREE.Matrix4();
  private readonly tmpMatFemur = new THREE.Matrix4();
  private readonly tmpMatTibia = new THREE.Matrix4();
  private readonly tmpT1 = new THREE.Matrix4();
  private readonly tmpT2 = new THREE.Matrix4();
  private readonly tmpR = new THREE.Matrix4();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();

  // Timelines
  private mpTl: gsap.core.Timeline | null = null;
  private snapTl: gsap.core.Timeline | null = null;
  private cadAssemblyTl: gsap.core.Timeline | null = null;

  // Chapter 4 Cinematic Multi-Agent CAD Assembly State
  private cadBuildPhase = 0; // 0=idle/exploded, 1=base, 2=electronics, 3=yaw servos, 4..9=legs L1..R3, 10=top+verified
  private cadLegsMounted: boolean[] = [false, false, false, false, false, false];
  private cadActiveLegIdx = -1;
  private cadMeshesMounted = 136;
  private cadScanRing: THREE.Mesh | null = null;
  private cadDimGroup: THREE.Group | null = null;
  private cadHolomat: THREE.MeshStandardMaterial | null = null;
  private cadLockMat: THREE.MeshStandardMaterial | null = null;
  private cadPromptTypingObj = { len: 0 };
  private cadCursorState = new Map<
    string,
    { worldPos: THREE.Vector3; screenX: number; screenY: number; visible: boolean; tag: string }
  >();

  // Chapter 5 Cinematic Multi-Agent RL Training Director State
  private rlDirectorTl: gsap.core.Timeline | null = null;
  private rlPromptTypingObj = { len: 0 };
  private rlCursorState = new Map<
    string,
    { worldPos: THREE.Vector3; screenX: number; screenY: number; visible: boolean; tag: string }
  >();

  // Chapter 5 Beats 15-17: Two-Brain, 63-pt Grid & Side ToF FK Mask State
  private twoBrainGroup!: THREE.Group;
  private twoBrainTourTl: gsap.core.Timeline | null = null;
  private brainScenario: 'wall' | 'step' | 'lidar' = 'wall';
  private brainFocusMode: 'tour' | 'sensors' | 'upper' | 'bridge' | 'lower' = 'tour';
  private brainStepMesh: THREE.Mesh | null = null;
  private brainWallMesh: THREE.Mesh | null = null;
  private brainLidarGhost: THREE.Group | null = null;
  private brainUpperCore: THREE.Mesh | null = null;
  private brainLowerCore: THREE.Mesh | null = null;
  private brainGridInst: THREE.InstancedMesh | null = null;
  private brainGridWireframe: THREE.LineSegments | null = null;
  private brainFrustumLines: THREE.LineSegments | null = null;
  private brainHeightRisers: THREE.LineSegments | null = null;
  private brainSideLeftRay: THREE.Line | null = null;
  private brainSideRightRay: THREE.Line | null = null;
  private brainWallHitDot: THREE.Mesh | null = null;
  private brainUpperSpr: THREE.Sprite | null = null;
  private brainLowerSpr: THREE.Sprite | null = null;
  private brainCeilRays: THREE.LineSegments | null = null;
  private brainCeilRing: THREE.Mesh | null = null;
  private brainGoalRing: THREE.Mesh | null = null;
  private brainFkGroup: THREE.Group | null = null;
  private brainFkRays: THREE.LineSegments | null = null;
  private fkHitDots: THREE.InstancedMesh | null = null;
  private fkPassObstacle: THREE.Mesh | null = null;
  private fkGhostWall: THREE.Mesh | null = null;
  private fkCapsuleMesh: THREE.Mesh | null = null;
  private fkCapsuleMeshL1: THREE.Mesh | null = null;
  private brainPacketGuides: THREE.Line[] = [];
  private brainAstarLine: THREE.Line | null = null;
  private cadAnchorFrontL = new THREE.Vector3(0.098, 0.005, -0.020);
  private cadAnchorFrontR = new THREE.Vector3(0.098, 0.005, 0.020);
  private cadAnchorFrontMid = new THREE.Vector3(0.098, 0.005, 0.0);
  private cadAnchorSideL = new THREE.Vector3(0.028, 0.030, -0.048);
  private cadAnchorSideR = new THREE.Vector3(0.028, 0.030, 0.048);
  private cadAnchorBus = new THREE.Vector3(0.0, 0.017, 0.0);
  private cadAnchorRoof = new THREE.Vector3(0.0, 0.066, 0.0);
  private beat17TofFilter = new ToFSensorFilter();
  private beat17RawHist = new Float32Array(28).fill(0.23);
  private beat17FiltHist = new Float32Array(28).fill(0.23);
  private beat17HistHead = 0;
  private beat17SampleAccum = 0;
  private beat17FilteredOutM = 0.23;
  private readonly beat17JointBuf = new Float32Array(18);
  private brainPackets: Array<{
    mesh: THREE.Mesh;
    start: THREE.Vector3;
    mid: THREE.Vector3;
    end: THREE.Vector3;
    offset: number;
    speed: number;
    group: 'sensor' | 'bridge' | 'motor';
  }> = [];

  // WiredWhite Unified Video Chapters & Metrics State
  private wwChapterIdx = 0;
  private wwBatteryV = 12.0;
  private wwLoadMult = 1.35;
  private wwBamEnabled = true;

  // Live Sim, Telemetry & Separate Speaker Notes Window
  private simIframeLoaded = false;
  private telChannel: BroadcastChannel | null = null;
  private notesWin: Window | null = null;
  private notesChannel: BroadcastChannel | null = null;

  constructor() {
    this.chapterTabs = Array.from(document.querySelectorAll<HTMLButtonElement>('.chapter-tab'));
    this.initThreeStage();
    this.bindTopChrome();
    this.bindWiredWhiteVideo();
    this.initTelemetryBridge();
    this.initSpeakerNotesBridge();
    this.goToBeat(0);
    this.startLoops();
  }

  /* ---------------- THREE.JS PERSISTENT 3D STAGE ---------------- */
  private async initThreeStage(): Promise<void> {
    const host = document.getElementById('three-stage');
    const banner = document.getElementById('three-load-banner');
    if (!host) return;

    const w = Math.max(400, host.clientWidth);
    const h = Math.max(300, host.clientHeight);

    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(38, w / h, 0.01, 20);
    this.camera.position.set(0.46, 0.28, 0.48);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    host.appendChild(this.renderer.domElement);

    try {
      const pmrem = new THREE.PMREMGenerator(this.renderer);
      const room = new RoomEnvironment();
      this.scene.environment = pmrem.fromScene(room).texture;
      room.dispose();
      pmrem.dispose();
    } catch {
      // fallback lights below
    }

    const keyLight = new THREE.DirectionalLight(0xfffaf0, 2.35);
    keyLight.position.set(1.4, 2.6, 1.6);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.2;
    keyLight.shadow.camera.far = 8.0;
    keyLight.shadow.camera.left = -1.6;
    keyLight.shadow.camera.right = 1.6;
    keyLight.shadow.camera.top = 1.6;
    keyLight.shadow.camera.bottom = -1.6;
    keyLight.shadow.bias = -0.0004;
    keyLight.shadow.normalBias = 0.008;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xb8e0ff, 1.35);
    rimLight.position.set(-1.6, 1.4, -1.5);
    this.scene.add(rimLight);

    const underFill = new THREE.DirectionalLight(0xf2c78f, 0.45);
    underFill.position.set(0.0, -0.4, -1.4);
    this.scene.add(underFill);

    this.scene.add(new THREE.HemisphereLight(0xd4e2f4, 0x101218, 0.48));

    const shadowFloor = new THREE.Mesh(
      new THREE.PlaneGeometry(4.5, 4.5),
      new THREE.ShadowMaterial({ opacity: 0.36 })
    );
    shadowFloor.rotation.x = -Math.PI / 2;
    shadowFloor.position.y = -0.055;
    shadowFloor.receiveShadow = true;
    this.scene.add(shadowFloor);

    const grid = new THREE.GridHelper(1.3, 22, 0x3f3f46, 0x1c1c21);
    grid.position.y = -0.055;
    this.scene.add(grid);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 0.16;
    this.controls.maxDistance = 3.8;
    this.controls.target.set(0, 0.01, 0);
    this.controls.addEventListener('start', () => {
      gsap.killTweensOf(this.camera.position);
      gsap.killTweensOf(this.controls.target);
    });

    new ResizeObserver(() => {
      const nw = Math.max(320, host.clientWidth);
      const nh = Math.max(240, host.clientHeight);
      this.camera.aspect = nw / nh;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(nw, nh);
    }).observe(host);

    this.build3dWorldHelpers();

    try {
      const gltf = await new GLTFLoader().loadAsync('/assets/presentation/hexapod_compact_assembly.glb');
      const root = gltf.scene;
      root.rotation.x = -Math.PI / 2;
      root.updateMatrixWorld(true);

      const box0 = new THREE.Box3().setFromObject(root);
      const sz = box0.getSize(new THREE.Vector3());
      const sc = Math.max(sz.x, sz.y, sz.z) > 2.0 ? 0.001 : 1.0;
      root.scale.setScalar(sc);
      root.updateMatrixWorld(true);

      const box = new THREE.Box3().setFromObject(root);
      const center = box.getCenter(new THREE.Vector3());
      this.robotBaseY = -box.min.y - 0.055;
      root.position.set(-center.x, this.robotBaseY, -center.z);
      root.updateMatrixWorld(true);

      this.robotRoot = root;
      this.scene.add(root);

      // CRITICAL FIX: Split merged 6-leg servo & passive-horn batches into individual per-leg meshes
      // so servos and white/gold horns stay 100% locked inside their Coxa & Femur brackets during rotation
      // AND explode radially outward in 6 directions during Exploded View!
      this.splitMergedServoAndHornMeshes(root);

      this.buildKinematicSkeletonInRoot();
      this.buildTofLaserFanInRoot();
      this.buildCadAssemblyHelpersInRoot();

      const modelCenter = new THREE.Box3().setFromObject(root).getCenter(new THREE.Vector3());
      const tmpBox = new THREE.Box3();
      const tmpCenter = new THREE.Vector3();
      const legTags = ['_L1_', '_R1_', '_L2_', '_R2_', '_L3_', '_R3_'];

      root.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (!mesh.isMesh || obj.userData?.isHelperMesh) return;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        const name = mesh.name || '';
        const { layer, subRank } = this.classifyLayer(name);

        let legIdx = -1;
        for (let k = 0; k < legTags.length; k++) {
          if (name.includes(legTags[k])) {
            legIdx = k;
            break;
          }
        }

        let legSegment: LegSegmentKey = 'none';
        if (legIdx >= 0) {
          if (name.includes('coxa')) legSegment = 'coxa';
          else if (name.includes('femur')) legSegment = 'femur';
          else if (name.includes('tibia') || name.includes('tpu_foot')) legSegment = 'tibia';
        }

        const isStaticWireHarness = name.includes('_wire_') || name.startsWith('wire_');

        // Include ALL front visor trim & optical sensor parts so nothing stays behind when visor lifts!
        const isVisorGroup =
          name.startsWith('01_visor') ||
          name.startsWith('04_titanium_lower_trim') ||
          name.startsWith('06_chrome_lower_trim') ||
          name.startsWith('12_amber') ||
          name.startsWith('13_dark') ||
          name.includes('elec_cam') ||
          name.includes('elec_tof_front');

        tmpBox.setFromObject(mesh);
        tmpBox.getCenter(tmpCenter);

        const radial = tmpCenter.clone().sub(modelCenter);
        radial.y = 0;
        if (radial.lengthSq() < 1e-6) radial.set(1, 0, 0);
        radial.normalize();

        const worldDelta = new THREE.Vector3();
        if (layer === 'base') worldDelta.set(0, -0.08, 0);
        else if (layer === 'electronics') worldDelta.set(0, 0.1, 0);
        else if (layer === 'servos') worldDelta.addScaledVector(radial, 0.06).add(new THREE.Vector3(0, 0.045, 0));
        else if (layer === 'legs') {
          worldDelta.addScaledVector(radial, 0.065 + subRank * 0.048).add(new THREE.Vector3(0, 0.015, 0));
        } else {
          worldDelta.set(0, 0.165, 0);
        }

        const p0World = tmpCenter.clone();
        const p1World = tmpCenter.clone().add(worldDelta);
        const parent = mesh.parent;
        const p0Local = parent ? parent.worldToLocal(p0World) : p0World;
        const p1Local = parent ? parent.worldToLocal(p1World) : p1World;

        this.cadParts.push({
          mesh,
          name,
          layer,
          subRank,
          legIdx,
          legSegment,
          isStaticWireHarness,
          isVisorGroup,
          basePos: mesh.position.clone(),
          explodedPos: mesh.position.clone().add(p1Local.sub(p0Local)),
          origMaterial: mesh.material,
        });
      });

      if (banner) banner.style.display = 'none';
      this.alignWorldHelpersToCad();
      this.apply3dStateForBeat(this.beatIdx);
    } catch (e) {
      if (banner) banner.textContent = 'Error loading 3D CAD GLB';
      console.error(e);
    }
  }

  /**
   * Partitions the 4 combined multi-leg meshes (`132_servos_yaw`, `133_servos_hip`, `134_servos_knee`, `135_passive_horns`)
   * by triangle centroid into 6 per-leg meshes (`_L1_`..`_R3_`) so each leg's Hip Servo (`coxa`),
   * Knee Servo (`femur`), Yaw Passive Horn (`coxa`), and Knee Passive Horn (`femur`) move 1:1 with the leg!
   */
  private splitMergedServoAndHornMeshes(root: THREE.Object3D): void {
    const targets: THREE.Mesh[] = [];
    root.traverse((o) => {
      const m = o as THREE.Mesh;
      if (!m.isMesh) return;
      if (
        m.name.includes('servos_yaw') ||
        m.name.includes('servos_hip') ||
        m.name.includes('servos_knee') ||
        m.name.includes('passive_horns')
      ) {
        targets.push(m);
      }
    });

    const yawCentersXY: Array<[number, number]> = [
      [64.0, 35.25],
      [64.0, -35.25],
      [-11.25, 49.0],
      [-11.25, -49.0],
      [-64.0, 35.25],
      [-64.0, -35.25],
    ];

    for (const srcMesh of targets) {
      const geom = srcMesh.geometry;
      const posAttr = geom.getAttribute('position');
      if (!posAttr) continue;
      const idxAttr = geom.getIndex();
      const parent = srcMesh.parent || root;

      const isYaw = srcMesh.name.includes('servos_yaw');
      const isHip = srcMesh.name.includes('servos_hip');
      const isKnee = srcMesh.name.includes('servos_knee');
      const isHorn = srcMesh.name.includes('passive_horns');

      // Buckets: for horns we create 12 buckets (0..5 = coxa yaw horn, 6..11 = femur knee horn); else 6 buckets (0..5)
      const numBuckets = isHorn ? 12 : 6;
      const buckets: number[][] = Array.from({ length: numBuckets }, () => []);

      const triCount = idxAttr ? idxAttr.count / 3 : posAttr.count / 3;
      for (let t = 0; t < triCount; t++) {
        const i0 = idxAttr ? idxAttr.getX(t * 3) : t * 3;
        const i1 = idxAttr ? idxAttr.getX(t * 3 + 1) : t * 3 + 1;
        const i2 = idxAttr ? idxAttr.getX(t * 3 + 2) : t * 3 + 2;

        const cx = (posAttr.getX(i0) + posAttr.getX(i1) + posAttr.getX(i2)) / 3;
        const cy = (posAttr.getY(i0) + posAttr.getY(i1) + posAttr.getY(i2)) / 3;
        const cz = (posAttr.getZ(i0) + posAttr.getZ(i1) + posAttr.getZ(i2)) / 3;

        let bestLeg = 0;
        let bestDistSq = Infinity;
        for (let k = 0; k < 6; k++) {
          let refX = LEG_PIVOT_SPECS[k].yawOriginMm.x;
          let refY = LEG_PIVOT_SPECS[k].yawOriginMm.y;
          if (isYaw) {
            refX = yawCentersXY[k][0];
            refY = yawCentersXY[k][1];
          } else if (isHip) {
            refX = LEG_PIVOT_SPECS[k].hipOriginMm.x;
            refY = LEG_PIVOT_SPECS[k].hipOriginMm.y;
          } else if (isKnee) {
            refX = LEG_PIVOT_SPECS[k].kneeOriginMm.x;
            refY = LEG_PIVOT_SPECS[k].kneeOriginMm.y;
          } else if (isHorn && cz > 60) {
            refX = LEG_PIVOT_SPECS[k].kneeOriginMm.x;
            refY = LEG_PIVOT_SPECS[k].kneeOriginMm.y;
          }
          const dx = cx - refX;
          const dy = cy - refY;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestDistSq) {
            bestDistSq = d2;
            bestLeg = k;
          }
        }

        const bIdx = isHorn && cz > 60 ? bestLeg + 6 : bestLeg;
        buckets[bIdx].push(i0, i1, i2);
      }

      for (let b = 0; b < numBuckets; b++) {
        const indices = buckets[b];
        if (indices.length === 0) continue;
        const legK = b % 6;
        const legName = LEG_NAMES[legK];
        const subGeom = geom.clone();
        subGeom.setIndex(indices);
        subGeom.computeBoundingBox();
        subGeom.computeBoundingSphere();

        let childName = '';
        if (isYaw) {
          // Yaw servo stays fixed in torso (no _L1_ tag so legIdx = -1, but classified as 'servos' layer)
          childName = `132_servos_yaw_unit_${b}`;
        } else if (isHip) {
          // Hip servo body sits inside Coxa C-bracket -> moves with Coxa!
          childName = `133_servos_hip_${legName}_coxa`;
        } else if (isKnee) {
          // Knee servo body sits inside Femur clamshell -> moves with Femur!
          childName = `134_servos_knee_${legName}_femur`;
        } else {
          // Passive horns: cz < 60 is bottom of Coxa yaw; cz > 60 is back of Knee on Femur
          const seg = b < 6 ? 'coxa' : 'femur';
          childName = `135_passive_horns_${legName}_${seg}`;
        }

        const subMesh = new THREE.Mesh(subGeom, srcMesh.material);
        subMesh.name = childName;
        subMesh.position.copy(srcMesh.position);
        subMesh.quaternion.copy(srcMesh.quaternion);
        subMesh.scale.copy(srcMesh.scale);
        parent.add(subMesh);
      }

      parent.remove(srcMesh);
    }
  }

  private buildKinematicSkeletonInRoot(): void {
    if (!this.robotRoot) return;
    this.skeletonGroup = new THREE.Group();
    this.skeletonGroup.userData.isHelperMesh = true;

    const markTree = (o: THREE.Object3D) => {
      o.userData.isHelperMesh = true;
      o.children.forEach(markTree);
    };

    const bayGeom = new THREE.BoxGeometry(98, 54, 34);
    const bayEdges = new THREE.EdgesGeometry(bayGeom);
    const bayBox = new THREE.LineSegments(
      bayEdges,
      new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.85 })
    );
    bayBox.position.set(0, 0, 58.71);
    const bayFill = new THREE.Mesh(
      bayGeom,
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.12, depthWrite: false })
    );
    bayFill.position.set(0, 0, 58.71);
    this.skeletonGroup.add(bayBox, bayFill);

    const loopOrder = [0, 2, 4, 5, 3, 1];
    const loopPts = loopOrder.map((idx) => LEG_PIVOT_SPECS[idx].yawOriginMm.clone());
    loopPts.push(new THREE.Vector3(94, 0, 58.71));
    loopPts.push(loopPts[0].clone());
    const loopGeom = new THREE.BufferGeometry().setFromPoints(loopPts);
    const loopLine = new THREE.Line(loopGeom, new THREE.LineBasicMaterial({ color: 0xf4f4f5 }));
    this.skeletonGroup.add(loopLine);

    const jointSphereG = new THREE.SphereGeometry(4.2, 14, 14);
    const matCoxa = new THREE.LineBasicMaterial({ color: 0x7dd3fc });
    const matFemur = new THREE.LineBasicMaterial({ color: 0xf05a28 });
    const matTibia = new THREE.LineBasicMaterial({ color: 0x34d399 });

    this.skeletonLegs = LEG_PIVOT_SPECS.map((spec) => {
      const coxaG = new THREE.BufferGeometry().setFromPoints([spec.yawOriginMm, spec.hipOriginMm]);
      const femurG = new THREE.BufferGeometry().setFromPoints([spec.hipOriginMm, spec.kneeOriginMm]);
      const tibiaG = new THREE.BufferGeometry().setFromPoints([spec.kneeOriginMm, spec.footTipRestMm]);

      const coxaLine = new THREE.Line(coxaG, matCoxa);
      const femurLine = new THREE.Line(femurG, matFemur);
      const tibiaLine = new THREE.Line(tibiaG, matTibia);

      const jYaw = new THREE.Mesh(jointSphereG, new THREE.MeshBasicMaterial({ color: 0x7dd3fc }));
      const jHip = new THREE.Mesh(jointSphereG, new THREE.MeshBasicMaterial({ color: 0xf05a28 }));
      const jKnee = new THREE.Mesh(jointSphereG, new THREE.MeshBasicMaterial({ color: 0x34d399 }));
      const jFoot = new THREE.Mesh(jointSphereG, new THREE.MeshBasicMaterial({ color: 0xfacc15 }));

      jYaw.position.copy(spec.yawOriginMm);
      jHip.position.copy(spec.hipOriginMm);
      jKnee.position.copy(spec.kneeOriginMm);
      jFoot.position.copy(spec.footTipRestMm);

      this.skeletonGroup.add(coxaLine, femurLine, tibiaLine, jYaw, jHip, jKnee, jFoot);
      return { coxaLine, femurLine, tibiaLine, joints: [jYaw, jHip, jKnee, jFoot] };
    });

    markTree(this.skeletonGroup);
    this.robotRoot.add(this.skeletonGroup);
  }

  /**
   * Builds a horizontal 3D ToF Laser Ray Fan inside `robotRoot` (in millimeter coordinates!)
   * shooting directly out of `25_elec_tof_front_l` (`[99.0, 20.5, 60.7] mm`) in the horizontal XY plane!
   */
  private buildTofLaserFanInRoot(): void {
    if (!this.robotRoot) return;
    this.tofFanGroup = new THREE.Group();
    this.tofFanGroup.userData.isHelperMesh = true;

    this.tofFanWedgeMat = new THREE.MeshBasicMaterial({
      color: 0xfb7185,
      transparent: true,
      opacity: 0.34,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const wedgeGeom = new THREE.BufferGeometry();
    this.tofFanWedgeMesh = new THREE.Mesh(wedgeGeom, this.tofFanWedgeMat);

    this.tofFanRaysMat = new THREE.LineBasicMaterial({ color: 0xfb7185 });
    const raysGeom = new THREE.BufferGeometry();
    this.tofFanRaysLine = new THREE.LineSegments(raysGeom, this.tofFanRaysMat);

    // Pulsing laser hit target ring on L1 Femur
    const ringG = new THREE.RingGeometry(5.5, 9.5, 24);
    ringG.rotateY(Math.PI / 2);
    const ringM = new THREE.MeshBasicMaterial({
      color: 0xfb7185,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.95,
    });
    this.tofHitRing = new THREE.Mesh(ringG, ringM);

    this.tofFanGroup.add(this.tofFanWedgeMesh, this.tofFanRaysLine, this.tofHitRing);
    this.tofFanGroup.traverse((o) => (o.userData.isHelperMesh = true));
    this.tofFanGroup.visible = false;
    this.robotRoot.add(this.tofFanGroup);
    this.updateTofLaserFanGeometry(false);
  }

  private updateTofLaserFanGeometry(cleared: boolean): void {
    if (!this.tofFanGroup) return;
    // Front-left ToF sensor lens origin in CAD mm space (02_VISOR_POD socket):
    // True v2 socket position: (98.5, 19.8, 60.2) mm with narrow ±6° forward corridor;
    // Early v1 bug: wide +18°..+40° outward angle that hit L1's femur during swing!
    const origin = new THREE.Vector3(98.5, 19.8, 60.2);

    // 5 horizontal rays across the sensor's FOV fan
    const rayAnglesDeg = cleared ? [-6, 0, 6, 12, 18] : [10, 18, 26, 34, 42];
    const rayLenMm = cleared ? 145.0 : 58.0; // In v1 bug, wide ray hits L1 femur at ~58 mm!

    const tips: THREE.Vector3[] = rayAnglesDeg.map((deg) => {
      const rad = (deg * Math.PI) / 180;
      return new THREE.Vector3(
        origin.x + rayLenMm * Math.cos(rad),
        origin.y + rayLenMm * Math.sin(rad),
        origin.z
      );
    });

    // Build horizontal fan triangles
    const wedgeVerts: number[] = [];
    for (let i = 0; i < tips.length - 1; i++) {
      wedgeVerts.push(
        origin.x, origin.y, origin.z,
        tips[i].x, tips[i].y, tips[i].z,
        tips[i + 1].x, tips[i + 1].y, tips[i + 1].z
      );
    }
    this.tofFanWedgeMesh.geometry.dispose();
    const wG = new THREE.BufferGeometry();
    wG.setAttribute('position', new THREE.Float32BufferAttribute(wedgeVerts, 3));
    this.tofFanWedgeMesh.geometry = wG;

    // Build ray segments + outer arc
    const linePts: THREE.Vector3[] = [];
    for (let i = 0; i < tips.length; i++) {
      linePts.push(origin, tips[i]);
      if (i < tips.length - 1) {
        linePts.push(tips[i], tips[i + 1]);
      }
    }
    this.tofFanRaysLine.geometry.dispose();
    this.tofFanRaysLine.geometry = new THREE.BufferGeometry().setFromPoints(linePts);

    const col = cleared ? 0x34d399 : 0xfb7185;
    this.tofFanWedgeMat.color.setHex(col);
    this.tofFanRaysMat.color.setHex(col);

    // Show red impact ring right where the middle ray hits L1's femur when not cleared
    this.tofHitRing.visible = !cleared;
    if (!cleared) {
      const midTip = tips[2];
      this.tofHitRing.position.copy(midTip);
    }
  }

  /**
   * Builds full-screen 3D parametric verification helpers inside `robotRoot` (mm coordinates):
   * holographic/lock-in build materials, a scanning verification laser ring, and 3D dimension calipers.
   */
  private buildCadAssemblyHelpersInRoot(): void {
    if (!this.robotRoot) return;

    this.cadHolomat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0369a1,
      emissiveIntensity: 0.65,
      transparent: true,
      opacity: 0.34,
      wireframe: true,
    });

    this.cadLockMat = new THREE.MeshStandardMaterial({
      color: 0x6ee7b7,
      emissive: 0x10b981,
      emissiveIntensity: 0.95,
      roughness: 0.25,
      metalness: 0.3,
    });

    // Horizontal scan ring in CAD XY plane (world XZ plane) that sweeps along +Z (world +Y)
    const ringGeom = new THREE.TorusGeometry(135, 1.8, 12, 72);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.78,
    });
    this.cadScanRing = new THREE.Mesh(ringGeom, ringMat);
    this.cadScanRing.position.set(0, 0, 12);
    this.cadScanRing.visible = false;
    this.cadScanRing.userData.isHelperMesh = true;
    this.robotRoot.add(this.cadScanRing);

    // Parametric 3D dimension calipers inside robotRoot (millimeter CAD space)
    this.cadDimGroup = new THREE.Group();

    // 1) Outer chassis footprint caliper (180.0 x 128.0 mm at z = 18 mm)
    const fpPts = [
      new THREE.Vector3(-90, -64, 18), new THREE.Vector3(90, -64, 18),
      new THREE.Vector3(90, -64, 18), new THREE.Vector3(90, 64, 18),
      new THREE.Vector3(90, 64, 18), new THREE.Vector3(-90, 64, 18),
      new THREE.Vector3(-90, 64, 18), new THREE.Vector3(-90, -64, 18),
      // Width & length tick marks
      new THREE.Vector3(-90, -76, 18), new THREE.Vector3(90, -76, 18),
      new THREE.Vector3(-90, -82, 18), new THREE.Vector3(-90, -70, 18),
      new THREE.Vector3(90, -82, 18), new THREE.Vector3(90, -70, 18),
      new THREE.Vector3(102, -64, 18), new THREE.Vector3(102, 64, 18),
      new THREE.Vector3(96, -64, 18), new THREE.Vector3(108, -64, 18),
      new THREE.Vector3(96, 64, 18), new THREE.Vector3(108, 64, 18),
    ];
    const fpGeom = new THREE.BufferGeometry().setFromPoints(fpPts);
    const fpLines = new THREE.LineSegments(
      fpGeom,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.55 })
    );
    this.cadDimGroup.add(fpLines);

    // 2) Front-left leg L1 reach axis ruler (54 -> 70 -> 92 mm)
    const specL1 = LEG_PIVOT_SPECS[0];
    if (specL1) {
      const reachPts = [
        specL1.yawOriginMm, specL1.hipOriginMm,
        specL1.hipOriginMm, specL1.kneeOriginMm,
        specL1.kneeOriginMm, specL1.footTipRestMm,
      ];
      const reachLines = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(reachPts),
        new THREE.LineBasicMaterial({ color: 0xf05a28, transparent: true, opacity: 0.78 })
      );
      this.cadDimGroup.add(reachLines);
    }

    // 3) Vertical deck height caliper (z: 12 -> 58.71 mm) at x = 108, y = 0
    const hPts = [
      new THREE.Vector3(108, 0, 12), new THREE.Vector3(108, 0, 58.71),
      new THREE.Vector3(102, 0, 12), new THREE.Vector3(114, 0, 12),
      new THREE.Vector3(102, 0, 58.71), new THREE.Vector3(114, 0, 58.71),
    ];
    const hLines = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(hPts),
      new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.65 })
    );
    this.cadDimGroup.add(hLines);

    this.cadDimGroup.traverse((o) => (o.userData.isHelperMesh = true));
    this.cadDimGroup.visible = false;
    this.robotRoot.add(this.cadDimGroup);
  }

  private updateSkeletonLegGeometry(legIdx: number): void {
    const spec = LEG_PIVOT_SPECS[legIdx];
    const sk = this.skeletonLegs[legIdx];
    if (!spec || !sk) return;

    const pYaw = spec.yawOriginMm;
    const pHip = spec.hipOriginMm.clone().applyMatrix4(this.tmpMatCoxa);
    const pKnee = spec.kneeOriginMm.clone().applyMatrix4(this.tmpMatFemur);
    const pFoot = spec.footTipRestMm.clone().applyMatrix4(this.tmpMatTibia);

    sk.coxaLine.geometry.setFromPoints([pYaw, pHip]);
    sk.femurLine.geometry.setFromPoints([pHip, pKnee]);
    sk.tibiaLine.geometry.setFromPoints([pKnee, pFoot]);
    sk.joints[0].position.copy(pYaw);
    sk.joints[1].position.copy(pHip);
    sk.joints[2].position.copy(pKnee);
    sk.joints[3].position.copy(pFoot);
  }

  private classifyLayer(name: string): { layer: CadLayerKey; subRank: number } {
    if (
      name.includes('chassis_lower') ||
      name.includes('skid_rails') ||
      name.includes('gold_lower_trim') ||
      name.includes('tof_rear')
    ) {
      return { layer: 'base', subRank: 1 };
    }
    if (
      name.includes('brain_tray') ||
      name.includes('bus_bridge') ||
      name.includes('lipo') ||
      name.includes('brain_pcb') ||
      name.includes('elec_esp') ||
      name.includes('elec_ubec') ||
      name.includes('elec_imu') ||
      name.includes('elec_mux') ||
      name.includes('elec_bus') ||
      name.includes('_wire_')
    ) {
      return { layer: 'electronics', subRank: 2 };
    }
    if (name.includes('servos_yaw') || name.includes('servos_hip') || name.includes('servos_knee') || name.includes('passive_horns')) {
      return { layer: 'servos', subRank: 3 };
    }
    if (/_L[1-3]_|_R[1-3]_/.test(name)) {
      if (name.includes('coxa')) return { layer: 'legs', subRank: 1 };
      if (name.includes('femur')) return { layer: 'legs', subRank: 2 };
      if (name.includes('tibia')) return { layer: 'legs', subRank: 3 };
      return { layer: 'legs', subRank: 4 };
    }
    return { layer: 'top', subRank: 5 };
  }

  private setLegJointAngles(legIdx: number, dYawRad: number, dHipRad: number, dKneeRad: number, extraAxisBugRad = 0): void {
    const spec = LEG_PIVOT_SPECS[legIdx];
    if (!spec) return;

    const zAxis = new THREE.Vector3(0, 0, 1);
    const xAxis = new THREE.Vector3(1, 0, 0);

    this.tmpT1.makeTranslation(spec.yawOriginMm.x, spec.yawOriginMm.y, spec.yawOriginMm.z);
    this.tmpR.makeRotationAxis(zAxis, dYawRad);
    this.tmpT2.makeTranslation(-spec.yawOriginMm.x, -spec.yawOriginMm.y, -spec.yawOriginMm.z);
    this.tmpMatCoxa.copy(this.tmpT1).multiply(this.tmpR).multiply(this.tmpT2);

    this.tmpT1.makeTranslation(spec.hipOriginMm.x, spec.hipOriginMm.y, spec.hipOriginMm.z);
    this.tmpR.makeRotationAxis(spec.pitchAxisLocal, dHipRad);
    if (Math.abs(extraAxisBugRad) > 1e-4) {
      const bugR = new THREE.Matrix4().makeRotationAxis(xAxis, extraAxisBugRad);
      this.tmpR.multiply(bugR);
    }
    this.tmpT2.makeTranslation(-spec.hipOriginMm.x, -spec.hipOriginMm.y, -spec.hipOriginMm.z);
    this.tmpMatFemur.copy(this.tmpMatCoxa).multiply(this.tmpT1).multiply(this.tmpR).multiply(this.tmpT2);

    this.tmpT1.makeTranslation(spec.kneeOriginMm.x, spec.kneeOriginMm.y, spec.kneeOriginMm.z);
    this.tmpR.makeRotationAxis(spec.pitchAxisLocal, dKneeRad);
    this.tmpT2.makeTranslation(-spec.kneeOriginMm.x, -spec.kneeOriginMm.y, -spec.kneeOriginMm.z);
    this.tmpMatTibia.copy(this.tmpMatFemur).multiply(this.tmpT1).multiply(this.tmpR).multiply(this.tmpT2);

    for (const p of this.cadParts) {
      if (p.legIdx !== legIdx) continue;
      const mat =
        p.legSegment === 'coxa' ? this.tmpMatCoxa : p.legSegment === 'femur' ? this.tmpMatFemur : this.tmpMatTibia;
      mat.decompose(this.tmpPos, this.tmpQuat, this.tmpScale);
      p.mesh.position.copy(this.tmpPos);
      p.mesh.quaternion.copy(this.tmpQuat);
    }

    this.updateSkeletonLegGeometry(legIdx);
  }

  private resetAllLegJoints(): void {
    for (let k = 0; k < 6; k++) {
      this.setLegJointAngles(k, 0, 0, 0, 0);
    }
  }

  /** Restores CAD materials or applies Frosted X-Ray Glass Belly / Side-ToF Focus / Thermal Servo Glow. */
  private applyCadVisualOverride(mode: 'normal' | 'xray-belly' | 'side-fk-focus' | 'thermal-bam', heatNorm = 0): void {
    for (const p of this.cadParts) {
      if (mode === 'normal') {
        p.mesh.material = p.origMaterial;
        continue;
      }
      if (mode === 'xray-belly') {
        const isHullOrElec = p.layer === 'base' || p.layer === 'top' || p.layer === 'electronics';
        p.mesh.material = this.xrayBellyEnabled && isHullOrElec ? this.xrayGlassMat : p.origMaterial;
        continue;
      }
      if (mode === 'side-fk-focus') {
        // Highlight Canopy + L1 (legIdx=0) + L2 (legIdx=2); dim opposite/rear legs R1(1), R2(3), L3(4), R3(5)
        const dimOtherLeg = p.legIdx === 1 || p.legIdx === 3 || p.legIdx === 4 || p.legIdx === 5;
        p.mesh.material = dimOtherLeg ? this.dimLegMat : p.origMaterial;
        continue;
      }
      if (mode === 'thermal-bam') {
        const isLoadServo = p.name.includes('servos_hip') || p.name.includes('servos_knee');
        if (!isLoadServo) {
          p.mesh.material = p.origMaterial;
          continue;
        }
        let mat = this.thermalServoMatCache.get(p.mesh);
        if (!mat) {
          const baseMat = Array.isArray(p.origMaterial) ? p.origMaterial[0] : p.origMaterial;
          mat = (baseMat && typeof (baseMat as THREE.MeshStandardMaterial).clone === 'function'
            ? (baseMat as THREE.MeshStandardMaterial).clone()
            : new THREE.MeshStandardMaterial({ color: 0x27272a, roughness: 0.4, metalness: 0.5 }));
          this.thermalServoMatCache.set(p.mesh, mat);
        }
        const t = clamp((heatNorm - 0.35) / 0.85, 0, 1);
        mat.emissive.setRGB(t * 0.95, t > 0.6 ? (1.0 - (t - 0.6) * 1.8) * 0.35 : t * 0.42, 0.02);
        mat.emissiveIntensity = t * 1.9;
        p.mesh.material = mat;
      }
    }
  }

  /** Computes world XYZ coordinates of a leg's 4 joints directly in robotRoot's CAD frame. */
  private computeLegWorldPoints(
    legIdx: number,
    dYawRad: number,
    dHipRad: number,
    dKneeRad: number,
    outYaw: THREE.Vector3,
    outHip: THREE.Vector3,
    outKnee: THREE.Vector3,
    outFoot: THREE.Vector3
  ): void {
    const spec = LEG_PIVOT_SPECS[legIdx];
    if (!spec) return;
    const zAxis = new THREE.Vector3(0, 0, 1);

    this.tmpT1.makeTranslation(spec.yawOriginMm.x, spec.yawOriginMm.y, spec.yawOriginMm.z);
    this.tmpR.makeRotationAxis(zAxis, dYawRad);
    this.tmpT2.makeTranslation(-spec.yawOriginMm.x, -spec.yawOriginMm.y, -spec.yawOriginMm.z);
    this.tmpMatCoxa.copy(this.tmpT1).multiply(this.tmpR).multiply(this.tmpT2);

    this.tmpT1.makeTranslation(spec.hipOriginMm.x, spec.hipOriginMm.y, spec.hipOriginMm.z);
    this.tmpR.makeRotationAxis(spec.pitchAxisLocal, dHipRad);
    this.tmpT2.makeTranslation(-spec.hipOriginMm.x, -spec.hipOriginMm.y, -spec.hipOriginMm.z);
    this.tmpMatFemur.copy(this.tmpMatCoxa).multiply(this.tmpT1).multiply(this.tmpR).multiply(this.tmpT2);

    this.tmpT1.makeTranslation(spec.kneeOriginMm.x, spec.kneeOriginMm.y, spec.kneeOriginMm.z);
    this.tmpR.makeRotationAxis(spec.pitchAxisLocal, dKneeRad);
    this.tmpT2.makeTranslation(-spec.kneeOriginMm.x, -spec.kneeOriginMm.y, -spec.kneeOriginMm.z);
    this.tmpMatTibia.copy(this.tmpMatFemur).multiply(this.tmpT1).multiply(this.tmpR).multiply(this.tmpT2);

    outYaw.copy(spec.yawOriginMm);
    outHip.copy(spec.hipOriginMm).applyMatrix4(this.tmpMatCoxa);
    outKnee.copy(spec.kneeOriginMm).applyMatrix4(this.tmpMatFemur);
    outFoot.copy(spec.footTipRestMm).applyMatrix4(this.tmpMatTibia);

    if (this.robotRoot) {
      this.robotRoot.localToWorld(outYaw);
      this.robotRoot.localToWorld(outHip);
      this.robotRoot.localToWorld(outKnee);
      this.robotRoot.localToWorld(outFoot);
    }
  }

  /** Closed-form analytic ray vs finite capsule intersection (returns hit t < tMax, or -1 if miss). */
  private intersectRayCapsule(
    ox: number, oy: number, oz: number,
    dx: number, dy: number, dz: number,
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    r2: number,
    tMax: number
  ): number {
    const ux = bx - ax;
    const uy = by - ay;
    const uz = bz - az;
    const vx = ox - ax;
    const vy = oy - ay;
    const vz = oz - az;
    const a = dx * dx + dy * dy + dz * dz;
    const b = dx * ux + dy * uy + dz * uz;
    const c = ux * ux + uy * uy + uz * uz;
    const d = dx * vx + dy * vy + dz * vz;
    const e = ux * vx + uy * vy + uz * vz;
    const denom = Math.max(1e-8, a * c - b * b);
    const sc = clamp((b * e - c * d) / denom, 0.015, tMax);
    const tc = clamp((b * sc + e) / Math.max(1e-8, c), 0.0, 1.0);
    const sc2 = clamp(tc * b - d, 0.015, tMax);
    const px = ox + dx * sc2 - (ax + ux * tc);
    const py = oy + dy * sc2 - (ay + uy * tc);
    const pz = oz + dz * sc2 - (az + uz * tc);
    const dist2 = px * px + py * py + pz * pz;
    return dist2 <= r2 ? sc2 : -1;
  }

  /**
   * Samples Center Hero's real MuJoCo + BAM v2 trajectory (`real_mujoco_rollouts.json`)
   * and converts joint angles into CAD delta angles `(dYaw, dHip, dKnee)` for `setLegJointAngles`.
   */
  private sampleRealMujocoLegDeltas(modeIdx: 1 | 2, tSec: number, outDeltas: Float32Array): void {
    const modeData = this.rlRollouts?.modes?.[modeIdx];
    const arr = modeData?.frames?.[12];
    if (this.rlRollouts && arr && arr.length > 0) {
      const { hz, numFrames, stride } = this.rlRollouts;
      const fFloat = (((tSec * hz) % numFrames) + numFrames) % numFrames;
      const f0 = Math.floor(fFloat);
      const f1 = (f0 + 1) % numFrames;
      const alpha = fFloat - f0;
      const b0 = f0 * stride;
      const b1 = f1 * stride;
      for (let k = 0; k < 6; k++) {
        const idxY = b0 + 7 + k * 3;
        const idxY1 = b1 + 7 + k * 3;
        const jYaw = (arr[idxY + 0] + (arr[idxY1 + 0] - arr[idxY + 0]) * alpha) * 0.001;
        const jHip = (arr[idxY + 1] + (arr[idxY1 + 1] - arr[idxY + 1]) * alpha) * 0.001;
        const jKnee = (arr[idxY + 2] + (arr[idxY1 + 2] - arr[idxY + 2]) * alpha) * 0.001;
        outDeltas[k * 3 + 0] = jYaw;
        outDeltas[k * 3 + 1] = -(jHip - -0.558505);
        outDeltas[k * 3 + 2] = -(jKnee - 1.745329);
      }
      return;
    }
    const tripodA = [0, 3, 4];
    const ph = tSec * 3.6;
    for (let k = 0; k < 6; k++) {
      const isA = tripodA.includes(k);
      const s = isA ? Math.sin(ph) : -Math.sin(ph);
      const c = isA ? Math.cos(ph) : -Math.cos(ph);
      const lift = Math.max(0, s) * 0.24;
      outDeltas[k * 3 + 0] = c * 0.14 * LEG_PIVOT_SPECS[k].sideSign;
      outDeltas[k * 3 + 1] = lift;
      outDeltas[k * 3 + 2] = -lift * 0.7;
    }
  }

  /** Builds a crisp 1:1 CAD-frame cyan 0 ms "Ideal Ghost Twin" (18 bone lines + 6 glowing foot tips). */
  private buildBamGhostTwin(): void {
    if (this.bamGhostGroup) return;
    const g = new THREE.Group();
    const lineG = new THREE.BufferGeometry();
    lineG.setAttribute('position', new THREE.BufferAttribute(new Float32Array(18 * 6), 3));
    this.bamGhostLines = new THREE.LineSegments(
      lineG,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 })
    );
    g.add(this.bamGhostLines);

    const tipG = new THREE.SphereGeometry(0.0085, 10, 10);
    const tipM = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.78 });
    this.bamGhostFeet = [];
    for (let k = 0; k < 6; k++) {
      const sp = new THREE.Mesh(tipG, tipM);
      g.add(sp);
      this.bamGhostFeet.push(sp);
    }
    g.visible = false;
    this.bamGhostGroup = g;
    this.scene.add(g);
  }

  private cadMmToWorld(ptMm: THREE.Vector3, target = new THREE.Vector3()): THREE.Vector3 {
    target.copy(ptMm);
    if (this.robotRoot) {
      this.robotRoot.localToWorld(target);
    }
    return target;
  }

  private build3dWorldHelpers(): void {
    this.tripodGroup = new THREE.Group();
    const yFloor = -0.052;
    const feetA = [
      new THREE.Vector3(0.16, yFloor, -0.105),
      new THREE.Vector3(0.0, yFloor, 0.165),
      new THREE.Vector3(-0.16, yFloor, -0.105),
    ];
    const feetB = [
      new THREE.Vector3(0.16, yFloor, 0.105),
      new THREE.Vector3(0.0, yFloor, -0.165),
      new THREE.Vector3(-0.16, yFloor, 0.105),
    ];

    const makeTriMesh = (pts: THREE.Vector3[], color: number) => {
      const geom = new THREE.BufferGeometry().setFromPoints([pts[0], pts[1], pts[2]]);
      geom.setIndex([0, 1, 2]);
      const mat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.3,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(geom, mat);
      const lineGeom = new THREE.BufferGeometry().setFromPoints([pts[0], pts[1], pts[2], pts[0]]);
      const line = new THREE.Line(lineGeom, new THREE.LineBasicMaterial({ color }));
      mesh.add(line);
      return { mesh, mat };
    };

    const tA = makeTriMesh(feetA, 0x34d399);
    const tB = makeTriMesh(feetB, 0xf05a28);
    this.tripodMatA = tA.mat;
    this.tripodMatB = tB.mat;
    this.tripodGroup.add(tA.mesh, tB.mesh);
    this.tripodGroup.visible = false;
    this.scene.add(this.tripodGroup);

    const hipCoords: Array<[number, number, number]> = [
      [0.064, 0.012, -0.048],
      [0.064, 0.012, 0.048],
      [0.0, 0.012, -0.052],
      [0.0, 0.012, 0.052],
      [-0.064, 0.012, -0.048],
      [-0.064, 0.012, 0.048],
    ];
    hipCoords.forEach(([hx, hy, hz]) => {
      const ringG = new THREE.RingGeometry(0.016, 0.024, 24);
      ringG.rotateX(-Math.PI / 2);
      const ringM = new THREE.MeshBasicMaterial({
        color: 0x34d399,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.88,
      });
      const rMesh = new THREE.Mesh(ringG, ringM);
      rMesh.position.set(hx, hy, hz);
      rMesh.visible = false;
      this.torqueRingMeshes.push(rMesh);
      this.scene.add(rMesh);
    });

    this.toolBattleGroup = new THREE.Group();
    this.toolBattleGroup.position.set(0, -0.055, 0);
    this.toolBattleGroup.visible = false;
    this.scene.add(this.toolBattleGroup);

    this.mujocoBridgeGroup = new THREE.Group();
    this.mujocoBridgeGroup.position.set(0, -0.055, 0);
    this.mujocoBridgeGroup.visible = false;
    this.scene.add(this.mujocoBridgeGroup);

    this.cadPipelineGroup = new THREE.Group();
    this.cadPipelineGroup.position.set(0, -0.055, 0);
    this.cadPipelineGroup.visible = false;
    this.scene.add(this.cadPipelineGroup);

    this.buildRlParallelSwarmArena();
    this.buildTwoBrainSensorScene();
  }

  private buildTwoBrainSensorScene(): void {
    this.twoBrainGroup = new THREE.Group();
    this.twoBrainGroup.visible = false;
    this.scene.add(this.twoBrainGroup);

    const makeBrainSprite = (title: string, sub: string, colHex: string): THREE.Sprite => {
      const cv = document.createElement('canvas');
      cv.width = 480;
      cv.height = 128;
      const ctx = cv.getContext('2d')!;
      ctx.fillStyle = 'rgba(12, 12, 18, 0.94)';
      ctx.strokeStyle = colHex;
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.roundRect(6, 6, 468, 116, 18);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = colHex;
      ctx.font = 'bold 26px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(title, 240, 54);

      ctx.fillStyle = '#e4e4e7';
      ctx.font = 'bold 22px Inter, system-ui, sans-serif';
      ctx.fillText(sub, 240, 94);

      const tex = new THREE.CanvasTexture(cv);
      tex.colorSpace = THREE.SRGBColorSpace;
      const spr = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
      spr.scale.set(0.24, 0.064, 1);
      spr.renderOrder = 22;
      return spr;
    };

    // 1) Left Crimson Corridor Wall (aligned so Left Upper-Canopy ToF @ x≈0.028 hits perpendicularly)
    const wallGeom = new THREE.BoxGeometry(0.36, 0.16, 0.036);
    this.brainWallMesh = new THREE.Mesh(
      wallGeom,
      new THREE.MeshStandardMaterial({ color: 0xfb7185, transparent: true, opacity: 0.30, roughness: 0.4 })
    );
    this.brainWallMesh.position.set(0.14, 0.025, -0.25);
    this.brainWallMesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(wallGeom), new THREE.LineBasicMaterial({ color: 0xfb7185 })));
    this.twoBrainGroup.add(this.brainWallMesh);

    // 2) Amber 6 cm Climbable Step (x=0.215..0.335, clearly ahead of L1/R1 foot tips inside [-0.10, +0.30] grid)
    const stepGeom = new THREE.BoxGeometry(0.12, 0.056, 0.22);
    this.brainStepMesh = new THREE.Mesh(
      stepGeom,
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.34, roughness: 0.4 })
    );
    this.brainStepMesh.position.set(0.275, -0.027, 0.01);
    this.brainStepMesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(stepGeom), new THREE.LineBasicMaterial({ color: 0xfbbf24 })));
    this.twoBrainGroup.add(this.brainStepMesh);

    // 3) Heavy Top LiDAR Ghost (flush atop 04_CH_TOP_LID dorsal roof)
    this.brainLidarGhost = new THREE.Group();
    const puck = new THREE.Mesh(
      new THREE.CylinderGeometry(0.042, 0.045, 0.046, 20),
      new THREE.MeshStandardMaterial({ color: 0x27272a, emissive: 0xf43f5e, emissiveIntensity: 0.35, roughness: 0.35 })
    );
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(0.044, 0.004, 10, 28),
      new THREE.MeshBasicMaterial({ color: 0xfb7185 })
    );
    ring.rotation.x = Math.PI / 2;
    ring.position.y = 0.022;
    this.brainLidarGhost.add(puck, ring);
    this.brainLidarGhost.position.copy(this.cadAnchorRoof);
    this.brainLidarGhost.visible = false;
    this.twoBrainGroup.add(this.brainLidarGhost);

    // 4) Side ToF Wall-Guard Rays (exact 04_CH_TOP_LID upper-canopy lenses above the legs!)
    const wallHitZ = -0.232;
    const leftRayGeom = new THREE.BufferGeometry().setFromPoints([
      this.cadAnchorSideL,
      new THREE.Vector3(this.cadAnchorSideL.x, this.cadAnchorSideL.y, wallHitZ),
    ]);
    this.brainSideLeftRay = new THREE.Line(leftRayGeom, new THREE.LineBasicMaterial({ color: 0xfb7185 }));
    this.brainWallHitDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.009, 10, 10),
      new THREE.MeshBasicMaterial({ color: 0xfb7185 })
    );
    this.brainWallHitDot.position.set(this.cadAnchorSideL.x, this.cadAnchorSideL.y, wallHitZ);

    const rightRayGeom = new THREE.BufferGeometry().setFromPoints([
      this.cadAnchorSideR,
      new THREE.Vector3(this.cadAnchorSideR.x, this.cadAnchorSideR.y, 0.26),
    ]);
    this.brainSideRightRay = new THREE.Line(rightRayGeom, new THREE.LineBasicMaterial({ color: 0x38bdf8 }));
    this.twoBrainGroup.add(this.brainSideLeftRay, this.brainWallHitDot, this.brainSideRightRay);

    // 5) 63-Point (9x7) Projected 2.5D Elevation Scanner Mesh + Dual Front ToF Frustum + Height Risers
    const dotG = new THREE.CylinderGeometry(0.0055, 0.0055, 0.0022, 10);
    const dotM = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.brainGridInst = new THREE.InstancedMesh(dotG, dotM, 63);
    this.brainGridInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    const wireG = new THREE.BufferGeometry();
    wireG.setAttribute('position', new THREE.BufferAttribute(new Float32Array(110 * 6), 3));
    wireG.setAttribute('color', new THREE.BufferAttribute(new Float32Array(110 * 6), 3));
    this.brainGridWireframe = new THREE.LineSegments(
      wireG,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85 })
    );

    const frustG = new THREE.BufferGeometry();
    frustG.setAttribute('position', new THREE.BufferAttribute(new Float32Array(8 * 6), 3));
    frustG.setAttribute('color', new THREE.BufferAttribute(new Float32Array(8 * 6), 3));
    this.brainFrustumLines = new THREE.LineSegments(
      frustG,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.72 })
    );

    const riserG = new THREE.BufferGeometry();
    riserG.setAttribute('position', new THREE.BufferAttribute(new Float32Array(63 * 6), 3));
    this.brainHeightRisers = new THREE.LineSegments(
      riserG,
      new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.75 })
    );

    this.twoBrainGroup.add(this.brainGridInst, this.brainGridWireframe, this.brainFrustumLines, this.brainHeightRisers);
    this.updateBrainGridInstances();

    // 5b) 6th Sensor: Top-Lid Ceiling VL53L8CX ToF (Dual-Zone Overhead +20° Lookahead)
    const ceilOrigin = new THREE.Vector3(0.036, 0.042, 0.0);
    const ceilPts = [
      ceilOrigin.clone(), new THREE.Vector3(0.036, 0.195, 0.0),
      ceilOrigin.clone(), new THREE.Vector3(0.036, 0.185, 0.055),
      ceilOrigin.clone(), new THREE.Vector3(0.088, 0.185, 0.0),
      ceilOrigin.clone(), new THREE.Vector3(0.036, 0.185, -0.055),
    ];
    this.brainCeilRays = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(ceilPts),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.78 })
    );
    this.brainCeilRing = new THREE.Mesh(
      new THREE.RingGeometry(0.022, 0.030, 24),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.55 })
    );
    this.brainCeilRing.rotation.x = -Math.PI / 2;
    this.brainCeilRing.position.set(0.036, 0.192, 0.0);
    this.twoBrainGroup.add(this.brainCeilRays, this.brainCeilRing);

    // 5c) Sleek Dark-Studio Motion Ticks + Analytic 64-Ray FK Mask + Holographic Amber Step + Crimson Side Ghost Wall
    this.brainFkGroup = new THREE.Group();
    const fkRayGeom = new THREE.BufferGeometry();
    fkRayGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(64 * 6), 3));
    fkRayGeom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(64 * 6), 3));
    this.brainFkRays = new THREE.LineSegments(
      fkRayGeom,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.88 })
    );

    const hitDotG = new THREE.SphereGeometry(0.0038, 8, 8);
    const hitDotM = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.fkHitDots = new THREE.InstancedMesh(hitDotG, hitDotM, 64);
    this.fkHitDots.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    const tickGeom = new THREE.BufferGeometry();
    tickGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(12 * 6), 3));
    this.fkMotionTicks = new THREE.LineSegments(
      tickGeom,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.45 })
    );

    const stepBoxG = new THREE.BoxGeometry(0.14, 0.032, 0.22);
    this.fkPassObstacle = new THREE.Mesh(
      stepBoxG,
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.36, roughness: 0.5, metalness: 0.2, depthWrite: false })
    );
    this.fkPassObstacle.add(
      new THREE.LineSegments(new THREE.EdgesGeometry(stepBoxG), new THREE.LineBasicMaterial({ color: 0xf59e0b }))
    );
    this.fkPassObstacle.position.set(0.34, -0.034, 0.0);

    const ghostWallG = new THREE.BoxGeometry(0.16, 0.068, 0.012);
    this.fkGhostWall = new THREE.Mesh(
      ghostWallG,
      new THREE.MeshBasicMaterial({ color: 0xfb7185, transparent: true, opacity: 0.40, depthWrite: false })
    );
    this.fkGhostWall.add(
      new THREE.LineSegments(
        new THREE.EdgesGeometry(ghostWallG),
        new THREE.LineBasicMaterial({ color: 0xf43f5e })
      )
    );
    this.fkGhostWall.position.set(this.cadAnchorSideL.x, this.cadAnchorSideL.y - 0.004, this.cadAnchorSideL.z - 0.068);
    this.fkGhostWall.visible = false;

    const fkCapG = new THREE.CapsuleGeometry(0.022, 0.068, 6, 12);
    this.fkCapsuleMesh = new THREE.Mesh(
      fkCapG,
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.30, wireframe: true, depthWrite: false })
    );
    this.fkCapsuleMeshL1 = new THREE.Mesh(
      fkCapG,
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.26, wireframe: true, depthWrite: false })
    );

    this.brainFkGroup.add(
      this.brainFkRays,
      this.fkHitDots,
      this.fkMotionTicks,
      this.fkPassObstacle,
      this.fkGhostWall,
      this.fkCapsuleMesh,
      this.fkCapsuleMeshL1
    );
    this.brainFkGroup.visible = false;
    this.twoBrainGroup.add(this.brainFkGroup);

    this.buildBamGhostTwin();

    // 6) 3D Curved A* Navigation Path + Target Beacon
    this.brainAstarLine = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0x34d399 })
    );
    this.twoBrainGroup.add(this.brainAstarLine);
    this.updateBrainAstarCurve('wall');

    this.brainGoalRing = new THREE.Mesh(
      new THREE.RingGeometry(0.024, 0.032, 24),
      new THREE.MeshBasicMaterial({ color: 0x34d399, side: THREE.DoubleSide })
    );
    this.brainGoalRing.rotation.x = -Math.PI / 2;
    this.brainGoalRing.position.set(0.52, -0.049, 0.06);
    this.twoBrainGroup.add(this.brainGoalRing);

    // 7) Floating Upper & Lower Brain Nodes + Animated Packet Bridges (spaced cleanly above robot)
    const upperPos = new THREE.Vector3(-0.12, 0.24, -0.04);
    const lowerPos = new THREE.Vector3(0.03, 0.14, 0.08);
    const visorPos = this.cadAnchorFrontMid.clone();
    const servoPos = this.cadAnchorBus.clone();

    this.brainUpperCore = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.028, 0),
      new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.9, roughness: 0.2, metalness: 0.5 })
    );
    this.brainUpperCore.position.copy(upperPos);
    const upperSpr = makeBrainSprite('UPPER BRAIN · 10 Hz', '6× ToF (incl. Top) -> SLAM + A*', '#38bdf8');
    upperSpr.position.set(upperPos.x, upperPos.y + 0.065, upperPos.z);
    this.brainUpperSpr = upperSpr;

    this.brainLowerCore = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.024, 0),
      new THREE.MeshStandardMaterial({ color: 0x34d399, emissive: 0x059669, emissiveIntensity: 0.9, roughness: 0.2, metalness: 0.5 })
    );
    this.brainLowerCore.position.copy(lowerPos);
    const lowerSpr = makeBrainSprite('LOWER BRAIN · 50 Hz', 'BAM v2: 20-40ms Delay + Stribeck', '#34d399');
    lowerSpr.position.set(lowerPos.x, lowerPos.y + 0.062, lowerPos.z);
    this.brainLowerSpr = lowerSpr;

    this.twoBrainGroup.add(this.brainUpperCore, upperSpr, this.brainLowerCore, lowerSpr);

    this.brainPacketGuides = [];
    this.brainPackets = [];
    const routes: Array<{
      start: THREE.Vector3;
      mid: THREE.Vector3;
      end: THREE.Vector3;
      col: number;
      speed: number;
      group: 'sensor' | 'bridge' | 'motor';
      count: number;
    }> = [
        {
          start: visorPos,
          mid: new THREE.Vector3(-0.02, 0.17, -0.04),
          end: upperPos,
          col: 0x38bdf8,
          speed: 0.72,
          group: 'sensor',
          count: 6,
        },
        {
          start: upperPos,
          mid: new THREE.Vector3(-0.04, 0.22, 0.03),
          end: lowerPos,
          col: 0xf59e0b,
          speed: 0.95,
          group: 'bridge',
          count: 6,
        },
        {
          start: lowerPos,
          mid: new THREE.Vector3(0.02, 0.08, 0.04),
          end: servoPos,
          col: 0x34d399,
          speed: 1.30,
          group: 'motor',
          count: 6,
        },
      ];

    const pktG = new THREE.SphereGeometry(0.0042, 8, 8);
    for (const rt of routes) {
      const curvePts: THREE.Vector3[] = [];
      for (let i = 0; i <= 20; i++) {
        const t = i / 20;
        const inv = 1 - t;
        curvePts.push(
          new THREE.Vector3(
            inv * inv * rt.start.x + 2 * inv * t * rt.mid.x + t * t * rt.end.x,
            inv * inv * rt.start.y + 2 * inv * t * rt.mid.y + t * t * rt.end.y,
            inv * inv * rt.start.z + 2 * inv * t * rt.mid.z + t * t * rt.end.z
          )
        );
      }
      const guide = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curvePts),
        new THREE.LineBasicMaterial({ color: rt.col, transparent: true, opacity: 0.42 })
      );
      this.brainPacketGuides.push(guide);
      this.twoBrainGroup.add(guide);

      const pktM = new THREE.MeshBasicMaterial({ color: rt.col });
      for (let p = 0; p < rt.count; p++) {
        const m = new THREE.Mesh(pktG, pktM);
        this.twoBrainGroup.add(m);
        this.brainPackets.push({
          mesh: m,
          start: rt.start.clone(),
          mid: rt.mid.clone(),
          end: rt.end.clone(),
          offset: p / rt.count,
          speed: rt.speed,
          group: rt.group,
        });
      }
    }
  }

  /**
   * Snaps every world-space 3D helper (Beat 5 tripod triangles, Beat 9 hip torque rings,
   * and Beat 15 ToF/LiDAR/Bus origins) directly onto the loaded GLB CAD landmarks.
   */
  private alignWorldHelpersToCad(): void {
    if (!this.robotRoot) return;
    this.robotRoot.updateMatrixWorld(true);

    // 1. Exact CAD sensor/bus/roof anchors in Three.js world space
    this.cadMmToWorld(new THREE.Vector3(98.2, 19.8, 60.2), this.cadAnchorFrontL);
    this.cadMmToWorld(new THREE.Vector3(98.2, -19.8, 60.2), this.cadAnchorFrontR);
    this.cadMmToWorld(new THREE.Vector3(98.2, 0.0, 60.2), this.cadAnchorFrontMid);
    this.cadMmToWorld(new THREE.Vector3(28.0, 47.6, 85.2), this.cadAnchorSideL);
    this.cadMmToWorld(new THREE.Vector3(28.0, -47.6, 85.2), this.cadAnchorSideR);
    this.cadMmToWorld(new THREE.Vector3(0.0, 0.0, 72.0), this.cadAnchorBus);
    this.cadMmToWorld(new THREE.Vector3(0.0, 0.0, 121.1), this.cadAnchorRoof);

    // 2. Beat 5 Tripod triangles -> exact 6 TPU foot centers on floor
    if (this.tripodGroup && this.tripodGroup.children.length >= 2) {
      const yFloor = -0.052;
      const updateTri = (meshObj: THREE.Object3D, indices: [number, number, number]) => {
        const mesh = meshObj as THREE.Mesh;
        const pts = indices.map((idx) => {
          const w = this.cadMmToWorld(LEG_PIVOT_SPECS[idx].footTipRestMm.clone());
          w.y = yFloor;
          return w;
        });
        mesh.geometry.dispose();
        const g = new THREE.BufferGeometry().setFromPoints(pts);
        g.setIndex([0, 1, 2]);
        mesh.geometry = g;
        const line = mesh.children[0] as THREE.Line | undefined;
        if (line?.geometry) {
          line.geometry.dispose();
          line.geometry = new THREE.BufferGeometry().setFromPoints([pts[0], pts[1], pts[2], pts[0]]);
        }
      };
      updateTri(this.tripodGroup.children[0], [0, 3, 4]);
      updateTri(this.tripodGroup.children[1], [1, 2, 5]);
    }

    // 3. Beat 9 Hip Servo torque rings -> exact hipOriginMm joints
    this.torqueRingBaseY = [];
    this.torqueRingMeshes.forEach((rMesh, k) => {
      const spec = LEG_PIVOT_SPECS[k];
      if (!spec) return;
      const pos = this.cadMmToWorld(spec.hipOriginMm.clone());
      rMesh.position.copy(pos);
      this.torqueRingBaseY[k] = pos.y;
    });

    // 4. Beat 15 Two-Brain sensors, roof LiDAR & packet endpoints
    if (this.brainLidarGhost) {
      this.brainLidarGhost.position.copy(this.cadAnchorRoof);
    }
    const wallHitZ = -0.232;
    if (this.brainSideLeftRay) {
      this.brainSideLeftRay.geometry.dispose();
      this.brainSideLeftRay.geometry = new THREE.BufferGeometry().setFromPoints([
        this.cadAnchorSideL,
        new THREE.Vector3(this.cadAnchorSideL.x, this.cadAnchorSideL.y, wallHitZ),
      ]);
    }
    if (this.brainWallHitDot) {
      this.brainWallHitDot.position.set(this.cadAnchorSideL.x, this.cadAnchorSideL.y, wallHitZ);
    }
    if (this.fkGhostWall) {
      this.fkGhostWall.position.set(this.cadAnchorSideL.x, this.cadAnchorSideL.y - 0.004, this.cadAnchorSideL.z - 0.068);
    }
    if (this.brainSideRightRay) {
      this.brainSideRightRay.geometry.dispose();
      this.brainSideRightRay.geometry = new THREE.BufferGeometry().setFromPoints([
        this.cadAnchorSideR,
        new THREE.Vector3(this.cadAnchorSideR.x, this.cadAnchorSideR.y, 0.26),
      ]);
    }

    // Re-anchor sensor start & servo end Bezier packet routes
    const routeUpdates: Array<{ group: 'sensor' | 'motor'; guideIdx: number; start?: THREE.Vector3; end?: THREE.Vector3 }> = [
      { group: 'sensor', guideIdx: 0, start: this.cadAnchorFrontMid },
      { group: 'motor', guideIdx: 2, end: this.cadAnchorBus },
    ];
    for (const ru of routeUpdates) {
      let midRef: THREE.Vector3 | null = null;
      let startRef: THREE.Vector3 | null = null;
      let endRef: THREE.Vector3 | null = null;
      for (const pkt of this.brainPackets) {
        if (pkt.group !== ru.group) continue;
        if (ru.start) pkt.start.copy(ru.start);
        if (ru.end) pkt.end.copy(ru.end);
        startRef = pkt.start;
        midRef = pkt.mid;
        endRef = pkt.end;
      }
      const guide = this.brainPacketGuides[ru.guideIdx];
      if (guide && startRef && midRef && endRef) {
        const curvePts: THREE.Vector3[] = [];
        for (let i = 0; i <= 20; i++) {
          const t = i / 20;
          const inv = 1 - t;
          curvePts.push(
            new THREE.Vector3(
              inv * inv * startRef.x + 2 * inv * t * midRef.x + t * t * endRef.x,
              inv * inv * startRef.y + 2 * inv * t * midRef.y + t * t * endRef.y,
              inv * inv * startRef.z + 2 * inv * t * midRef.z + t * t * endRef.z
            )
          );
        }
        guide.geometry.dispose();
        guide.geometry = new THREE.BufferGeometry().setFromPoints(curvePts);
      }
    }

    // 5. Beat 4 CAD Pipeline Lens (CoM triad height + 18 fast MuJoCo collision capsules)
    const busLocalY = this.cadAnchorBus.y + 0.055;
    if (this.cadPipeTrimeshGroup) {
      const comObj = this.cadPipeTrimeshGroup.getObjectByName('trimesh-com-cluster');
      if (comObj) comObj.position.set(0, busLocalY, 0);
      const dropLine = this.cadPipeTrimeshGroup.getObjectByName('trimesh-drop-line') as THREE.Line | undefined;
      if (dropLine?.geometry) {
        dropLine.geometry.dispose();
        dropLine.geometry = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(0, busLocalY, 0),
          new THREE.Vector3(0, 0.003, 0),
        ]);
      }
    }
    if (this.cadPipeMujocoGroup) {
      while (this.cadPipeMujocoGroup.children.length > 0) {
        const ch = this.cadPipeMujocoGroup.children[0] as THREE.Mesh;
        this.cadPipeMujocoGroup.remove(ch);
        ch.geometry?.dispose();
      }
      const boxG = new THREE.BoxGeometry(0.18, 0.054, 0.128);
      const capMat = new THREE.MeshStandardMaterial({
        color: 0xa78bfa,
        emissive: 0x5b21b6,
        emissiveIntensity: 0.45,
        transparent: true,
        opacity: 0.55,
        roughness: 0.35,
        depthWrite: false,
      });
      const hullCollider = new THREE.Mesh(boxG, capMat);
      hullCollider.position.set(0, busLocalY, 0);
      hullCollider.add(new THREE.LineSegments(new THREE.EdgesGeometry(boxG), new THREE.LineBasicMaterial({ color: 0xc084fc })));
      this.cadPipeMujocoGroup.add(hullCollider);

      const upVec = new THREE.Vector3(0, 1, 0);
      const addCapsuleSeg = (pAMm: THREE.Vector3, pBMm: THREE.Vector3, radius: number, segColor: number) => {
        const pA = this.cadMmToWorld(pAMm.clone());
        const pB = this.cadMmToWorld(pBMm.clone());
        pA.y += 0.055;
        pB.y += 0.055;
        const diff = pB.clone().sub(pA);
        const len = Math.max(0.004, diff.length());
        const mid = pA.clone().add(pB).multiplyScalar(0.5);
        const geom = new THREE.CapsuleGeometry(radius, len, 4, 10);
        const mat = new THREE.MeshStandardMaterial({
          color: segColor,
          emissive: segColor,
          emissiveIntensity: 0.25,
          transparent: true,
          opacity: 0.72,
          roughness: 0.35,
          depthWrite: false,
        });
        const mesh = new THREE.Mesh(geom, mat);
        mesh.position.copy(mid);
        mesh.quaternion.setFromUnitVectors(upVec, diff.normalize());
        this.cadPipeMujocoGroup!.add(mesh);
      };

      for (const spec of LEG_PIVOT_SPECS) {
        addCapsuleSeg(spec.yawOriginMm, spec.hipOriginMm, 0.015, 0x38bdf8);
        addCapsuleSeg(spec.hipOriginMm, spec.kneeOriginMm, 0.013, 0xa78bfa);
        addCapsuleSeg(spec.kneeOriginMm, spec.footTipRestMm, 0.010, 0x34d399);
      }
    }

    this.updateBrainGridInstances();
  }

  private updateBrainAstarCurve(sc: 'wall' | 'step' | 'lidar'): void {
    if (!this.brainAstarLine) return;
    const ctrl =
      sc === 'step'
        ? [
          new THREE.Vector3(0.08, -0.049, 0.01),
          new THREE.Vector3(0.18, -0.048, 0.01),
          new THREE.Vector3(0.275, 0.008, 0.01),
          new THREE.Vector3(0.39, -0.048, 0.03),
          new THREE.Vector3(0.52, -0.049, 0.06),
        ]
        : [
          new THREE.Vector3(0.08, -0.049, 0.0),
          new THREE.Vector3(0.20, -0.049, 0.07),
          new THREE.Vector3(0.35, -0.049, 0.14),
          new THREE.Vector3(0.45, -0.049, 0.10),
          new THREE.Vector3(0.52, -0.049, 0.06),
        ];
    const curve = new THREE.CatmullRomCurve3(ctrl);
    this.brainAstarLine.geometry.dispose();
    this.brainAstarLine.geometry = new THREE.BufferGeometry().setFromPoints(curve.getPoints(28));
  }

  private updateBrainGridInstances(): void {
    if (!this.brainGridInst) return;
    const stepOn = Boolean(this.brainStepMesh?.visible);
    const gxArr = new Float32Array(63);
    const gyArr = new Float32Array(63);
    const gzArr = new Float32Array(63);
    const crArr = new Float32Array(63);
    const cgArr = new Float32Array(63);
    const cbArr = new Float32Array(63);
    const stepMask = new Uint8Array(63);

    let ptr = 0;
    for (let r = 0; r < 9; r++) {
      // Exact 1:1 bounds from train_hexapod_cad_rl.py: np.linspace(-0.10, 0.30, 9) x np.linspace(-0.15, 0.15, 7)
      const gx = -0.10 + (r / 8) * 0.40;
      for (let c = 0; c < 7; c++) {
        const gz = -0.15 + (c / 6) * 0.30;
        const onStep = stepOn && gx >= 0.20 && gx <= 0.34 && gz >= -0.11 && gz <= 0.13;
        const underBelly = gx < 0.095;
        const gy = onStep ? 0.006 : -0.050;
        gxArr[ptr] = gx;
        gyArr[ptr] = gy;
        gzArr[ptr] = gz;
        stepMask[ptr] = onStep ? 1 : 0;

        this.rlDummy.position.set(gx, gy, gz);
        this.rlDummy.rotation.set(0, 0, 0);
        this.rlDummy.scale.setScalar(onStep ? 1.28 : underBelly ? 0.88 : 1.0);
        this.rlDummy.updateMatrix();
        this.brainGridInst.setMatrixAt(ptr, this.rlDummy.matrix);

        // Amber = step obstacle, Sky-Cyan = under-belly odom memory (no belly sensor!), Emerald = live front ToF floor
        const cr = onStep ? 0.96 : underBelly ? 0.22 : 0.20;
        const cg = onStep ? 0.62 : underBelly ? 0.74 : 0.83;
        const cb = onStep ? 0.04 : underBelly ? 0.97 : 0.60;
        crArr[ptr] = cr;
        cgArr[ptr] = cg;
        cbArr[ptr] = cb;
        this.rlColor.setRGB(cr, cg, cb);
        this.brainGridInst.setColorAt(ptr, this.rlColor);
        ptr++;
      }
    }
    this.brainGridInst.instanceMatrix.needsUpdate = true;
    if (this.brainGridInst.instanceColor) this.brainGridInst.instanceColor.needsUpdate = true;

    // Connect the 63 points with a 9x7 colored 2.5D wireframe mesh (110 edges)
    if (this.brainGridWireframe) {
      const posAttr = this.brainGridWireframe.geometry.getAttribute('position') as THREE.BufferAttribute;
      const colAttr = this.brainGridWireframe.geometry.getAttribute('color') as THREE.BufferAttribute;
      const pos = posAttr.array as Float32Array;
      const col = colAttr.array as Float32Array;
      let wp = 0;
      const pushSeg = (ia: number, ib: number) => {
        pos[wp] = gxArr[ia]; pos[wp + 1] = gyArr[ia]; pos[wp + 2] = gzArr[ia];
        pos[wp + 3] = gxArr[ib]; pos[wp + 4] = gyArr[ib]; pos[wp + 5] = gzArr[ib];
        col[wp] = crArr[ia] * 0.9; col[wp + 1] = cgArr[ia] * 0.9; col[wp + 2] = cbArr[ia] * 0.9;
        col[wp + 3] = crArr[ib] * 0.9; col[wp + 4] = cgArr[ib] * 0.9; col[wp + 5] = cbArr[ib] * 0.9;
        wp += 6;
      };
      for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 6; c++) {
          pushSeg(r * 7 + c, r * 7 + c + 1);
        }
      }
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 7; c++) {
          pushSeg(r * 7 + c, (r + 1) * 7 + c);
        }
      }
      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
    }

    // Dual-eye front ToF frustum rays from the exact visor cyan lenses -> forward live-scanned rows (r = 4..8 only)
    if (this.brainFrustumLines) {
      const posAttr = this.brainFrustumLines.geometry.getAttribute('position') as THREE.BufferAttribute;
      const colAttr = this.brainFrustumLines.geometry.getAttribute('color') as THREE.BufferAttribute;
      const pos = posAttr.array as Float32Array;
      const col = colAttr.array as Float32Array;
      const targetIndices = [28, 34, 56, 62, 44, 46, 51, 53];
      let fp = 0;
      for (let k = 0; k < targetIndices.length; k++) {
        const ti = targetIndices[k];
        const eye = gzArr[ti] <= 0 ? this.cadAnchorFrontL : this.cadAnchorFrontR;
        pos[fp] = eye.x; pos[fp + 1] = eye.y; pos[fp + 2] = eye.z;
        pos[fp + 3] = gxArr[ti]; pos[fp + 4] = gyArr[ti]; pos[fp + 5] = gzArr[ti];
        col[fp] = 0.22; col[fp + 1] = 0.74; col[fp + 2] = 0.97;
        col[fp + 3] = crArr[ti]; col[fp + 4] = cgArr[ti]; col[fp + 5] = cbArr[ti];
        fp += 6;
      }
      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
    }

    // Vertical Δz risers on elevated step cells so height calculation is visibly anchored to ground
    if (this.brainHeightRisers) {
      const posAttr = this.brainHeightRisers.geometry.getAttribute('position') as THREE.BufferAttribute;
      const pos = posAttr.array as Float32Array;
      let rp = 0;
      for (let i = 0; i < 63; i++) {
        if (stepMask[i]) {
          pos[rp] = gxArr[i]; pos[rp + 1] = -0.050; pos[rp + 2] = gzArr[i];
          pos[rp + 3] = gxArr[i]; pos[rp + 4] = gyArr[i]; pos[rp + 5] = gzArr[i];
          rp += 6;
        }
      }
      this.brainHeightRisers.geometry.setDrawRange(0, rp / 3);
      posAttr.needsUpdate = true;
    }
  }

  private stopTwoBrainTour(): void {
    this.twoBrainTourTl?.kill();
    this.twoBrainTourTl = null;
  }

  private setTwoBrainScenario(sc: 'wall' | 'step' | 'lidar'): void {
    this.brainScenario = sc;
    if (this.brainWallMesh) this.brainWallMesh.visible = sc !== 'step';
    if (this.brainStepMesh) this.brainStepMesh.visible = sc !== 'lidar';
    if (this.brainLidarGhost) this.brainLidarGhost.visible = sc === 'lidar';
    this.updateBrainGridInstances();
    this.updateBrainAstarCurve(sc);

    this.massKg = sc === 'lidar' ? 2.45 : 1.93;

    if (this.beatIdx === 15) {
      this.renderRailWidget(15);
      const dp = document.getElementById('dock-prompt-text');
      const dc = document.getElementById('dock-code-text');
      if (sc === 'wall') {
        if (dp) dp.textContent = 'Left ToF detects the crimson wall -> 2D SLAM marks it occupied -> A* bends right around it smoothly.';
        if (dc) dc.textContent = 'Upper (10 Hz SLAM+A*) -> Bridge (vx=+0.32, ωz=-0.28) -> Lower (50 Hz PPO -> 18 Servos)';
      } else if (sc === 'step') {
        if (dp) dp.textContent = 'Front ToF + IMU project 63 floor heights -> amber dots spot the 6 cm step -> Lower PPO climbs over!';
        if (dc) dc.textContent = 'Projected Elevation Map: Zero belly sensors! ToF+IMU 63-pt grid guides leg lift.';
      } else {
        if (dp) dp.textContent = 'Adding a +220g spinning LiDAR on top pushes mass past WiredWhite safe budget & drains the 5V rail!';
        if (dc) dc.textContent = '⚠ Payload Overload: Heavy LiDAR (220g) stalls knee climb torque — 6× ToF (<25g) wins!';
      }
    }
  }

  private setTwoBrainView(view: 'tour' | 'sensors' | 'upper' | 'bridge' | 'lower', fromTour = false): void {
    if (!fromTour) {
      this.stopTwoBrainTour();
    }
    this.brainFocusMode = view;
    document.querySelectorAll<HTMLButtonElement>('#brain-focus-bar [data-brain-view]').forEach((b) => {
      b.classList.toggle('active', b.dataset.brainView === view);
    });
    if (view === 'tour' && !fromTour) {
      this.playTwoBrainTour();
      return;
    }

    if (this.beatIdx === 15) {
      this.renderRailWidget(15);
    }

    if (this.brainFkGroup) this.brainFkGroup.visible = false;
    if (this.brainUpperCore) this.brainUpperCore.visible = true;
    if (this.brainLowerCore) this.brainLowerCore.visible = true;
    if (this.brainUpperSpr) this.brainUpperSpr.visible = true;
    if (this.brainLowerSpr) this.brainLowerSpr.visible = true;
    for (const guide of this.brainPacketGuides) guide.visible = true;
    for (const pkt of this.brainPackets) pkt.mesh.visible = true;
    if (this.brainAstarLine) this.brainAstarLine.visible = true;
    if (this.brainCeilRays) this.brainCeilRays.visible = true;
    if (this.brainCeilRing) this.brainCeilRing.visible = true;
    if (this.brainGoalRing) this.brainGoalRing.visible = true;
    if (this.brainWallMesh) {
      this.brainWallMesh.position.x = 0.14;
      this.brainWallMesh.visible = this.brainScenario !== 'step';
    }
    if (this.brainStepMesh) this.brainStepMesh.visible = this.brainScenario !== 'lidar';
    if (this.brainFrustumLines) this.brainFrustumLines.visible = true;
    if (this.brainHeightRisers) this.brainHeightRisers.visible = true;
    if (this.brainSideLeftRay) this.brainSideLeftRay.visible = true;
    if (this.brainSideRightRay) this.brainSideRightRay.visible = true;
    if (this.brainWallHitDot) this.brainWallHitDot.visible = true;
    if (this.brainGridInst) this.brainGridInst.visible = true;
    if (this.brainGridWireframe) this.brainGridWireframe.visible = true;

    if (this.beatIdx === 15) {
      if (this.robotRoot) this.robotRoot.position.y = this.robotBaseY;
      this.applyCadVisualOverride('normal');
      this.resetAllLegJoints();
      this.updateBrainGridInstances();
    }

    const glideCam = (cx: number, cy: number, cz: number, tx: number, ty: number, tz: number, dur = 0.95) => {
      gsap.killTweensOf(this.camera.position);
      gsap.killTweensOf(this.controls.target);
      gsap.to(this.camera.position, { x: cx, y: cy, z: cz, duration: dur, ease: 'power2.inOut' });
      gsap.to(this.controls.target, { x: tx, y: ty, z: tz, duration: dur, ease: 'power2.inOut' });
    };

    const dk = document.getElementById('dock-kicker');
    const dp = document.getElementById('dock-prompt-text');
    const dc = document.getElementById('dock-code-text');

    if (view === 'sensors') {
      glideCam(0.42, 0.22, -0.34, 0.16, 0.0, -0.04);
      if (dk) dk.textContent = '01 · MULTI-SENSOR PERCEPTION + 3-SAMPLE MEDIAN FILTER';
      if (dp) dp.textContent = '2× Front VL53L8CX ToF (<20g, 5V) + Canopy Side ToF pass through a 3-sample temporal median filter (kills 1-frame spikes without lagging real walls) before 2D SLAM & 63-pt height grid.';
      if (dc) dc.textContent = 'ToFSensorFilter.filter(raw) -> median3(left, right, ceil) -> 8×8 ToF + 9×7 (63-pt) ΔZ';
      this.activePins = [
        { worldPos: this.cadMmToWorld(new THREE.Vector3(105, 0, 82)), text: 'Front 2× VL53L8CX (8×8 + Median3 ✓)', colorClass: '' },
        { worldPos: new THREE.Vector3(this.cadAnchorSideL.x, this.cadAnchorSideL.y + 0.035, -0.232), text: 'Canopy Side ToF -> 0.23m Wall', colorClass: 'rose' },
        { worldPos: new THREE.Vector3(0.27, 0.04, 0.01), text: '9×7 (63-pt): Front ToF + Under-Belly Odom Memory', colorClass: 'green' },
      ];
    } else if (view === 'upper') {
      glideCam(0.28, 0.56, -0.30, 0.16, 0.01, -0.02);
      if (dk) dk.textContent = '02 · UPPER BRAIN (10 Hz 2D LOG-ODDS SLAM + A*)';
      if (dp) dp.textContent = 'Upper Brain turns ToF scans into a 2D occupancy grid and plans a collision-free emerald A* path around the wall.';
      if (dc) dc.textContent = 'SLAM_Update(ToF, Odom) @ 10 Hz -> A*_Planner() -> TargetHeading(vx, ωz)';
      this.activePins = [
        { worldPos: new THREE.Vector3(0.22, 0.11, -0.25), text: 'SLAM Occupancy Wall Avoided', colorClass: 'rose' },
        { worldPos: new THREE.Vector3(0.36, -0.03, 0.14), text: 'Emerald A* Path Avoids Left Wall ✓', colorClass: 'green' },
      ];
    } else if (view === 'bridge') {
      glideCam(0.44, 0.28, 0.44, 0.04, 0.12, 0.0);
      if (dk) dk.textContent = '03 · TWO-BRAIN BRIDGE (10 Hz COMMANDS → 50 Hz RL)';
      if (dp) dp.textContent = 'Upper Brain streams desired velocities (vx, vy, ωz) and the 63-pt terrain vector across the orange bridge into Lower PPO.';
      if (dc) dc.textContent = 'Bridge Packet @ 10->50 Hz: { cmd_vel: [vx=0.32, ωz=-0.28], height_scan_63d, mode }';
      this.activePins = [
        { worldPos: new THREE.Vector3(-0.04, 0.22, 0.03), text: 'Bridge: (vx, vy, ωz) + 63-pt Scan', colorClass: 'orange' },
      ];
    } else if (view === 'lower') {
      glideCam(0.38, 0.16, 0.38, 0.02, 0.03, 0.0);
      if (dk) dk.textContent = '04 · LOWER BRAIN (50 Hz PPO MLP → 200 Hz BAM v2 SERVOS)';
      if (dp) dp.textContent = 'Lower Brain merges the Upper velocity command with 250D/132D proprioception + ToF and drives 18 STS3215 servos under BAM v2 (20–40ms lag, Stribeck friction & LiPo sag).';
      if (dc) dc.textContent = 'PPO_MLP(250D/132D) -> 18 Joint Targets @ 50 Hz -> BAM v2 Loop (Lag + Stribeck + Sag) @ 200 Hz';
      this.activePins = [
        { worldPos: this.cadAnchorBus.clone().add(new THREE.Vector3(0, -0.02, 0.06)), text: '18× STS3215 BAM v2 Loop @ 200 Hz ✓', colorClass: 'orange' },
      ];
    }
  }

  private playTwoBrainTour(): void {
    this.stopTwoBrainTour();
    this.setTwoBrainScenario('wall');
    this.brainFocusMode = 'tour';
    this.controls.autoRotate = false;
    document.querySelectorAll<HTMLButtonElement>('#brain-focus-bar [data-brain-view]').forEach((b) => {
      b.classList.toggle('active', b.dataset.brainView === 'tour');
    });

    const tl = gsap.timeline();
    this.twoBrainTourTl = tl;

    tl.call(() => this.setTwoBrainView('sensors', true), undefined, 0.0);
    tl.call(() => this.setTwoBrainView('upper', true), undefined, 2.8);
    tl.call(() => {
      this.setTwoBrainScenario('step');
      this.setTwoBrainView('bridge', true);
    }, undefined, 5.6);
    tl.call(() => this.setTwoBrainView('lower', true), undefined, 8.4);
    tl.call(() => {
      this.setTwoBrainScenario('wall');
      gsap.killTweensOf(this.camera.position);
      gsap.killTweensOf(this.controls.target);
      gsap.to(this.camera.position, { x: 0.46, y: 0.30, z: 0.44, duration: 0.9, ease: 'power2.inOut' });
      gsap.to(this.controls.target, { x: 0.12, y: 0.05, z: 0.0, duration: 0.9, ease: 'power2.inOut' });
      this.controls.autoRotate = true;
      this.controls.autoRotateSpeed = 0.45;
      this.brainFocusMode = 'tour';
      document.querySelectorAll<HTMLButtonElement>('#brain-focus-bar [data-brain-view]').forEach((b) => {
        b.classList.toggle('active', b.dataset.brainView === 'tour');
      });
      this.activePins = [
        { worldPos: new THREE.Vector3(this.cadAnchorSideL.x, this.cadAnchorSideL.y + 0.04, -0.232), text: 'Canopy Side ToF -> 0.23m Wall', colorClass: 'rose' },
        { worldPos: new THREE.Vector3(-0.04, 0.22, 0.03), text: '10 Hz → 50 Hz Bridge', colorClass: 'orange' },
        { worldPos: new THREE.Vector3(0.27, 0.04, 0.01), text: '9×7 (63-pt): Front ToF + Under-Belly Odom Memory', colorClass: 'green' },
      ];
    }, undefined, 11.4);
  }

  /**
   * Builds a 25-Env Real MuJoCo + BAM Parallel RL Arena (`5x5` grid of articulated 1:1 CAD clones
   * from `hexapod_cad_compact.glb`, playing back verified 200 Hz Python MuJoCo rollouts incl.
   * exploration falls + auto-resets, physical step climbing, prowl/threat, and self-righting).
   */
  private buildRlParallelSwarmArena(): void {
    this.rlSwarmGroup = new THREE.Group();
    // Place group origin on Three.js floor (y=-0.055) and yaw +90 deg so MuJoCo +X nose matches World +X
    this.rlSwarmGroup.position.set(0, -0.055, 0);
    this.rlSwarmGroup.rotation.set(0, Math.PI / 2, 0);
    this.rlSwarmGroup.visible = false;
    this.scene.add(this.rlSwarmGroup);

    const defPose = [0.0, -0.558505, 1.745329];
    for (let i = 0; i < 18; i++) {
      this.rlHeroQPos[i] = defPose[i % 3];
      this.rlHeroPrevQPos[i] = defPose[i % 3];
    }

    this.rlStepBoxMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      roughness: 0.48,
      metalness: 0.18,
      transparent: true,
      opacity: 0.52,
    });

    // Central Hero Robot 63-Point (9x7) 2.5D Terrain Elevation Scanner Grid
    const dotGeom = new THREE.CylinderGeometry(0.008, 0.008, 0.004, 12);
    const dotMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.rlTerrainDotsInst = new THREE.InstancedMesh(dotGeom, dotMat, 63);
    this.rlTerrainDotsInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.rlSwarmGroup.add(this.rlTerrainDotsInst);

    void this.loadRealCadSwarmAndPolicies();
  }

  private async loadRealCadSwarmAndPolicies(): Promise<void> {
    const slots: RealPolicySlot[] = ['walk', 'climb', 'prowl', 'threat', 'righting'];
    const policyFetch = Promise.all(
      slots.map(async (slot) => {
        try {
          const res = await fetch(`/assets/hexapod_cad/policy_${slot}.json`);
          if (!res.ok) return;
          const artifact = await res.json();
          const runner = new JsonMlpPolicyRunner();
          runner.load(artifact);
          this.rlPolicyRunners.set(slot, runner);
        } catch (err) {
          console.warn(`Failed loading real policy_${slot}.json`, err);
        }
      })
    );

    const rolloutFetch = fetch('/assets/webinar/real_mujoco_rollouts.json')
      .then((r) => (r.ok ? (r.json() as Promise<RealMujocoRolloutDataset>) : null))
      .catch((err) => {
        console.warn('Failed loading real_mujoco_rollouts.json', err);
        return null;
      });

    const [, rolloutData] = await Promise.all([policyFetch, rolloutFetch]);
    if (rolloutData) {
      this.rlRollouts = rolloutData;
    }

    try {
      const gltf = await new GLTFLoader().loadAsync('/assets/hexapod_cad/hexapod_cad_compact.glb');
      const cadPalette: Record<string, { hex: number; metal: number; rough: number; env: number }> = {
        carbon: { hex: 0x2a2e35, metal: 0.04, rough: 0.62, env: 0.38 },
        titanium: { hex: 0x454d59, metal: 0.35, rough: 0.38, env: 0.58 },
        chrome: { hex: 0xcfd5de, metal: 0.78, rough: 0.24, env: 0.95 },
        gold: { hex: 0xc9963b, metal: 0.62, rough: 0.32, env: 0.85 },
        servo_dark: { hex: 0x1e2127, metal: 0.08, rough: 0.50, env: 0.35 },
        tpu: { hex: 0x141619, metal: 0.02, rough: 0.88, env: 0.22 },
        cyan: { hex: 0x0fa4c2, metal: 0.12, rough: 0.18, env: 0.65 },
        amber: { hex: 0xea8f14, metal: 0.22, rough: 0.18, env: 0.65 },
        dark_glass: { hex: 0x10141c, metal: 0.50, rough: 0.08, env: 0.95 },
        lipo_blue: { hex: 0x264f8a, metal: 0.12, rough: 0.48, env: 0.42 },
        pcb_green: { hex: 0x1c633b, metal: 0.18, rough: 0.42, env: 0.45 },
      };

      const templates = new Map<string, THREE.Group>();
      const matCache = new Map<string, THREE.MeshStandardMaterial>();
      const meshes: THREE.Mesh[] = [];
      gltf.scene.updateMatrixWorld(true);
      gltf.scene.traverse((o) => {
        if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
      });

      for (const src of meshes) {
        const tag = src.name.includes('__') ? src.name : (src.parent?.name ?? '');
        const [seg, matKey = ''] = tag.split('__');
        if (!seg) continue;

        const geo = src.geometry.clone();
        geo.applyMatrix4(src.matrixWorld);
        if (!geo.attributes.normal) geo.computeVertexNormals();

        const pSpec = cadPalette[matKey];
        let mat = matCache.get(matKey || 'carbon');
        if (!mat) {
          mat = new THREE.MeshStandardMaterial({
            color: pSpec ? pSpec.hex : 0x5c6674,
            metalness: pSpec ? pSpec.metal : 0.30,
            roughness: pSpec ? pSpec.rough : 0.45,
            envMapIntensity: pSpec ? pSpec.env : 0.65,
          });
          if (matKey === 'cyan' || matKey === 'amber') {
            mat.emissive = mat.color.clone();
            mat.emissiveIntensity = matKey === 'cyan' ? 0.32 : 0.42;
          }
          matCache.set(matKey || 'carbon', mat);
        }

        const mesh = new THREE.Mesh(geo, mat);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        let grp = templates.get(seg);
        if (!grp) {
          grp = new THREE.Group();
          grp.name = `cad_${seg}`;
          templates.set(seg, grp);
        }
        grp.add(mesh);
      }

      const torsoTpl = templates.get('torso');
      const coxaTpl = templates.get('coxa');
      const femurTpl = templates.get('femur');
      const tibiaTpl = templates.get('tibia');
      if (!torsoTpl || !coxaTpl || !femurTpl || !tibiaTpl) return;

      const yawX = [0.064, 0.064, 0.0, 0.0, -0.064, -0.064];
      const yawY = [0.0465, -0.0465, 0.049, -0.049, 0.0465, -0.0465];
      const baseYaws = [0.418879, -0.418879, 1.570796, -1.570796, 2.722714, -2.722714];
      const defPose = [0.0, -0.558505, 1.745329];
      const padGeom = new THREE.BoxGeometry(0.50, 0.003, 0.50);
      const ringGeom = new THREE.RingGeometry(0.245, 0.270, 32);
      ringGeom.rotateX(-Math.PI / 2);

      // 5x5 grid @ 0.62 m spacing -> index 12 is exact center (0, 0) hero robot
      for (let idx = 0; idx < 25; idx++) {
        const row = Math.floor(idx / 5) - 2;
        const col = (idx % 5) - 2;
        const padMjX = row * 0.62;
        const padMjY = col * 0.62;

        const root = new THREE.Group();
        root.position.set(-padMjY, 0.061, padMjX);
        root.add(torsoTpl.clone());

        const yawPivots: THREE.Group[] = [];
        const hipPivots: THREE.Group[] = [];
        const kneePivots: THREE.Group[] = [];

        for (let k = 0; k < 6; k++) {
          const yP = new THREE.Group();
          yP.position.set(-yawY[k], 0, yawX[k]);
          yP.rotation.y = -baseYaws[k];
          yP.add(coxaTpl.clone());

          const hP = new THREE.Group();
          hP.position.set(0, 0, 0.054);
          hP.rotation.x = defPose[1];
          hP.add(femurTpl.clone());
          yP.add(hP);

          const kP = new THREE.Group();
          kP.position.set(0, 0, 0.070);
          kP.rotation.x = defPose[2];
          kP.add(tibiaTpl.clone());
          hP.add(kP);

          root.add(yP);
          yawPivots.push(yP);
          hipPivots.push(hP);
          kneePivots.push(kP);
        }

        const isCenterHero = idx === 12;
        const padMat = new THREE.MeshBasicMaterial({
          color: isCenterHero ? 0x38bdf8 : 0x10b981,
          transparent: true,
          opacity: isCenterHero ? 0.30 : 0.22,
        });
        const pad = new THREE.Mesh(padGeom, padMat);
        pad.position.set(-padMjY, 0.0015, padMjX);

        const resetRingMat = new THREE.MeshBasicMaterial({
          color: 0xf43f5e,
          transparent: true,
          opacity: 0.0,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const resetRing = new THREE.Mesh(ringGeom, resetRingMat);
        resetRing.position.set(-padMjY, 0.004, padMjX);
        resetRing.visible = false;

        const stepGroup = new THREE.Group();
        stepGroup.position.set(-padMjY, 0, padMjX);
        stepGroup.visible = false;

        // Milestone 3: Physical Domain Randomization Props (1 distinct physical cue per row)
        const drPropGroup = new THREE.Group();
        drPropGroup.visible = false;
        let pushArrow: THREE.Group | undefined;
        const drRow = Math.floor(idx / 5);
        if (drRow === 0) {
          // Glossy wet ice pad + slip shimmer ring
          const icePad = new THREE.Mesh(
            new THREE.BoxGeometry(0.34, 0.004, 0.34),
            new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.07, metalness: 0.55, transparent: true, opacity: 0.52 })
          );
          icePad.position.set(-padMjY, 0.003, padMjX);
          drPropGroup.add(icePad);
        } else if (drRow === 1) {
          // Concrete rubble bricks scattered under the robot
          const brickMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.90, metalness: 0.05 });
          const offsets: Array<[number, number, number]> = [[-0.08, -0.06, 0.018], [0.09, -0.07, 0.022], [-0.07, 0.08, 0.016], [0.08, 0.09, 0.020]];
          for (const [ox, oz, bh] of offsets) {
            const br = new THREE.Mesh(new THREE.BoxGeometry(0.042, bh, 0.036), brickMat);
            br.position.set(-padMjY + ox, bh * 0.5, padMjX + oz);
            br.rotation.y = ox * 12;
            drPropGroup.add(br);
          }
        } else if (drRow === 2) {
          // Physical orange calibrated +250g payload weight block attached directly onto the robot lid!
          const weightBlk = new THREE.Mesh(
            new THREE.BoxGeometry(0.056, 0.024, 0.046),
            new THREE.MeshStandardMaterial({ color: 0xf97316, emissive: 0x7c2d12, emissiveIntensity: 0.45, roughness: 0.35, metalness: 0.4 })
          );
          weightBlk.position.set(0.0, 0.052, 0.0);
          weightBlk.name = 'dr_payload_block';
          weightBlk.visible = false;
          root.add(weightBlk);
        } else if (drRow === 3) {
          // 3D Force Vector Arrow for Push Disturbances
          pushArrow = new THREE.Group();
          const pMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
          const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.11, 8), pMat);
          shaft.rotation.z = Math.PI / 2;
          shaft.position.set(-0.18, 0.075, 0);
          const head = new THREE.Mesh(new THREE.ConeGeometry(0.020, 0.040, 10), pMat);
          head.rotation.z = -Math.PI / 2;
          head.position.set(-0.11, 0.075, 0);
          pushArrow.add(shaft, head);
          pushArrow.position.set(-padMjY, 0, padMjX);
          drPropGroup.add(pushArrow);
        } else {
          // Low-roof overhead tunnel beam
          const beam = new THREE.Mesh(
            new THREE.BoxGeometry(0.30, 0.016, 0.24),
            new THREE.MeshStandardMaterial({ color: 0x334155, transparent: true, opacity: 0.72, roughness: 0.6 })
          );
          beam.position.set(-padMjY, 0.135, padMjX);
          beam.add(
            new THREE.LineSegments(
              new THREE.EdgesGeometry(new THREE.BoxGeometry(0.30, 0.016, 0.24)),
              new THREE.LineBasicMaterial({ color: 0xf59e0b })
            )
          );
          drPropGroup.add(beam);
        }

        this.rlSwarmGroup.add(root, pad, resetRing, stepGroup, drPropGroup);
        this.rlCadClones.push({
          root,
          pad,
          padMat,
          resetRing,
          resetRingMat,
          stepGroup,
          drPropGroup,
          pushArrow,
          yawPivots,
          hipPivots,
          kneePivots,
          baseYaws,
          padMjX,
          padMjY,
          resetFlash: 0,
          lastStatus: 0,
        });
      }

      this.rebuildRlClimbStepBoxes();
      this.buildToolBattleScene(torsoTpl, coxaTpl, femurTpl, tibiaTpl);

      if (this.beatIdx === 14) {
        this.setRlStage(this.rlStage, Boolean(this.rlDirectorTl));
      }
    } catch (err) {
      console.warn('Failed loading hexapod_cad_compact.glb for RL swarm', err);
    }
  }

  private buildToolBattleScene(
    torsoTpl: THREE.Group,
    coxaTpl: THREE.Group,
    femurTpl: THREE.Group,
    tibiaTpl: THREE.Group
  ): void {
    const yawX = [0.064, 0.064, 0.0, 0.0, -0.064, -0.064];
    const yawY = [0.0465, -0.0465, 0.049, -0.049, 0.0465, -0.0465];
    const baseYaws = [0.418879, -0.418879, 1.570796, -1.570796, 2.722714, -2.722714];
    const defPose = [0.0, -0.558505, 1.745329];

    const spawnCadMini = (px: number, pz: number, sc: number, padHex: number) => {
      const root = new THREE.Group();
      root.position.set(px, 0.061 * sc, pz);
      root.scale.setScalar(sc);
      root.add(torsoTpl.clone());
      const yawPivots: THREE.Group[] = [];
      const hipPivots: THREE.Group[] = [];
      const kneePivots: THREE.Group[] = [];
      for (let k = 0; k < 6; k++) {
        const yP = new THREE.Group();
        yP.position.set(-yawY[k], 0, yawX[k]);
        yP.rotation.y = -baseYaws[k];
        yP.add(coxaTpl.clone());
        const hP = new THREE.Group();
        hP.position.set(0, 0, 0.054);
        hP.rotation.x = defPose[1];
        hP.add(femurTpl.clone());
        yP.add(hP);
        const kP = new THREE.Group();
        kP.position.set(0, 0, 0.070);
        kP.rotation.x = defPose[2];
        kP.add(tibiaTpl.clone());
        hP.add(kP);
        root.add(yP);
        yawPivots.push(yP);
        hipPivots.push(hP);
        kneePivots.push(kP);
      }
      const pad = new THREE.Mesh(
        new THREE.BoxGeometry(0.28 * sc, 0.003, 0.28 * sc),
        new THREE.MeshBasicMaterial({ color: padHex, transparent: true, opacity: 0.26 })
      );
      pad.position.set(px, 0.0015, pz);
      this.toolBattleGroup.add(root, pad);
      return { root, yawPivots, hipPivots, kneePivots, baseYaws };
    };

    // RIGHT SIDE (+X): PPO + MuJoCo C++ OpenMP Rollout -> 9 Parallel CAD Robots streaming to GPU Core
    const ppoPad = new THREE.Mesh(
      new THREE.BoxGeometry(0.95, 0.002, 0.95),
      new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.10 })
    );
    ppoPad.position.set(0.55, 0.001, 0);
    this.toolBattleGroup.add(ppoPad);

    const gpuHubPos = new THREE.Vector3(0.55, 0.42, 0);
    const gpuHub = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.068, 0),
      new THREE.MeshStandardMaterial({ color: 0x34d399, emissive: 0x10b981, emissiveIntensity: 0.85, roughness: 0.2, metalness: 0.5 })
    );
    gpuHub.position.copy(gpuHubPos);
    this.toolBattleGroup.add(gpuHub);

    const packetGeom = new THREE.SphereGeometry(0.011, 8, 8);
    const packetMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const px = 0.27 + r * 0.28;
        const pz = -0.28 + c * 0.28;
        const bot = spawnCadMini(px, pz, 0.62, 0x10b981);
        this.toolPpoRobots.push({ ...bot, phase: (r * 3 + c) * 0.45, homePos: new THREE.Vector3(px, 0.06, pz) });
        for (let p = 0; p < 2; p++) {
          const pkt = new THREE.Mesh(packetGeom, packetMat);
          this.toolBattleGroup.add(pkt);
          this.toolDataPackets.push({
            mesh: pkt,
            start: new THREE.Vector3(px, 0.06, pz),
            end: gpuHubPos,
            offset: ((r * 3 + c) * 0.11 + p * 0.5) % 1.0,
          });
        }
      }
    }

    // LEFT SIDE (-X): SAC / TD3 -> Single Slow Robot + Heavy Growing Replay Buffer Stack
    const sacPad = new THREE.Mesh(
      new THREE.BoxGeometry(0.75, 0.002, 0.75),
      new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.10 })
    );
    sacPad.position.set(-0.55, 0.001, 0);
    this.toolBattleGroup.add(sacPad);

    this.toolSacRobot = spawnCadMini(-0.48, 0.12, 0.92, 0xf43f5e);

    const bufGeom = new THREE.BoxGeometry(0.16, 0.036, 0.16);
    for (let b = 0; b < 8; b++) {
      const m = new THREE.Mesh(
        bufGeom,
        new THREE.MeshStandardMaterial({
          color: b > 4 ? 0xf43f5e : 0xf59e0b,
          transparent: true,
          opacity: 0.78,
          roughness: 0.35,
        })
      );
      m.position.set(-0.72, 0.02 + b * 0.042, -0.14);
      this.toolBattleGroup.add(m);
      this.toolSacBufferBlocks.push(m);
    }

    const makeLabelSprite = (
      title: string,
      subtitle: string,
      accentHex: string,
      bgHex = 'rgba(14, 14, 18, 0.92)',
      worldW = 0.34
    ): THREE.Sprite => {
      const cv = document.createElement('canvas');
      cv.width = 512;
      cv.height = 144;
      const ctx = cv.getContext('2d')!;
      ctx.fillStyle = bgHex;
      ctx.strokeStyle = accentHex;
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.roundRect(6, 6, 500, 132, 20);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#f4f4f5';
      ctx.font = 'bold 34px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(title, 256, 64);

      ctx.fillStyle = accentHex;
      ctx.font = 'bold 24px ui-monospace, monospace';
      ctx.fillText(subtitle, 256, 108);

      const tex = new THREE.CanvasTexture(cv);
      tex.colorSpace = THREE.SRGBColorSpace;
      const spr = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
      spr.scale.set(worldW, worldW * (144 / 512), 1);
      spr.renderOrder = 20;
      return spr;
    };

    // --- BEAT 3: Why MuJoCo (1:1 C Core -> Browser WASM Bridge) vs Gazebo / Isaac (Blocked Stack) ---
    const mjPad = new THREE.Mesh(
      new THREE.BoxGeometry(0.55, 0.003, 0.55),
      new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.22 })
    );
    mjPad.position.set(0.34, 0.0015, 0);
    this.mujocoBridgeGroup.add(mjPad);

    const mjWalker = spawnCadMini(0.34, 0, 1.0, 0x10b981);
    this.toolBattleGroup.remove(mjWalker.root);
    this.mujocoBridgeGroup.add(mjWalker.root);
    this.mujocoWalker = mjWalker;

    // 3D Browser Window Frame above the MuJoCo robot (instead of a vague torus)
    const browserFrame = new THREE.Mesh(
      new THREE.BoxGeometry(0.36, 0.20, 0.012),
      new THREE.MeshStandardMaterial({ color: 0x0f172a, emissive: 0x0ea5e9, emissiveIntensity: 0.2, roughness: 0.3 })
    );
    browserFrame.position.set(0.34, 0.34, 0);
    this.mujocoBridgeGroup.add(browserFrame);

    const browserLabel = makeLabelSprite('🌐 BROWSER URL (WASM)', 'MuJoCo 1:1 · Zero Install', '#34d399', 'rgba(9, 14, 22, 0.96)', 0.38);
    browserLabel.position.set(0.34, 0.34, 0.02);
    this.mujocoBridgeGroup.add(browserLabel);

    const pMeshG = new THREE.SphereGeometry(0.011, 8, 8);
    const pMeshM = new THREE.MeshBasicMaterial({ color: 0x34d399 });
    for (let i = 0; i < 10; i++) {
      const m = new THREE.Mesh(pMeshG, pMeshM);
      this.mujocoBridgeGroup.add(m);
      this.mujocoPackets.push({
        mesh: m,
        start: new THREE.Vector3(0.34, 0.08, 0),
        end: new THREE.Vector3(0.34, 0.24, 0),
        offset: i / 10,
      });
    }

    // Left: Clearly labeled Gazebo / Isaac / ROS / Docker stack + "No Browser URL" barrier
    const heavyMat = new THREE.MeshStandardMaterial({ color: 0x27272a, roughness: 0.55, metalness: 0.3 });
    const stackLayers = [
      { lbl: 'LINUX + GPU DRIVER', sub: 'Local Setup', col: '#a1a1aa' },
      { lbl: 'DOCKER CONTAINER', sub: 'Heavy Image', col: '#a1a1aa' },
      { lbl: 'ROS 2 MIDDLEWARE', sub: 'IPC / Topics', col: '#f59e0b' },
      { lbl: 'GAZEBO / ISAAC SIM', sub: 'Desktop Only', col: '#fb7185' },
    ];
    stackLayers.forEach((layer, k) => {
      const blk = new THREE.Mesh(new THREE.BoxGeometry(0.32 - k * 0.02, 0.062, 0.24 - k * 0.015), heavyMat);
      const by = 0.034 + k * 0.072;
      blk.position.set(-0.38, by, 0);
      this.mujocoBridgeGroup.add(blk);

      const spr = makeLabelSprite(layer.lbl, layer.sub, layer.col, 'rgba(18, 18, 22, 0.94)', 0.28);
      spr.position.set(-0.38, by, 0.13);
      this.mujocoBridgeGroup.add(spr);
    });

    const redBarrier = new THREE.Mesh(
      new THREE.BoxGeometry(0.018, 0.30, 0.40),
      new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.38 })
    );
    redBarrier.position.set(-0.04, 0.15, 0);
    this.mujocoBridgeGroup.add(redBarrier);

    const barrierLbl = makeLabelSprite('✕ NO WEB URL', 'Cannot Run in Browser', '#fb7185', 'rgba(30, 10, 16, 0.95)', 0.26);
    barrierLbl.position.set(-0.04, 0.33, 0);
    this.mujocoBridgeGroup.add(barrierLbl);

    // --- BEAT 4: Why build123d + Trimesh + VTK + MuJoCo (Clean 4-Stage Live Pipeline Lens on Robot) ---
    this.cadPipeWireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.72,
    });
    this.cadPipeMeshMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      roughness: 0.45,
      metalness: 0.15,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    this.cadPipeGhostMat = new THREE.MeshStandardMaterial({
      color: 0x71717a,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
    });

    // Stage 0: build123d Parametric Footprint & Spec Frame
    this.cadPipeBrepGroup = new THREE.Group();
    const makeRectOutline = (wX: number, dZ: number, y: number, col: number) => {
      const hw = wX * 0.5;
      const hd = dZ * 0.5;
      return new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(-hw, y, -hd),
          new THREE.Vector3(hw, y, -hd),
          new THREE.Vector3(hw, y, hd),
          new THREE.Vector3(-hw, y, hd),
          new THREE.Vector3(-hw, y, -hd),
        ]),
        new THREE.LineBasicMaterial({ color: col })
      );
    };
    this.cadPipeBrepGroup.add(
      makeRectOutline(0.18, 0.128, 0.004, 0x38bdf8),
      makeRectOutline(0.41, 0.40, 0.003, 0x0284c7)
    );
    const cornerPts: THREE.Vector3[] = [];
    for (const sx of [-0.09, 0.09]) {
      for (const sz of [-0.064, 0.064]) {
        cornerPts.push(new THREE.Vector3(sx, 0.004, sz), new THREE.Vector3(sx, 0.095, sz));
      }
    }
    this.cadPipeBrepGroup.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(cornerPts),
        new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65 })
      )
    );

    // Stage 1: Trimesh Watertight + CoM + Inertia Triad
    this.cadPipeTrimeshGroup = new THREE.Group();
    const comCluster = new THREE.Group();
    comCluster.name = 'trimesh-com-cluster';
    comCluster.position.set(0, 0.072, 0);
    const comSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.016, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0xf59e0b })
    );
    const makeAxis = (end: THREE.Vector3, col: number) =>
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), end]),
        new THREE.LineBasicMaterial({ color: col })
      );
    comCluster.add(
      comSphere,
      makeAxis(new THREE.Vector3(0.115, 0, 0), 0xfb7185),
      makeAxis(new THREE.Vector3(0, 0.095, 0), 0x34d399),
      makeAxis(new THREE.Vector3(0, 0, 0.115), 0x38bdf8)
    );
    const dropLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0.072, 0), new THREE.Vector3(0, 0.003, 0)]),
      new THREE.LineBasicMaterial({ color: 0xf59e0b })
    );
    dropLine.name = 'trimesh-drop-line';
    const comFloorRing = new THREE.Mesh(
      new THREE.RingGeometry(0.018, 0.025, 24),
      new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide })
    );
    comFloorRing.rotation.x = -Math.PI / 2;
    comFloorRing.position.y = 0.003;
    this.cadPipeTrimeshGroup.add(comCluster, dropLine, comFloorRing);

    // Stage 2: VTK Studio Normals Clean Floor Halo
    this.cadPipeVtkGroup = new THREE.Group();
    const vtkRing = new THREE.Mesh(
      new THREE.RingGeometry(0.245, 0.252, 48),
      new THREE.MeshBasicMaterial({ color: 0x34d399, side: THREE.DoubleSide, transparent: true, opacity: 0.6 })
    );
    vtkRing.rotation.x = -Math.PI / 2;
    vtkRing.position.y = 0.003;
    this.cadPipeVtkGroup.add(vtkRing);

    // Stage 3: MuJoCo Collision Capsules (populated from exact CAD pivots in alignWorldHelpersToCad)
    this.cadPipeMujocoGroup = new THREE.Group();

    const pipeLabels: Array<[string, string, string, string]> = [
      ['01 · build123d', 'Parametric Python CAD -> 15 STLs', '#38bdf8', 'rgba(8, 22, 34, 0.94)'],
      ['02 · Trimesh', 'Watertight Check + Inertia + GLB', '#f59e0b', 'rgba(28, 18, 6, 0.94)'],
      ['03 · VTK', 'Smooth 35° Studio Normals', '#34d399', 'rgba(8, 28, 20, 0.94)'],
      ['04 · MuJoCo', 'Fast Collision Capsules (512 Envs)', '#c084fc', 'rgba(22, 12, 34, 0.94)'],
    ];
    this.cadPipeSprites = pipeLabels.map(([t, s, c, bg]) => {
      const spr = makeLabelSprite(t, s, c, bg, 0.34);
      spr.position.set(0, 0.21, 0);
      spr.visible = false;
      this.cadPipelineGroup.add(spr);
      return spr;
    });

    this.cadPipelineGroup.add(
      this.cadPipeBrepGroup,
      this.cadPipeTrimeshGroup,
      this.cadPipeVtkGroup,
      this.cadPipeMujocoGroup
    );
  }

  private setCadPipelineStage(stage: 0 | 1 | 2 | 3, manual = false): void {
    this.cadPipeStage = stage;
    this.cadPipeTimer = 0;
    if (manual) this.cadPipeAuto = false;

    const groups = [this.cadPipeBrepGroup, this.cadPipeTrimeshGroup, this.cadPipeVtkGroup, this.cadPipeMujocoGroup];
    groups.forEach((g, idx) => {
      if (g) g.visible = idx === stage;
    });
    this.cadPipeSprites.forEach((s, idx) => {
      s.visible = idx === stage;
    });

    if (this.beatIdx === 4) {
      this.cadParts.forEach((p) => {
        p.mesh.visible = true;
        if (stage === 0) p.mesh.material = this.cadPipeWireMat;
        else if (stage === 1) p.mesh.material = this.cadPipeMeshMat;
        else if (stage === 2) p.mesh.material = p.origMaterial;
        else p.mesh.material = this.cadPipeGhostMat;
      });

      const stageCopy: Array<[string, string, string]> = [
        [
          '01 · BUILD123D (PYTHON PARAMETRIC CAD)',
          'Generates all 15 watertight B-Rep parts and exact 180×128 mm dimensions from a single Python script.',
          'cad/parts.py -> build123d B-Rep -> 15 printable STLs (0.25mm fit)',
        ],
        [
          '02 · TRIMESH (INERTIA & WATERTIGHT GATE)',
          'Verifies every triangle mesh is manifold, computes real center of mass + inertia tensors, and packs GLB.',
          'trimesh.verify_watertight() + center_mass -> exact CoM & I_xx/yy/zz',
        ],
        [
          '03 · VTK (SMOOTH 35° NORMALS & STUDIO VIEW)',
          'Crease-splits sharp mechanical edges cleanly while smoothing curved canopy and bracket shading.',
          'vtkPolyDataNormals(featureAngle=35.0) -> clean 1:1 PBR GLB skin',
        ],
        [
          '04 · MUJOCO (FAST CAPSULE PHYSICS @ 512 ENVS)',
          'Replaces heavy visual polygons with fast capsule colliders so 512 parallel robots train at thousands of FPS.',
          'model_cad_compact.xml -> 18 joint capsules + OpenMP C++ rollout',
        ],
      ];
      const [kicker, prompt, code] = stageCopy[stage];
      const dk = document.getElementById('dock-kicker');
      const dp = document.getElementById('dock-prompt-text');
      const dc = document.getElementById('dock-code-text');
      if (dk) dk.textContent = kicker;
      if (dp) dp.textContent = prompt;
      if (dc) dc.textContent = code;

      document.querySelectorAll<HTMLButtonElement>('[data-cad-pipe]').forEach((btn) => {
        const idx = parseInt(btn.dataset.cadPipe || '0', 10);
        btn.classList.toggle('green', idx === stage);
      });
    }
  }

  private rebuildRlClimbStepBoxes(): void {
    const stepBoxes = this.rlRollouts?.modes?.[2]?.stepBoxes;
    if (!stepBoxes || this.rlCadClones.length === 0) return;

    const edgeMat = new THREE.LineBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.72 });
    for (let i = 0; i < this.rlCadClones.length; i++) {
      const clone = this.rlCadClones[i];
      while (clone.stepGroup.children.length > 0) {
        const ch = clone.stepGroup.children[0] as THREE.Mesh;
        clone.stepGroup.remove(ch);
        ch.geometry?.dispose();
      }
      const boxes = stepBoxes[i] ?? [];
      for (const [cx, cy, hx, hy, h] of boxes) {
        const g = new THREE.BoxGeometry(hy * 2, h, hx * 2);
        const m = new THREE.Mesh(g, this.rlStepBoxMat);
        m.position.set(-cy, h * 0.5, cx);
        const edges = new THREE.LineSegments(new THREE.EdgesGeometry(g), edgeMat);
        m.add(edges);
        clone.stepGroup.add(m);
      }
    }
  }

  private stopRlAgentDirector(): void {
    this.rlDirectorTl?.kill();
    this.rlDirectorTl = null;
    gsap.killTweensOf(this.rlPromptTypingObj);
    const compEl = document.getElementById('rl-prompt-composer');
    const sendEl = document.getElementById('rl-prompt-send');
    if (compEl) {
      gsap.killTweensOf(compEl);
      compEl.style.opacity = '0';
      compEl.style.display = 'none';
    }
    if (sendEl) {
      gsap.killTweensOf(sendEl);
      sendEl.classList.remove('sent');
    }
    document.getElementById('rl-agent-cursors')?.classList.remove('active');
    document.getElementById('btn-rl-director')?.classList.remove('active');
    for (const st of this.rlCursorState.values()) {
      st.visible = false;
    }
  }

  private setRlCursor(id: 'reward' | 'curr' | 'gate', worldPos: THREE.Vector3 | null, tag: string): void {
    const tagEl = document.getElementById(`rl-tag-${id}`);
    if (tagEl) tagEl.textContent = tag;

    const existing = this.rlCursorState.get(id);
    if (!worldPos) {
      if (existing) existing.visible = false;
      return;
    }

    if (!existing) {
      this.rlCursorState.set(id, {
        worldPos: worldPos.clone(),
        screenX: 480,
        screenY: 320,
        visible: true,
        tag,
      });
    } else {
      existing.worldPos.copy(worldPos);
      existing.visible = true;
      existing.tag = tag;
    }
  }

  private getRlCloneWorldPos(cloneIdx: number, yOffset = 0.08, xNudge = 0): THREE.Vector3 {
    const clone = this.rlCadClones[cloneIdx];
    const out = new THREE.Vector3(xNudge, yOffset, 0);
    if (clone?.root) {
      clone.root.updateWorldMatrix(true, false);
      clone.root.getWorldPosition(out);
      out.y += yOffset;
      out.x += xNudge;
    }
    return out;
  }

  private updateRlAgentCursorsDom(): void {
    const layer = document.getElementById('rl-agent-cursors');
    const host = document.getElementById('three-stage');
    if (!layer || !host) return;

    const active = this.beatIdx === 14 && layer.classList.contains('active');
    const ids: Array<'reward' | 'curr' | 'gate'> = ['reward', 'curr', 'gate'];
    const w = host.clientWidth;
    const h = host.clientHeight;
    const inspOpen = document.getElementById('stage-side-inspector')?.classList.contains('open');
    const maxRight = inspOpen ? Math.max(320, w - 365) : w - 160;

    for (const id of ids) {
      const el = document.getElementById(`rl-cur-${id}`) as HTMLElement | null;
      if (!el) continue;
      const st = this.rlCursorState.get(id);
      if (!active || !st || !st.visible) {
        el.style.opacity = '0';
        continue;
      }

      const proj = st.worldPos.clone().project(this.camera);
      const targetX = clamp((proj.x * 0.5 + 0.5) * w, 285, maxRight);
      const targetY = clamp((-proj.y * 0.5 + 0.5) * h, 68, h - 135);
      st.screenX += (targetX - st.screenX) * 0.20;
      st.screenY += (targetY - st.screenY) * 0.20;
      el.style.transform = `translate3d(${st.screenX.toFixed(1)}px, ${st.screenY.toFixed(1)}px, 0)`;
      el.style.opacity = '1';
    }
  }

  private playRlAgentDirector(): void {
    this.stopRlAgentDirector();
    document.getElementById('btn-rl-director')?.classList.add('active');
    this.setRlStage(0, true);

    const setDock = (kicker: string, prompt: string, code: string) => {
      const dk = document.getElementById('dock-kicker');
      const dp = document.getElementById('dock-prompt-text');
      const dc = document.getElementById('dock-code-text');
      if (dk) dk.textContent = kicker;
      if (dp) dp.textContent = prompt;
      if (dc) dc.textContent = code;
    };

    const glideCam = (cx: number, cy: number, cz: number, tx = 0, ty = -0.02, tz = 0, dur = 1.0) => {
      gsap.killTweensOf(this.camera.position);
      gsap.killTweensOf(this.controls.target);
      gsap.to(this.camera.position, { x: cx, y: cy, z: cz, duration: dur, ease: 'power2.inOut' });
      gsap.to(this.controls.target, { x: tx, y: ty, z: tz, duration: dur, ease: 'power2.inOut' });
    };

    const compEl = document.getElementById('rl-prompt-composer');
    const typedEl = document.getElementById('rl-prompt-typed');
    const sendEl = document.getElementById('rl-prompt-send');
    const compStatusEl = document.getElementById('rl-comp-status');
    const cursorsEl = document.getElementById('rl-agent-cursors');

    const fullPrompt =
      'Train 5-skill PPO brain in parallel MuJoCo + BAM: diverse 25-heading walk, physical step climbing, prowl/threat, and 100% inverted self-righting. Export ~140KB fp32 MLP weights for 50 Hz Browser WASM.';

    const tl = gsap.timeline();
    this.rlDirectorTl = tl;

    // t = 0.00s: Live RL Prompt Typing over 25-Env MuJoCo Arena
    tl.call(() => {
      glideCam(1.78, 1.20, 1.88, 0, -0.02, 0, 0.85);
      cursorsEl?.classList.remove('active');
      this.setRlCursor('reward', null, '');
      this.setRlCursor('curr', null, '');
      this.setRlCursor('gate', null, '');
      setDock(
        'WAITING FOR RL TRAINING DIRECTIVE...',
        'Yusuf specifies 5 locomotion skills, BAM torque/voltage limits & compact JSON-MLP target for 50 Hz Browser WASM...',
        '// Ready to launch 512 parallel MuJoCo PPO training environments'
      );

      this.rlPromptTypingObj.len = 0;
      if (typedEl) typedEl.innerHTML = '<span class="cad-caret"></span>';
      if (sendEl) {
        sendEl.classList.remove('sent');
        sendEl.textContent = 'Send ↵';
      }
      if (compStatusEl) {
        compStatusEl.textContent = 'TYPING TRAINING SPEC...';
        compStatusEl.style.color = '#6ee7b7';
      }
      if (compEl) {
        compEl.style.display = 'flex';
        gsap.fromTo(compEl, { opacity: 0, y: 20, scale: 0.95 }, { opacity: 1, y: 0, scale: 1, duration: 0.35, ease: 'power2.out' });
      }
    }, undefined, 0.0);

    tl.to(
      this.rlPromptTypingObj,
      {
        len: fullPrompt.length,
        duration: 1.65,
        ease: 'none',
        onUpdate: () => {
          if (typedEl) {
            const count = Math.floor(this.rlPromptTypingObj.len);
            typedEl.innerHTML = `${fullPrompt.slice(0, count)}<span class="cad-caret"></span>`;
          }
        },
      },
      0.15
    );

    // t = 1.90s: Send ↵ Dispatch
    tl.call(() => {
      if (typedEl) typedEl.textContent = fullPrompt;
      if (sendEl) {
        sendEl.classList.add('sent');
        sendEl.textContent = '✓ Dispatched';
        gsap.fromTo(sendEl, { scale: 0.93 }, { scale: 1.04, duration: 0.12, yoyo: true, repeat: 1, ease: 'power2.out' });
      }
      if (compStatusEl) {
        compStatusEl.textContent = 'DISPATCHED TO 3 RL AGENTS ✓';
        compStatusEl.style.color = '#34d399';
      }
    }, undefined, 1.90);

    // t = 2.35s: Stage 0 — Parallel MuJoCo PPO Training Swarm (Falls & Auto-Resets)
    tl.call(() => {
      if (compEl) {
        gsap.to(compEl, {
          opacity: 0,
          y: 72,
          scale: 0.92,
          duration: 0.38,
          ease: 'power2.in',
          onComplete: () => {
            compEl.style.display = 'none';
          },
        });
      }
      cursorsEl?.classList.add('active');
      glideCam(1.46, 0.92, 1.56, 0, -0.02, 0, 1.05);
      this.setRlCursor('reward', this.getRlCloneWorldPos(12, 0.10), 'Asymmetric Critic -> 250D/132D Actor');
      this.setRlCursor('curr', this.getRlCloneWorldPos(6, 0.09), '20-Thread OpenMP + BAM 200Hz');
      this.setRlCursor('gate', null, '');
      setDock(
        'STAGE 01 · ASYMMETRIC PPO + 20-THREAD OPENMP (512 ENVS)',
        'Privileged Critic trains 250D/132D Actor specialists under 200 Hz BAM sag & Stribeck friction.',
        'python train_hexapod_cad_rl.py --envs 512 --mirror-loss --bam-200hz  # Early falls reset'
      );
    }, undefined, 2.35);

    // t = 5.00s: Stage 1 — policy_walk.json (25 Headings & Push Absorptions)
    tl.call(() => {
      this.setRlStage(1, true);
      glideCam(1.16, 0.72, 1.24, 0, -0.01, 0, 1.0);
      this.setRlCursor('reward', this.getRlCloneWorldPos(12, 0.10), 'Mirror Loss L↔R · Zero Limp ✓');
      this.setRlCursor('curr', this.getRlCloneWorldPos(18, 0.09), '1.35 m/s Lateral Kicks @ 150 steps');
      this.setRlCursor('gate', this.getRlCloneWorldPos(7, 0.09), 'Vx >= 0.32 m/s · SHA-256 Lock ✓');
      setDock(
        'STAGE 02 · MORPHOLOGICAL MIRROR LOSS & PUSH REFLEX',
        'Swapping L↔R joints in loss doubles convergence speed while 1.35 m/s random kicks & friction noise harden balance.',
        'loss += compute_cad_mirror_loss(s, swap_LR, flip_9x7)  # ~140KB fp32 WASM'
      );
    }, undefined, 5.00);

    // t = 7.60s: Stage 2 — policy_climb.json (Hero Close-Up + 63-pt Terrain Grid)
    tl.call(() => {
      this.setRlStage(2, true);
      glideCam(0.54, 0.36, 0.58, 0, 0.01, 0, 1.0);
      this.setRlCursor('reward', this.getRlCloneWorldPos(12, 0.11, -0.06), '63-pt ToF (±8mm Domain Rand)');
      this.setRlCursor('curr', this.getRlCloneWorldPos(12, 0.05, 0.10), 'Δz>0 Step Climb vs Δz<0 Chasm');
      this.setRlCursor('gate', this.getRlCloneWorldPos(12, 0.14, 0.04), 'policy_climb.json · Max Z 109.5mm ✓');
      setDock(
        'STAGE 03 · PERCEPTIVE STEP CLIMB + ±8MM TOF NOISE',
        'Trained with ±8mm depth jitter so real VL53L8CX sensors separate climbable steps (Δz>0) from chasms (Δz<0).',
        'train_curriculum("policy_climb.json", tof_noise_mm=8, steps_cm=[6, 8, 10])  # PASS'
      );
    }, undefined, 7.60);

    // t = 10.50s: Stage 4 — policy_righting.json (25/25 Upside-Down Self-Righting Flip!)
    tl.call(() => {
      this.setRlStage(4, true);
      glideCam(1.42, 0.88, 1.52, 0, -0.02, 0, 0.95);
      this.setRlCursor('curr', this.getRlCloneWorldPos(12, 0.10), 'action_scale=2.40 · 0.45Hz Power Clock');
      this.setRlCursor('reward', this.getRlCloneWorldPos(6, 0.09), '100% Pure PPO Ground Push ✓');
      this.setRlCursor('gate', this.getRlCloneWorldPos(18, 0.09), 'Gate: 25/25 (1.72s) · SHA-256 ✓');
      setDock(
        'STAGE 04 · SKILL SCALING & GATEKEEPER (25 / 25 RECOVERED)',
        'Righting widens action_scale to 2.40 rad & 0.45 Hz clock; Gatekeeper blocks export unless ≥90% inverted drops flip.',
        'verify_righting_policy(envs=25, min_pass=0.90)  # 25/25 PASS (1.72s) -> See Key Training Rules!'
      );
    }, undefined, 10.50);

    // t = 14.00s: Completion & Interactive Handoff
    tl.call(() => {
      this.setRlCursor('reward', null, '');
      this.setRlCursor('curr', null, '');
      this.setRlCursor('gate', null, '');
      cursorsEl?.classList.remove('active');
      document.getElementById('btn-rl-director')?.classList.remove('active');
      setDock(
        'COMPLETE · 5 VERIFIED POLICIES · REVIEW TRAINING RULES ON LEFT',
        'Review the 4 Key Training Rules on the left or switch tabs!',
        '✓ Pure PPO Specialists · 250D/132D MLP (~140 KB fp32) runs live in Browser WASM.'
      );
    }, undefined, 14.00);
  }

  private setRlStage(stage: 0 | 1 | 2 | 3 | 4 | 5, fromDirector = false): void {
    if (!fromDirector) {
      this.stopRlAgentDirector();
    }
    this.rlStage = stage;
    this.rlPlaybackTime = 0;
    this.massKg = 1.93;

    const defPose = [0.0, -0.558505, 1.745329];
    for (let i = 0; i < 18; i++) {
      this.rlHeroQPos[i] = defPose[i % 3];
      this.rlHeroPrevQPos[i] = defPose[i % 3];
    }
    this.rlHeroLastAct.fill(0);
    for (const c of this.rlCadClones) {
      c.resetFlash = 0;
      c.lastStatus = 0;
      c.stepGroup.visible = stage === 2;
      if (c.drPropGroup) c.drPropGroup.visible = stage === 5;
      const blk = c.root.getObjectByName('dr_payload_block');
      if (blk) blk.visible = stage === 5;
    }

    document.getElementById('btn-rl-director')?.classList.toggle('active', fromDirector);
    document.querySelectorAll<HTMLButtonElement>('#rl-curriculum-bar [data-rl-stage]').forEach((b) => {
      b.classList.toggle('active', parseInt(b.dataset.rlStage || '0', 10) === stage);
    });

    if (this.beatIdx === 14) {
      this.configureSideInspector(14);
      this.renderRailWidget(14);
      if (stage === 5) {
        this.activePins = [];
      } else {
        const pinTexts = [
          '✓ 25 Real MuJoCo Envs: Some Walk, Some Stumble, Falls Auto-Reset!',
          '✓ policy_walk.json: 25 Distinct Headings & Push Absorptions @ 200 Hz BAM',
          '✓ policy_climb.json: Real Physical Step Ascent + 63-pt Elevation Scanner',
          '✓ policy_prowl.json + policy_threat.json: Low Crouch vs Reared Stance',
          '✓ policy_righting.json (25/25 Flipped): Real MuJoCo Ground-Push Self-Righting',
        ];
        this.activePins = [
          { worldPos: new THREE.Vector3(0, 0.16, 0), text: pinTexts[stage], colorClass: 'green' },
          { worldPos: new THREE.Vector3(-0.62, 0.06, -0.62), text: '25 Real 1:1 CAD Clones · Verified MuJoCo + BAM Physics', colorClass: '' },
        ];
      }
      this.animateRlParallelSwarm(0);
    }
  }

  /* ---------------- BEAT & STORY CHOREOGRAPHY ---------------- */
  private goToBeat(idx: number): void {
    if (idx === 12) idx = idx >= this.beatIdx ? 13 : 11;
    this.beatIdx = clamp(idx, 0, BEATS.length - 1);
    const beat = BEATS[this.beatIdx];

    this.chapterTabs.forEach((t, i) => t.classList.toggle('active', i === beat.chapterIdx));

    const counter = document.getElementById('beat-counter');
    if (counter) counter.textContent = `${this.beatIdx + 1} / ${BEATS.length}`;
    const prog = document.getElementById('progress-fill');
    if (prog) prog.style.width = `${((this.beatIdx + 1) / BEATS.length) * 100}%`;

    const kicker = document.getElementById('rail-kicker');
    const title = document.getElementById('rail-title');
    const script = document.getElementById('rail-script');
    if (kicker) kicker.textContent = beat.kicker;
    if (title) {
      title.textContent = beat.title;
      title.classList.remove('beat-enter');
      void title.offsetWidth;
      title.classList.add('beat-enter');
    }
    if (script) {
      script.innerHTML = beat.scriptHtml;
      script.classList.remove('beat-enter');
      void script.offsetWidth;
      script.classList.add('beat-enter');
    }

    const dotsWrap = document.getElementById('rail-dots');
    if (dotsWrap) {
      dotsWrap.innerHTML = '';
      BEATS.forEach((b, bIdx) => {
        if (b.chapterIdx !== beat.chapterIdx) return;
        const dot = document.createElement('div');
        dot.className = `beat-dot${bIdx === this.beatIdx ? ' active' : ''}`;
        dot.title = b.title;
        dot.addEventListener('click', () => this.goToBeat(bIdx));
        dotsWrap.appendChild(dot);
      });
    }

    gsap.fromTo('.teleprompter-card', { opacity: 0.35, y: 8 }, { opacity: 1, y: 0, duration: 0.28, ease: 'power2.out' });

    document.getElementById('mp-stage-overlay')?.classList.toggle('active', beat.stageMode === 'multiplayer');
    document.getElementById('ww-stage-overlay')?.classList.toggle('active', beat.stageMode === 'ww-video');
    document.getElementById('sim-stage-overlay')?.classList.toggle('active', beat.stageMode === 'live-sim');

    const modeBadge = document.getElementById('stage-mode-badge');
    if (modeBadge) modeBadge.textContent = beat.badgeText;

    const dockPromptCard = document.getElementById('dock-prompt-card');
    const dockScopeCard = document.getElementById('dock-scope-card');
    if (dockPromptCard) {
      dockPromptCard.style.display = beat.stageMode === '3d' && beat.dockPrompt ? 'block' : 'none';
      const dk = document.getElementById('dock-kicker');
      const dp = document.getElementById('dock-prompt-text');
      const dc = document.getElementById('dock-code-text');
      if (dk) dk.textContent = beat.dockKicker ?? '';
      if (dp) dp.textContent = beat.dockPrompt ?? '';
      if (dc) dc.textContent = beat.dockCode ?? '';
    }
    if (dockScopeCard) {
      dockScopeCard.style.display = beat.stageMode === '3d' && beat.showScope ? 'block' : 'none';
    }

    this.renderRailWidget(this.beatIdx);
    this.updateProgressiveRepoTree(this.beatIdx);
    this.configureSideInspector(this.beatIdx);

    if (beat.stageMode === 'multiplayer') {
      this.pauseWiredWhiteMedia();
      requestAnimationFrame(() => this.playMultiplayerBuild());
    } else if (beat.stageMode === 'ww-video') {
      requestAnimationFrame(() => this.playWiredWhiteFilmFromStart());
    } else {
      this.pauseWiredWhiteMedia();
      if (beat.stageMode === 'live-sim' && !this.simIframeLoaded) {
        const iframe = document.getElementById('live-sim-iframe') as HTMLIFrameElement | null;
        if (iframe) {
          iframe.src = '/index.html';
          this.simIframeLoaded = true;
        }
      }
    }

    this.apply3dStateForBeat(this.beatIdx);
    this.syncSpeakerNotesWindow();
  }

  private configureSideInspector(bIdx: number): void {
    const insp = document.getElementById('stage-side-inspector');
    const layerBar = document.getElementById('cad-layer-bar');
    const title = document.getElementById('insp-title');
    const badge = document.getElementById('insp-badge');
    const cap = document.getElementById('insp-caption');

    if (layerBar) {
      layerBar.classList.toggle('open', bIdx === 10 || bIdx === 11);
    }
    const rlBar = document.getElementById('rl-curriculum-bar');
    if (rlBar) {
      rlBar.style.display = bIdx === 14 ? 'flex' : 'none';
    }
    const brainBar = document.getElementById('brain-focus-bar');
    if (brainBar) {
      brainBar.style.display = bIdx === 15 ? 'flex' : 'none';
    }
    if (!insp) return;

    const show = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19].includes(bIdx);
    insp.classList.toggle('open', show);
    if (!show || !title || !badge || !cap) return;

    if (bIdx === 1) {
      title.textContent = 'FROM-SCRATCH BODY FOOTPRINT';
      badge.textContent = 'DAY 1 SKELETON';
      cap.textContent = 'Inner battery/brain bay surrounded by 6 leg yaw mounts and alternating Tripod A/B triangles.';
    } else if (bIdx === 2) {
      title.textContent = 'WHY PPO VS. SAC / TD3?';
      badge.textContent = '512 PARALLEL ENVS';
      cap.textContent = 'On-policy PPO converges in minutes across parallel MuJoCo envs without heavy replay buffers.';
    } else if (bIdx === 3) {
      title.textContent = 'WHY MUJOCO VS. GAZEBO / ISAAC?';
      badge.textContent = '1:1 BROWSER WASM';
      cap.textContent = 'Same MuJoCo C core runs in Python RL and browser WASM. Isaac can stream from a GPU server; MuJoCo WASM runs locally in the browser with no server.';
    } else if (bIdx === 4) {
      title.textContent = 'BUILD123D · TRIMESH · VTK · MUJOCO';
      badge.textContent = '1 PYTHON SCRIPT';
      cap.textContent = 'build123d builds B-Rep STLs, Trimesh checks inertia & exports GLB, VTK computes 35° normals, MuJoCo runs 512 envs.';
    } else if (bIdx === 5) {
      title.textContent = 'TRIPOD (3+3) VS. WAVE (5+1)';
      badge.textContent = '2.0× FASTER';
      cap.textContent = 'Tripod keeps 3 legs in a static support triangle at all times while moving 2× faster than Wave.';
    } else if (bIdx === 6) {
      title.textContent = '2D PLANAR IK & LEVER ARM';
      badge.textContent = '3-DOF LEG';
      cap.textContent = 'Law of Cosines solves Hip & Knee angles directly from target foot position.';
    } else if (bIdx === 7) {
      title.textContent = 'ANALYTIC IK VS. JACOBIAN IK';
      badge.textContent = '<0.05 ms · 0 LOOP';
      cap.textContent = 'Closed-form trigonometry runs deterministically with zero iterative Jacobian singularities.';
    } else if (bIdx === 9) {
      title.textContent = 'FEMUR TORQUE vs 2.94 Nm CAP';
      badge.textContent = `${this.massKg.toFixed(2)} kg`;
      cap.textContent = 'Above 2.89 kg, tripod climb torque exceeds the STS3215 limit and buckles the 3D legs.';
    } else if (bIdx === 10 || bIdx === 11) {
      title.textContent = 'PARAMETRIC CAD VERIFIER';
      badge.textContent = this.cadBuildPhase >= 10 ? '15 STLs PASS ✓' : 'build123d · VTK';
      cap.textContent = '1 Python script assembles & verifies all 15 watertight STLs + MuJoCo XML.';
    } else if (bIdx === 12 || bIdx === 13) {
      title.textContent = bIdx === 12 ? 'CHECK #1: TOF LEG CLEARANCE' : 'CHECK #2: SHA-256 CONTRACT GATE';
      badge.textContent = bIdx === 12 ? (this.visorFixed ? 'CLEARED ✓' : 'LEG IN FOV') : this.axisBugActive ? 'HASH FAIL!' : 'SHA-256 ✓';
      cap.textContent =
        bIdx === 12
          ? '±6° front visor shroud + FK leg masking keeps front leg L1 out of the ToF corridor.'
          : 'verifyPolicyIntegrity() hashes robot.yaml + weights so mismatched geometry never loads.';
    } else if (bIdx === 14) {
      const mStats = this.rlRollouts?.modes?.[this.rlStage === 5 ? 1 : this.rlStage]?.stats;
      const modeBadges = [
        mStats ? `RESETS: ${mStats.resets ?? 9} · ${mStats.uprightPct ?? 96.8}% OK` : '25 ENVS · FALL & RESET',
        'policy_walk.json · 25 Headings',
        mStats ? `MAX Z: ${mStats.maxZMm ?? 109.5} mm` : 'policy_climb.json · Steps',
        'prowl + threat (.json)',
        mStats ? `${mStats.recoveredCount ?? 25}/25 FLIPPED (${mStats.fastestFlipSec ?? 1.72}s)` : 'policy_righting.json',
        'DOMAIN RAND · SIM2SIM',
      ];
      const policyCaps = [
        '25 parallel MuJoCo + BAM envs: converged agents walk cleanly while noisy agents trip, fall, and auto-reset!',
        'policy_walk.json across 25 distinct headings + lateral push disturbances absorbed live.',
        'policy_climb.json climbing real MuJoCo step boxes using the terrain height scanner.',
        'Odd envs run policy_threat.json (reared guard) alongside even envs running policy_prowl.json crouch.',
        'policy_righting.json: all 25 inverted robots push off the floor and flip upright onto 6 feet.',
        'Domain Randomization: wet floors (μ=0.35), rubble, ±15% payload & 20–40 ms UART lag -> Sim-to-Sim verified (hardware pending).',
      ];
      title.textContent = 'REAL MUJOCO + JSON-MLP';
      badge.textContent = modeBadges[this.rlStage];
      cap.textContent = policyCaps[this.rlStage];
    } else if (bIdx === 15) {
      title.textContent = 'TWO-BRAIN + SENSOR LOOP';
      badge.textContent = '10Hz ↔ 50Hz';
      cap.textContent = 'Upper Brain (10Hz ToF SLAM + A*) streams velocity & 63-pt height grid to Lower Brain (50Hz PPO → 200Hz BAM).';
    } else if (bIdx === 16) {
      title.textContent = '63-PT UNDER-BELLY GRID';
      badge.textContent = 'NO BELLY SENSOR';
      cap.textContent = 'Front 2× 8×8 ToF + IMU scan ahead and scroll 63 terrain heights beneath the empty X-Ray belly.';
    } else if (bIdx === 17) {
      title.textContent = 'SIDE TOF FK LEG MASK';
      badge.textContent = 'sensor_filter.ts';
      cap.textContent = 'Canopy Side ToF rejects <0.07m raised L1/L2 self-hits via FK + 3-sample median while keeping the real 0.23m wall.';
    } else if (bIdx === 19) {
      title.textContent = 'TAKE-HOME 6-STEP BLUEPRINT';
      badge.textContent = '6/6 READY';
      cap.textContent = '1. Skeleton & IK -> 2. WiredWhite -> 3. Python CAD -> 4. Sim Checks -> 5. PPO + SLAM -> 6. WASM.';
    }
  }

  private updateProgressiveRepoTree(bIdx: number): void {
    const items = Array.from(document.querySelectorAll<HTMLElement>('#repo-tree-list .repo-item'));
    const progLbl = document.getElementById('repo-progress-lbl');
    const miniCur = document.getElementById('dock-mini-cursor');
    const dock = document.getElementById('progressive-repo-dock');
    if (items.length === 0) return;

    const unlockThresholds = [0, 5, 8, 10, 14, 18];
    let builtCount = 0;
    let activeRowIdx = 0;

    items.forEach((el, i) => {
      const unlocked = bIdx >= (unlockThresholds[i] ?? 0);
      el.classList.toggle('built', unlocked);
      if (unlocked) {
        builtCount++;
        activeRowIdx = i;
      }
      el.classList.remove('current');
    });

    const activeEl = items[activeRowIdx];
    activeEl?.classList.add('current');
    if (progLbl) progLbl.textContent = `${builtCount} / ${items.length} built`;

    if (miniCur && dock && activeEl && BEATS[bIdx]?.stageMode === '3d') {
      const dRect = dock.getBoundingClientRect();
      const rRect = activeEl.getBoundingClientRect();
      const tx = Math.max(24, rRect.left - dRect.left + rRect.width * 0.55);
      const ty = Math.max(18, rRect.top - dRect.top + rRect.height * 0.5);
      gsap.killTweensOf(miniCur);
      gsap.fromTo(
        miniCur,
        { x: tx + 45, y: ty - 18, opacity: 0, scale: 0.85 },
        {
          x: tx,
          y: ty,
          opacity: 1,
          scale: 1,
          duration: 0.42,
          ease: 'back.out(1.6)',
          onComplete: () => {
            gsap.to(miniCur, { opacity: 0, delay: 0.9, duration: 0.35 });
          },
        }
      );
    }
  }

  private renderRailWidget(bIdx: number): void {
    const host = document.getElementById('rail-widget');
    if (!host) return;
    host.innerHTML = '';

    if (bIdx === 0) {
      host.innerHTML = `
        <div class="widget-title">Interactive Build Trigger</div>
        <button class="btn-action" id="w-replay-mp">▶ Replay Multiplayer Folder Build</button>
        <div style="font-size:12px; color:var(--muted); line-height:1.45;">
          Watch the 3 cursors drag and drop files directly into the 4 project folders.
        </div>
      `;
      document.getElementById('w-replay-mp')?.addEventListener('click', () => this.playMultiplayerBuild());
      return;
    }

    if (bIdx === 2) {
      host.innerHTML = `
        <div class="widget-title">Why PPO (vs. SAC / TD3)</div>
        <div style="font-size:12px; color:var(--muted); line-height:1.45;">
          Left: 1 slow SAC/TD3 robot writing a giant Replay Buffer. Right: 512 parallel PPO envs streaming directly into GPU CUDA.
        </div>
        <button class="btn-action green" id="w-tool-replay">↺ Replay 3D Training Race</button>
      `;
      document.getElementById('w-tool-replay')?.addEventListener('click', () => {
        this.toolBattleTime = 0;
      });
      return;
    }

    if (bIdx === 3) {
      host.innerHTML = `
        <div class="widget-title">Why MuJoCo (vs. Gazebo / Isaac)</div>
        <div style="font-size:12px; color:var(--muted); line-height:1.45;">
          One C physics kernel runs 512 RL bots in Python AND compiles to WebAssembly so everyone tests it live in a browser.
        </div>
        <div class="btn-grid-2" style="margin-top:4px;">
          <button class="btn-action green" id="w-mj-cam-bridge">Bridge View</button>
          <button class="btn-action" id="w-mj-cam-top">Top Parity</button>
        </div>
      `;
      document.getElementById('w-mj-cam-bridge')?.addEventListener('click', () => {
        gsap.to(this.camera.position, { x: 0.2, y: 0.72, z: 1.38, duration: 0.65, ease: 'power2.inOut' });
        gsap.to(this.controls.target, { x: 0.0, y: 0.06, z: 0.0, duration: 0.65, ease: 'power2.inOut' });
      });
      document.getElementById('w-mj-cam-top')?.addEventListener('click', () => {
        gsap.to(this.camera.position, { x: 0.0, y: 1.55, z: 0.45, duration: 0.65, ease: 'power2.inOut' });
        gsap.to(this.controls.target, { x: 0.0, y: 0.04, z: 0.0, duration: 0.65, ease: 'power2.inOut' });
      });
      return;
    }

    if (bIdx === 4) {
      host.innerHTML = `
        <div class="widget-title">Pipeline Stage Lens</div>
        <div class="btn-grid-2">
          <button class="btn-action ${this.cadPipeStage === 0 ? 'green' : ''}" data-cad-pipe="0">01 build123d</button>
          <button class="btn-action ${this.cadPipeStage === 1 ? 'green' : ''}" data-cad-pipe="1">02 Trimesh</button>
          <button class="btn-action ${this.cadPipeStage === 2 ? 'green' : ''}" data-cad-pipe="2">03 VTK</button>
          <button class="btn-action ${this.cadPipeStage === 3 ? 'green' : ''}" data-cad-pipe="3">04 MuJoCo</button>
        </div>
        <button class="btn-action ${this.cadPipeAuto ? 'orange' : ''}" id="w-cad-pipe-auto">
          ${this.cadPipeAuto ? '⏸ Pause Auto-Cycle' : '▶ Auto-Cycle 4 Stages'}
        </button>
      `;
      host.querySelectorAll<HTMLButtonElement>('[data-cad-pipe]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const idx = clamp(parseInt(btn.dataset.cadPipe || '0', 10), 0, 3) as 0 | 1 | 2 | 3;
          this.setCadPipelineStage(idx, true);
          this.renderRailWidget(4);
        });
      });
      document.getElementById('w-cad-pipe-auto')?.addEventListener('click', () => {
        this.cadPipeAuto = !this.cadPipeAuto;
        this.cadPipeTimer = 0;
        this.renderRailWidget(4);
      });
      return;
    }

    if (bIdx === 1 || bIdx === 5) {
      host.innerHTML = `
        <div class="widget-title">From-Scratch Blueprint Controls</div>
        <button class="btn-action ${this.showCadOverlayOnSkeleton ? 'orange' : 'green'}" id="w-toggle-skin">
          ${this.showCadOverlayOnSkeleton ? '📐 Show Pure Stick Skeleton (Day 1)' : '👁️ X-Ray Preview Final CAD Shell'}
        </button>
        <div class="btn-grid-2">
          <button class="btn-action ${this.tripodMode === 'A' ? 'green' : ''}" id="w-tripod-a">Hold Tripod A</button>
          <button class="btn-action ${this.tripodMode === 'B' ? 'orange' : ''}" id="w-tripod-b">Hold Tripod B</button>
        </div>
        <button class="btn-action ${this.tripodMode === 'auto' ? 'green' : ''}" id="w-tripod-auto">▶ Auto-Step 3D Tripod Gait</button>
        ${bIdx === 5
          ? `<div style="margin-top:6px; border:1px solid var(--border-hi); border-radius:8px; overflow:hidden; background:#09090b;">
                <div style="font-family:var(--mono); font-size:10px; color:var(--dim); padding:5px 8px; display:flex; justify-content:space-between; border-bottom:1px solid var(--border);">
                  <span>REAL SCALE: 40×40 CM · 1.93 KG</span>
                  <span style="color:var(--accent);">PIZZA BOX / CAT CLASS</span>
                </div>
                <img src="/assets/webinar/hexapod_scale_comparison.jpg" alt="Hexapod 40x40cm Scale Comparison" style="width:100%; display:block; cursor:pointer;" onclick="window.open(this.src, '_blank')" title="Click to view full screen" />
              </div>`
          : ''
        }
      `;
      document.getElementById('w-toggle-skin')?.addEventListener('click', () => {
        this.showCadOverlayOnSkeleton = !this.showCadOverlayOnSkeleton;
        this.apply3dStateForBeat(bIdx);
        this.renderRailWidget(bIdx);
      });
      document.getElementById('w-tripod-a')?.addEventListener('click', () => {
        this.tripodMode = 'A';
        this.renderRailWidget(bIdx);
      });
      document.getElementById('w-tripod-b')?.addEventListener('click', () => {
        this.tripodMode = 'B';
        this.renderRailWidget(bIdx);
      });
      document.getElementById('w-tripod-auto')?.addEventListener('click', () => {
        this.tripodMode = 'auto';
        this.renderRailWidget(bIdx);
      });
      return;
    }

    if (bIdx === 6 || bIdx === 7) {
      host.innerHTML = `
        <div class="widget-title">Touch The Math — Live 3D Leg IK</div>
        <div class="control-row">
          <div class="control-label"><span>1. Coxa Yaw (θ₁)</span><strong id="w-yaw-lbl">${Math.round(this.ikYawDeg)}°</strong></div>
          <input type="range" id="w-yaw-slider" min="-35" max="35" value="${this.ikYawDeg}" />
        </div>
        <div class="control-row">
          <div class="control-label"><span>2. Foot Reach X</span><strong id="w-reach-lbl">${Math.round(this.ikReachMm)} mm</strong></div>
          <input type="range" id="w-reach-slider" min="85" max="205" value="${this.ikReachMm}" />
        </div>
        <div class="control-row">
          <div class="control-label"><span>3. Foot Height Z</span><strong id="w-lift-lbl">${Math.round(this.ikLiftMm)} mm</strong></div>
          <input type="range" id="w-lift-slider" min="-115" max="25" value="${this.ikLiftMm}" />
        </div>
        <button class="btn-action ${this.ikAutoCycle ? 'green' : ''}" id="w-ik-cycle">
          ${this.ikAutoCycle ? '⏸ Pause Auto-Step Cycle' : '▶ Auto-Step 3D Leg Cycle'}
        </button>
        <div id="w-ik-angles" style="font-family:var(--mono); font-size:11.5px; color:var(--ink-soft);"></div>
      `;
      const ySlider = document.getElementById('w-yaw-slider') as HTMLInputElement | null;
      const rSlider = document.getElementById('w-reach-slider') as HTMLInputElement | null;
      const lSlider = document.getElementById('w-lift-slider') as HTMLInputElement | null;
      const syncIk = () => {
        this.ikAutoCycle = false;
        if (ySlider) this.ikYawDeg = parseFloat(ySlider.value);
        if (rSlider) this.ikReachMm = parseFloat(rSlider.value);
        if (lSlider) this.ikLiftMm = parseFloat(lSlider.value);
        const yl = document.getElementById('w-yaw-lbl');
        const rl = document.getElementById('w-reach-lbl');
        const ll = document.getElementById('w-lift-lbl');
        if (yl) yl.textContent = `${Math.round(this.ikYawDeg)}°`;
        if (rl) rl.textContent = `${Math.round(this.ikReachMm)} mm`;
        if (ll) ll.textContent = `${Math.round(this.ikLiftMm)} mm`;
        this.applyLiveIkToL1();
      };
      ySlider?.addEventListener('input', syncIk);
      rSlider?.addEventListener('input', syncIk);
      lSlider?.addEventListener('input', syncIk);
      document.getElementById('w-ik-cycle')?.addEventListener('click', () => {
        this.ikAutoCycle = !this.ikAutoCycle;
        this.renderRailWidget(bIdx);
      });
      this.applyLiveIkToL1();
      return;
    }

    if (bIdx === 8) {
      host.innerHTML = `
        <div class="widget-title">Unified WiredWhite Film Chapters</div>
        <button class="btn-action ${this.wwChapterIdx === 0 ? 'green' : ''}" data-w-ww-chapter="0">1. ▶ Prompt (0:00)</button>
        <button class="btn-action ${this.wwChapterIdx === 1 ? 'orange' : ''}" data-w-ww-chapter="1">2. ⚡ WiredWhite Solver (0:08)</button>
        <button class="btn-action ${this.wwChapterIdx === 2 ? 'green' : ''}" data-w-ww-chapter="2">3. 🤖 Agent Builds BAM (0:23)</button>
        <button class="btn-action ${this.wwChapterIdx === 3 ? 'green' : ''}" data-w-ww-chapter="3">4. 📊 Calculator Check (0:30)</button>
        <a class="btn-action" href="https://wiredwhite.com/calcs/18-dof-hexapod-servo-torque-bam-dynamics-power-distribution-calculator/" target="_blank" rel="noopener" style="text-decoration:none;">🔗 Open Live WiredWhite Calc ↗</a>
        <div style="font-size:11.5px; color:var(--muted); line-height:1.45; margin-top:4px;">
          All 4 stages play continuously in one video — or click any chapter to jump straight to that moment.
        </div>
      `;
      host.querySelectorAll<HTMLButtonElement>('[data-w-ww-chapter]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const ch = parseInt(btn.dataset.wWwChapter || '0', 10);
          this.seekWiredWhiteChapter(ch);
        });
      });
      return;
    }

    if (bIdx === 9) {
      host.innerHTML = `
        <div class="widget-title">BAM v2 Twin Duel · Thermal &amp; Lag</div>
        <div class="control-row">
          <div class="control-label"><span>Robot Total Mass</span><strong id="w-mass-lbl">${this.massKg.toFixed(2)} kg</strong></div>
          <input type="range" id="w-mass-slider" min="1.40" max="3.80" step="0.02" value="${this.massKg}" />
        </div>
        <div class="control-row">
          <div class="control-label"><span>UART Motor Lag</span><strong id="w-lag-lbl">${this.bamLagMs} ms</strong></div>
          <input type="range" id="w-bam-lag" min="0" max="40" step="2" value="${this.bamLagMs}" />
        </div>
        <div class="control-row">
          <div class="control-label"><span>3S LiPo Bus Voltage</span><strong id="w-volt-lbl">${this.bamVoltageV.toFixed(1)} V</strong></div>
          <input type="range" id="w-bam-volt" min="10.2" max="12.6" step="0.1" value="${this.bamVoltageV}" />
        </div>
        <div class="btn-grid-2">
          <button class="btn-action green" id="w-mass-safe">1.93 kg (Safe)</button>
          <button class="btn-action orange" id="w-mass-stall">3.40 kg (Stall)</button>
        </div>
        <button class="btn-action ${this.bamShowGhost ? 'green' : ''}" id="w-bam-ghost" style="margin-top:4px;">
          ${this.bamShowGhost ? '✓ Ideal 0ms Ghost Twin: ON' : 'Ideal 0ms Ghost Twin: OFF'}
        </button>
        <div id="w-mass-verdict" style="font-family:var(--mono); font-size:12px; padding-top:2px;"></div>
      `;
      const mSlider = document.getElementById('w-mass-slider') as HTMLInputElement | null;
      const lagSlider = document.getElementById('w-bam-lag') as HTMLInputElement | null;
      const vSlider = document.getElementById('w-bam-volt') as HTMLInputElement | null;
      const updateMass = (val: number) => {
        this.massKg = val;
        if (mSlider) mSlider.value = val.toFixed(2);
        const lbl = document.getElementById('w-mass-lbl');
        if (lbl) lbl.textContent = `${val.toFixed(2)} kg`;
        this.update3dMassLoad();
        this.updateWiredWhiteKPIs();
      };
      mSlider?.addEventListener('input', () => updateMass(parseFloat(mSlider.value)));
      lagSlider?.addEventListener('input', () => {
        this.bamLagMs = parseInt(lagSlider.value, 10);
        const lbl = document.getElementById('w-lag-lbl');
        if (lbl) lbl.textContent = `${this.bamLagMs} ms`;
      });
      vSlider?.addEventListener('input', () => {
        this.bamVoltageV = parseFloat(vSlider.value);
        const lbl = document.getElementById('w-volt-lbl');
        if (lbl) lbl.textContent = `${this.bamVoltageV.toFixed(1)} V`;
        this.update3dMassLoad();
      });
      document.getElementById('w-mass-safe')?.addEventListener('click', () => {
        this.bamLagMs = 20;
        this.bamVoltageV = 12.0;
        if (lagSlider) lagSlider.value = '20';
        if (vSlider) vSlider.value = '12.0';
        updateMass(1.93);
        this.renderRailWidget(9);
      });
      document.getElementById('w-mass-stall')?.addEventListener('click', () => {
        this.bamLagMs = 40;
        this.bamVoltageV = 10.4;
        if (lagSlider) lagSlider.value = '40';
        if (vSlider) vSlider.value = '10.4';
        updateMass(3.40);
        this.renderRailWidget(9);
      });
      document.getElementById('w-bam-ghost')?.addEventListener('click', () => {
        this.bamShowGhost = !this.bamShowGhost;
        if (this.bamGhostGroup) this.bamGhostGroup.visible = this.bamShowGhost;
        this.renderRailWidget(9);
      });
      updateMass(this.massKg);
      // Auto sweep 1.93 -> 3.40 kg so the robot visibly sags and turns red without clicking.
      const sweep = { v: 1.93 };
      updateMass(1.93);
      const sweepTw = gsap.to(sweep, {
        v: 3.4, duration: 2.4, ease: 'sine.inOut', yoyo: true, repeat: -1, repeatDelay: 1.6, delay: 1.2,
        onUpdate: () => {
          if (this.beatIdx !== 9) { sweepTw.kill(); return; }
          this.bamVoltageV = 12.0 - ((sweep.v - 1.93) / 1.47) * 1.6;
          if (vSlider) vSlider.value = this.bamVoltageV.toFixed(1);
          updateMass(sweep.v);
        },
      });
      const stopSweep = () => sweepTw.kill();
      [mSlider, lagSlider, vSlider].forEach((el) => el?.addEventListener('pointerdown', stopSweep));
      ['w-mass-safe', 'w-mass-stall'].forEach((id) => document.getElementById(id)?.addEventListener('pointerdown', stopSweep));
      return;
    }

    if (bIdx === 10 || bIdx === 11) {
      host.innerHTML = `
        <div class="widget-title">Parametric Agent CAD Builder</div>
        <button class="btn-action green" id="w-agent-build-play">▶ Replay Cinematic Agent Assembly</button>
        <button class="btn-action" id="w-snap-play">⚡ Quick 5-Layer Snap Sequence</button>
        <div class="btn-grid-2">
          <button class="btn-action" data-wstage="exploded">0. Explode All</button>
          <button class="btn-action" data-wstage="base">1. Base Deck</button>
          <button class="btn-action" data-wstage="electronics">2. LiPo + BEC</button>
          <button class="btn-action" data-wstage="servos">3. 18× Servos</button>
          <button class="btn-action" data-wstage="legs">4. 6× Legs</button>
          <button class="btn-action" data-wstage="top">5. Top &amp; Visor</button>
        </div>
      `;
      document.getElementById('w-agent-build-play')?.addEventListener('click', () => this.playCadAgentAssembly());
      document.getElementById('w-snap-play')?.addEventListener('click', () => this.playSnapSequence());
      host.querySelectorAll<HTMLButtonElement>('[data-wstage]').forEach((b) => {
        b.addEventListener('click', () => this.snapToStage(b.dataset.wstage as any));
      });
      return;
    }

    if (bIdx === 12) {
      host.innerHTML = `
        <div class="widget-title">Pre-Print Check #1: Front ToF Cone</div>
        <button class="btn-action ${this.visorFixed ? 'green' : 'orange'}" id="w-visor-fix">
          ${this.visorFixed ? '✓ ±6° Visor Shroud + FK Mask Active' : '🔧 Apply ±6° Visor Shroud (Clear FOV)'}
        </button>
        <div style="font-size:12px; color:var(--muted); line-height:1.45;">
          A wide unshrouded front ToF cone can catch L1 during forward swing. Toggle the ±6° CAD visor shroud + FK leg masking to clear the path.
        </div>
      `;
      document.getElementById('w-visor-fix')?.addEventListener('click', () => {
        this.visorFixed = !this.visorFixed;
        this.applyVisorFixState();
        this.configureSideInspector(bIdx);
        this.renderRailWidget(bIdx);
      });
      return;
    }

    if (bIdx === 13) {
      host.innerHTML = `
        <div class="widget-title">Pre-Print Check #2: SHA-256 Contract</div>
        <div class="btn-grid-2">
          <button class="btn-action ${this.axisBugActive ? 'orange' : ''}" id="w-axis-bug">⚠️ Simulate Axis Drift</button>
          <button class="btn-action ${!this.axisBugActive ? 'green' : ''}" id="w-axis-fix">✓ SHA-256 Locked</button>
        </div>
        <div style="font-size:12px; color:var(--muted); line-height:1.45;">
          Simulate a joint-axis mismatch to see why verifyPolicyIntegrity() hashes robot.yaml and policy weights before loading.
        </div>
      `;
      document.getElementById('w-axis-bug')?.addEventListener('click', () => {
        this.axisBugActive = true;
        this.applyAxisBugState();
        this.configureSideInspector(bIdx);
        this.renderRailWidget(bIdx);
      });
      document.getElementById('w-axis-fix')?.addEventListener('click', () => {
        this.axisBugActive = false;
        this.applyAxisBugState();
        this.configureSideInspector(bIdx);
        this.renderRailWidget(bIdx);
      });
      return;
    }

    if (bIdx === 14) {
      host.innerHTML = `
        <div class="widget-title">Real MuJoCo + BAM Rollouts (25 Envs)</div>
        <button class="btn-action green" id="w-rl-director">▶ Replay Cinematic RL Training</button>
        <button class="btn-action ${this.rlStage === 0 ? 'green' : ''}" data-wrl="0">00 Training Swarm (Fall &amp; Reset)</button>
        <div class="btn-grid-2">
          <button class="btn-action ${this.rlStage === 1 ? 'green' : ''}" data-wrl="1">1. Walk (25 Headings)</button>
          <button class="btn-action ${this.rlStage === 2 ? 'orange' : ''}" data-wrl="2">2. Climb (Steps)</button>
          <button class="btn-action ${this.rlStage === 3 ? 'green' : ''}" data-wrl="3">3. Prowl &amp; Threat</button>
          <button class="btn-action ${this.rlStage === 4 ? 'orange' : ''}" data-wrl="4">4. Righting (Flip)</button>
        </div>
        <button class="btn-action ${this.rlStage === 5 ? 'green' : ''}" data-wrl="5" style="margin-top:2px;">5. Domain Rand (Physical Props)</button>
        ${this.rlStage === 5 ? '<button class="btn-action orange" id="w-rl-push" style="margin-top:2px;">⚡ Push Arena Robots!</button>' : ''}
        <button class="btn-action" id="w-rl-restart" style="margin-top:2px;">↺ Restart 5s MuJoCo Rollout Clip</button>
        <div class="btn-grid-2" style="margin-top:2px;">
          <button class="btn-action" id="w-rl-cam-arena">🏟️ Full 25-Env Arena</button>
          <button class="btn-action" id="w-rl-cam-hero">🔍 Hero + 63-pt Grid</button>
        </div>
        <div style="margin-top:6px; padding:8px 10px; border-radius:8px; background:#0d0d12; border:1px solid var(--border); font-size:11px; line-height:1.5; color:var(--ink-soft);">
          <div style="font-family:var(--mono); font-size:9.5px; color:#7dd3fc; font-weight:700; margin-bottom:3px;">KEY TRAINING RULES (WATCH OUT FOR):</div>
          <div>• <strong style="color:#6ee7b7;">Mirror Loss (L↔R):</strong> 2× faster, zero limp</div>
          <div>• <strong style="color:#7dd3fc;">Asymmetric PPO:</strong> Sim critic → 250D/132D actor</div>
          <div>• <strong style="color:#fdba74;">Domain Rand:</strong> Wet μ=0.35, ±15% mass &amp; 20–40ms lag</div>
          <div>• <strong style="color:#d8b4fe;">Auto Gatekeeper:</strong> Sim2Sim Checked &amp; SHA-256</div>
        </div>
      `;
      document.getElementById('w-rl-director')?.addEventListener('click', () => this.playRlAgentDirector());
      document.getElementById('w-rl-push')?.addEventListener('click', () => {
        this.rlPushPulse = 1.0;
      });
      host.querySelectorAll<HTMLButtonElement>('[data-wrl]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const st = parseInt(btn.dataset.wrl || '0', 10) as 0 | 1 | 2 | 3 | 4 | 5;
          this.setRlStage(st);
        });
      });
      document.getElementById('w-rl-restart')?.addEventListener('click', () => {
        this.rlPlaybackTime = 0;
        for (const c of this.rlCadClones) c.resetFlash = 0;
        this.animateRlParallelSwarm(0);
      });
      document.getElementById('w-rl-cam-arena')?.addEventListener('click', () => {
        gsap.to(this.camera.position, { x: 1.58, y: 1.04, z: 1.68, duration: 0.75, ease: 'power2.inOut' });
        gsap.to(this.controls.target, { x: 0, y: -0.02, z: 0, duration: 0.75, ease: 'power2.inOut' });
      });
      document.getElementById('w-rl-cam-hero')?.addEventListener('click', () => {
        gsap.to(this.camera.position, { x: 0.44, y: 0.28, z: 0.46, duration: 0.75, ease: 'power2.inOut' });
        gsap.to(this.controls.target, { x: 0, y: -0.01, z: 0, duration: 0.75, ease: 'power2.inOut' });
      });
      return;
    }

    if (bIdx === 15) {
      host.innerHTML = `
        <div class="widget-title">Two-Brain &amp; Sensor Architecture</div>
        <button class="btn-action green" id="w-brain-tour">▶ Replay Two-Brain &amp; Sensor Tour</button>
        <div class="btn-grid-2">
          <button class="btn-action ${this.brainScenario === 'wall' ? 'green' : ''}" id="w-sc-wall">🧱 Wall Avoid (A*)</button>
          <button class="btn-action ${this.brainScenario === 'step' ? 'orange' : ''}" id="w-sc-step">🪜 6 cm Step (Climb)</button>
        </div>
        <button class="btn-action ${this.brainScenario === 'lidar' ? 'orange' : ''}" id="w-sc-lidar">⚖️ Compare +220g Heavy LiDAR</button>
        <div style="margin-top:6px; padding:8px 10px; border-radius:8px; background:#0d0d12; border:1px solid var(--border); font-size:11px; line-height:1.5; color:var(--ink-soft);">
          <div style="font-family:var(--mono); font-size:9.5px; color:#7dd3fc; font-weight:700; margin-bottom:3px;">SENSOR FILTER (sensor_filter.ts):</div>
          <div>• <strong style="color:#6ee7b7;">3-Sample Median:</strong> rejects 1-frame multipath/leg spikes</div>
          <div>• <strong style="color:#7dd3fc;">Zero Wall Lag:</strong> real approaching walls pass immediately</div>
          <div>• <strong style="color:#fdba74;">Clean Bus:</strong> feeds 10 Hz SLAM + 63-pt terrain grid</div>
        </div>
      `;
      document.getElementById('w-brain-tour')?.addEventListener('click', () => this.playTwoBrainTour());
      document.getElementById('w-sc-wall')?.addEventListener('click', () => {
        this.stopTwoBrainTour();
        this.setTwoBrainScenario('wall');
      });
      document.getElementById('w-sc-step')?.addEventListener('click', () => {
        this.stopTwoBrainTour();
        this.setTwoBrainScenario('step');
      });
      document.getElementById('w-sc-lidar')?.addEventListener('click', () => {
        this.stopTwoBrainTour();
        this.setTwoBrainScenario('lidar');
      });
      return;
    }

    if (bIdx === 16) {
      host.innerHTML = `
        <div class="widget-title">63-pt Under-Belly Projection</div>
        <button class="btn-action ${this.xrayBellyEnabled ? 'green' : ''}" id="w-xray-toggle">
          ${this.xrayBellyEnabled ? '✓ X-Ray Glass Belly: ON' : 'X-Ray Glass Belly: OFF'}
        </button>
        <div class="btn-grid-2">
          <button class="btn-action ${this.fkObstacleKind === 'step' ? 'orange' : ''}" id="w-send-step">+ Send 6cm Step</button>
          <button class="btn-action ${this.fkObstacleKind === 'gap' ? 'orange' : ''}" id="w-send-gap">+ Send 9cm Gap</button>
        </div>
        <div style="margin-top:6px; padding:8px 10px; border-radius:8px; background:#0d0d12; border:1px solid var(--border); font-size:11px; line-height:1.5; color:var(--ink-soft);">
          <div style="font-family:var(--mono); font-size:9.5px; color:#7dd3fc; font-weight:700; margin-bottom:3px;">WHY NO BELLY SENSOR?</div>
          <div>• <strong style="color:#fda4af;">Underside Kept Clean:</strong> mud &amp; sharp steps smash belly ToFs</div>
          <div>• <strong style="color:#6ee7b7;">Odom Memory:</strong> Front 8×8 ToF + IMU scroll ΔZ [-0.22,+0.35]m under feet</div>
        </div>
      `;
      document.getElementById('w-xray-toggle')?.addEventListener('click', () => {
        this.xrayBellyEnabled = !this.xrayBellyEnabled;
        this.applyCadVisualOverride('xray-belly');
        this.renderRailWidget(16);
      });
      document.getElementById('w-send-step')?.addEventListener('click', () => {
        this.fkObstacleKind = 'step';
        this.fkObstacleX = 0.42;
        this.renderRailWidget(16);
      });
      document.getElementById('w-send-gap')?.addEventListener('click', () => {
        this.fkObstacleKind = 'gap';
        this.fkObstacleX = 0.42;
        this.renderRailWidget(16);
      });
      return;
    }

    if (bIdx === 17) {
      host.innerHTML = `
        <div class="widget-title">Side ToF FK Mask (L1 &amp; L2)</div>
        <button class="btn-action ${this.fkMaskEnabled ? 'green' : 'orange'}" id="w-fk-toggle">
          ${this.fkMaskEnabled ? '✓ FK Leg Mask: ON (0.23m Wall)' : '! FK Leg Mask: OFF (Red Ghost Wall)'}
        </button>
        <button class="btn-action ${this.fkHighLiftDemo ? 'green' : ''}" id="w-fk-lift">
          ${this.fkHighLiftDemo ? '✓ High-Lift Climb Accent: ON' : 'High-Lift Climb Accent: OFF'}
        </button>
        <div style="margin-top:6px; padding:8px 10px; border-radius:8px; background:#0d0d12; border:1px solid var(--border); font-size:11px; line-height:1.5; color:var(--ink-soft);">
          <div style="font-family:var(--mono); font-size:9.5px; color:#7dd3fc; font-weight:700; margin-bottom:3px;">SENSOR_FILTER.TS RULE (LIVE):</div>
          <div>• <strong style="color:#fdba74;">Trigger:</strong> hip[L1] &lt; -0.55 or hip[L2] &lt; -0.55 rad</div>
          <div>• <strong style="color:#fda4af;">Reject Drop:</strong> rawDist &lt; 0.14 m &amp;&amp; Δ &gt; 0.09 m</div>
          <div>• <strong style="color:#6ee7b7;">Median-3:</strong> keeps real 0.23 m wall locked</div>
        </div>
      `;
      document.getElementById('w-fk-toggle')?.addEventListener('click', () => {
        this.fkMaskEnabled = !this.fkMaskEnabled;
        this.renderRailWidget(17);
      });
      document.getElementById('w-fk-lift')?.addEventListener('click', () => {
        this.fkHighLiftDemo = !this.fkHighLiftDemo;
        this.renderRailWidget(17);
      });
      return;
    }

    if (bIdx === 18) {
      host.innerHTML = `
        <div class="widget-title">Live Demo Hotkeys (Click Sim First)</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:6px; font-family:var(--mono); font-size:11.5px;">
          <div style="padding:7px; border-radius:7px; background:#141418; border:1px solid var(--border);"><strong style="color:var(--steel);">[F]</strong> ToF Laser Rays</div>
          <div style="padding:7px; border-radius:7px; background:#141418; border:1px solid var(--border);"><strong style="color:var(--sage);">[G]</strong> 2D SLAM Map</div>
          <div style="padding:7px; border-radius:7px; background:#141418; border:1px solid var(--border);"><strong style="color:var(--accent);">[J]</strong> 18-Joint Lab</div>
          <div style="padding:7px; border-radius:7px; background:#141418; border:1px solid var(--border);"><strong style="color:var(--ink);">[W/A/S/D]</strong> Drive</div>
        </div>
        <a href="/" target="_blank" class="btn-action" style="text-decoration:none; margin-top:4px;">↗ Open Simulator in Full Tab</a>
      `;
      return;
    }

    host.innerHTML = '';
    host.style.display = 'none';
  }

  /* ---------------- 3D STATE TRANSFORMS PER BEAT ---------------- */
  private apply3dStateForBeat(bIdx: number): void {
    if (!this.robotRoot || this.cadParts.length === 0) return;

    this.snapTl?.kill();
    this.stopCadAgentAssembly();
    this.stopRlAgentDirector();
    this.stopTwoBrainTour();
    const beat = BEATS[bIdx];

    if (this.cadDimGroup) {
      this.cadDimGroup.visible = bIdx === 10 || bIdx === 11;
    }

    if (beat.camPos && beat.camTarget) {
      gsap.to(this.camera.position, {
        x: beat.camPos[0],
        y: beat.camPos[1],
        z: beat.camPos[2],
        duration: 0.85,
        ease: 'power2.inOut',
      });
      gsap.to(this.controls.target, {
        x: beat.camTarget[0],
        y: beat.camTarget[1],
        z: beat.camTarget[2],
        duration: 0.85,
        ease: 'power2.inOut',
      });
    }

    const isSkeletonBeat = bIdx === 1 || bIdx === 5;
    if (this.skeletonGroup) {
      this.skeletonGroup.visible = isSkeletonBeat || bIdx === 6 || bIdx === 7;
    }

    this.tripodGroup.visible = bIdx === 5;
    if (this.toolBattleGroup) {
      this.toolBattleGroup.visible = bIdx === 2;
      if (bIdx === 2) this.toolBattleTime = 0;
    }
    if (this.mujocoBridgeGroup) {
      this.mujocoBridgeGroup.visible = bIdx === 3;
    }
    if (this.cadPipelineGroup) {
      this.cadPipelineGroup.visible = bIdx === 4;
    }
    // Hide main robotRoot when multi-robot/comparison arenas are active (Beats 2, 3, 14)
    this.robotRoot.visible = bIdx !== 2 && bIdx !== 3 && bIdx !== 14;
    if (this.rlSwarmGroup) {
      this.rlSwarmGroup.visible = bIdx === 14;
    }
    if (this.twoBrainGroup) {
      this.twoBrainGroup.visible = bIdx === 15 || bIdx === 16 || bIdx === 17;
    }
    if (this.bamGhostGroup) {
      this.bamGhostGroup.visible = bIdx === 9 && this.bamShowGhost;
    }
    this.applyCadVisualOverride('normal');
    if (this.tofFanGroup) {
      this.tofFanGroup.visible = bIdx === 12;
    }
    this.torqueRingMeshes.forEach((m) => (m.visible = bIdx === 9));
    if (bIdx !== 8 && bIdx !== 9) {
      this.massKg = 1.93;
    }
    this.controls.autoRotate = bIdx === 1 || bIdx === 4 || bIdx === 19;
    this.controls.autoRotateSpeed = bIdx === 4 ? 0.55 : 1.0;

    const sumOverlay = document.getElementById('summary-apple-overlay');
    if (sumOverlay) sumOverlay.style.display = bIdx === 19 ? 'block' : 'none';
    const repoHud = document.getElementById('progressive-repo-dock');
    if (repoHud) repoHud.style.display = bIdx === 19 || bIdx === 9 ? 'none' : '';
    const sideInsp = document.getElementById('stage-side-inspector');
    if (sideInsp) sideInsp.style.display = bIdx === 19 ? 'none' : '';

    gsap.killTweensOf(this.robotRoot.position);
    this.robotRoot.position.y = this.robotBaseY;
    this.robotRoot.position.z = 0;
    this.robotRoot.rotation.set(-Math.PI / 2, 0, 0);

    const isolateL1 = bIdx === 6 || bIdx === 7;
    const isExploded = bIdx === 10;

    const cyanMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.3, metalness: 0.2, emissive: 0x072f49 });
    const orangeMat = new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.3, metalness: 0.2, emissive: 0x431407 });
    const greenMat = new THREE.MeshStandardMaterial({ color: 0x10b981, roughness: 0.3, metalness: 0.2, emissive: 0x052e16 });
    const ghostMat = new THREE.MeshStandardMaterial({
      color: 0x71717a,
      transparent: true,
      opacity: isSkeletonBeat ? (this.showCadOverlayOnSkeleton ? 0.22 : 0.03) : 0.11,
      depthWrite: false,
    });

    this.cadParts.forEach((p) => {
      gsap.killTweensOf(p.mesh.position);
      if (isSkeletonBeat) {
        p.mesh.visible = this.showCadOverlayOnSkeleton;
        p.mesh.material = ghostMat;
      } else {
        p.mesh.visible = true;
        if (isolateL1) {
          if (p.legIdx !== 0) {
            p.mesh.material = ghostMat;
          } else if (p.name.startsWith('133_') || p.name.startsWith('134_') || p.name.startsWith('135_')) {
            // Keep L1's own split servos & passive horns in their crisp authentic dark/gold materials!
            p.mesh.material = p.origMaterial;
          } else if (p.legSegment === 'coxa') {
            p.mesh.material = cyanMat;
          } else if (p.legSegment === 'femur') {
            p.mesh.material = orangeMat;
          } else {
            p.mesh.material = greenMat;
          }
        } else {
          p.mesh.material = p.origMaterial;
        }
      }

      const targetPos = isExploded ? p.explodedPos : p.basePos;
      p.mesh.position.copy(targetPos);
      p.mesh.quaternion.identity();
    });

    this.resetAllLegJoints();
    this.ikAutoCycle = bIdx === 6 || bIdx === 7;
    this.activePins = [];

    if (bIdx === 1) {
      this.activePins = [
        { worldPos: this.cadMmToWorld(new THREE.Vector3(0, 0, 92)), text: 'Step 1: Battery/Brain Bay', colorClass: '' },
        { worldPos: this.cadMmToWorld(LEG_PIVOT_SPECS[0].yawOriginMm.clone()), text: 'Step 2: 6 Hip Mounts', colorClass: 'orange' },
        { worldPos: this.cadMmToWorld(LEG_PIVOT_SPECS[0].kneeOriginMm.clone()), text: 'Step 3: 3-DOF Stick Legs', colorClass: 'green' },
      ];
    } else if (bIdx === 2) {
      this.activePins = [
        { worldPos: new THREE.Vector3(0.55, 0.42, 0.0), text: '✓ PPO: Parallel GPU Envs', colorClass: 'green' },
        { worldPos: new THREE.Vector3(-0.55, 0.22, -0.12), text: '🐢 SAC: Heavy Replay Buffer', colorClass: 'rose' },
      ];
    } else if (bIdx === 3) {
      this.activePins = [
        { worldPos: new THREE.Vector3(0.32, 0.36, 0.0), text: '✓ MuJoCo → Browser WASM (1:1)', colorClass: 'green' },
        { worldPos: new THREE.Vector3(-0.36, 0.28, 0.0), text: '✕ Gazebo / Isaac (No Web URL)', colorClass: 'rose' },
      ];
    } else if (bIdx === 4) {
      this.activePins = [];
      this.cadPipeAuto = true;
      this.setCadPipelineStage(0, false);
    } else if (bIdx === 5) {
      this.activePins = [
        { worldPos: this.cadMmToWorld(LEG_PIVOT_SPECS[0].kneeOriginMm.clone()), text: 'L1 (+24° Front Mount)', colorClass: 'green' },
        { worldPos: this.cadMmToWorld(LEG_PIVOT_SPECS[2].kneeOriginMm.clone()), text: 'L2 (+90° Mid)', colorClass: 'orange' },
        { worldPos: this.cadMmToWorld(LEG_PIVOT_SPECS[4].kneeOriginMm.clone()), text: 'L3 (+156° Rear Mount)', colorClass: 'green' },
      ];
    } else if (bIdx === 6 || bIdx === 7) {
      this.applyLiveIkToL1();
    } else if (bIdx === 9) {
      this.update3dMassLoad();
    } else if (bIdx === 14) {
      this.playRlAgentDirector();
    } else if (bIdx === 10) {
      this.playCadAgentAssembly();
    } else if (bIdx === 11) {
      this.playSnapSequence();
    } else if (bIdx === 12) {
      this.applyVisorFixState();
    } else if (bIdx === 13) {
      this.applyAxisBugState();
    } else if (bIdx === 15) {
      this.playTwoBrainTour();
    } else if (bIdx === 16) {
      this.enterGrid63Beat();
    } else if (bIdx === 17) {
      this.enterSideFkMaskBeat();
    }
  }

  private enterGrid63Beat(): void {
    if (this.brainUpperCore) this.brainUpperCore.visible = false;
    if (this.brainLowerCore) this.brainLowerCore.visible = false;
    if (this.brainUpperSpr) this.brainUpperSpr.visible = false;
    if (this.brainLowerSpr) this.brainLowerSpr.visible = false;
    for (const guide of this.brainPacketGuides) guide.visible = false;
    for (const pkt of this.brainPackets) pkt.mesh.visible = false;
    if (this.brainAstarLine) this.brainAstarLine.visible = false;
    if (this.brainCeilRays) this.brainCeilRays.visible = false;
    if (this.brainCeilRing) this.brainCeilRing.visible = false;
    if (this.brainGoalRing) this.brainGoalRing.visible = false;
    if (this.brainLidarGhost) this.brainLidarGhost.visible = false;
    if (this.brainWallMesh) this.brainWallMesh.visible = false;
    if (this.brainStepMesh) this.brainStepMesh.visible = false;
    if (this.brainFrustumLines) this.brainFrustumLines.visible = false;
    if (this.brainHeightRisers) this.brainHeightRisers.visible = false;
    if (this.brainSideLeftRay) this.brainSideLeftRay.visible = false;
    if (this.brainSideRightRay) this.brainSideRightRay.visible = false;
    if (this.brainWallHitDot) this.brainWallHitDot.visible = false;
    if (this.brainGridInst) this.brainGridInst.visible = true;
    if (this.brainGridWireframe) this.brainGridWireframe.visible = true;
    if (this.brainFkGroup) this.brainFkGroup.visible = true;
    if (this.fkMotionTicks) this.fkMotionTicks.visible = true;
    if (this.fkPassObstacle) this.fkPassObstacle.visible = true;
    if (this.fkGhostWall) this.fkGhostWall.visible = false;
    if (this.fkCapsuleMesh) this.fkCapsuleMesh.visible = false;
    if (this.fkCapsuleMeshL1) this.fkCapsuleMeshL1.visible = false;
    this.fkObstacleX = 0.36;
    this.activePins = [];
    this.applyCadVisualOverride('xray-belly');
  }

  private enterSideFkMaskBeat(): void {
    if (this.brainUpperCore) this.brainUpperCore.visible = false;
    if (this.brainLowerCore) this.brainLowerCore.visible = false;
    if (this.brainUpperSpr) this.brainUpperSpr.visible = false;
    if (this.brainLowerSpr) this.brainLowerSpr.visible = false;
    for (const guide of this.brainPacketGuides) guide.visible = false;
    for (const pkt of this.brainPackets) pkt.mesh.visible = false;
    if (this.brainAstarLine) this.brainAstarLine.visible = false;
    if (this.brainCeilRays) this.brainCeilRays.visible = false;
    if (this.brainCeilRing) this.brainCeilRing.visible = false;
    if (this.brainGoalRing) this.brainGoalRing.visible = false;
    if (this.brainLidarGhost) this.brainLidarGhost.visible = false;
    if (this.brainWallMesh) {
      this.brainWallMesh.position.x = 0.06;
      this.brainWallMesh.visible = true;
    }
    if (this.brainStepMesh) this.brainStepMesh.visible = false;
    if (this.brainFrustumLines) this.brainFrustumLines.visible = false;
    if (this.brainHeightRisers) this.brainHeightRisers.visible = false;
    if (this.brainSideLeftRay) this.brainSideLeftRay.visible = false;
    if (this.brainSideRightRay) this.brainSideRightRay.visible = false;
    if (this.brainWallHitDot) this.brainWallHitDot.visible = false;
    if (this.brainGridInst) this.brainGridInst.visible = false;
    if (this.brainGridWireframe) this.brainGridWireframe.visible = false;
    if (this.brainFkGroup) this.brainFkGroup.visible = true;
    if (this.fkMotionTicks) this.fkMotionTicks.visible = false;
    if (this.fkPassObstacle) this.fkPassObstacle.visible = false;
    if (this.fkGhostWall) this.fkGhostWall.visible = false;
    this.beat17TofFilter.reset();
    this.beat17RawHist.fill(0.23);
    this.beat17FiltHist.fill(0.23);
    this.beat17HistHead = 0;
    this.beat17SampleAccum = 0;
    this.beat17FilteredOutM = 0.23;
    this.activePins = [];
    this.applyCadVisualOverride('side-fk-focus');
  }

  private applyLiveIkToL1(): void {
    const lC = 54;
    const lF = 70;
    const lT = 92;
    const rPlanar = Math.max(12, this.ikReachMm - lC);
    const d = clamp(Math.hypot(rPlanar, this.ikLiftMm), 24, lF + lT - 2);
    const cosKnee = clamp((lF * lF + lT * lT - d * d) / (2 * lF * lT), -1, 1);
    const tibiaDeg = -((Math.PI - Math.acos(cosKnee)) * 180) / Math.PI;
    const alpha = Math.atan2(this.ikLiftMm, rPlanar);
    const cosBeta = clamp((lF * lF + d * d - lT * lT) / (2 * lF * d), -1, 1);
    const femurDeg = ((alpha + Math.acos(cosBeta)) * 180) / Math.PI;

    const angBox = document.getElementById('w-ik-angles');
    if (angBox) {
      angBox.textContent = `Coxa: ${Math.round(this.ikYawDeg)}°  |  Femur: ${femurDeg.toFixed(0)}°  |  Tibia: ${tibiaDeg.toFixed(0)}°`;
    }

    const dYawRad = (this.ikYawDeg * Math.PI) / 180;
    const dHipRad = ((femurDeg - 32.0) * Math.PI) / 180;
    const dKneeRad = ((tibiaDeg - -100.0) * Math.PI) / 180;

    this.setLegJointAngles(0, dYawRad, dHipRad, dKneeRad);

    const spec = LEG_PIVOT_SPECS[0];
    if (spec && (this.beatIdx === 6 || this.beatIdx === 7)) {
      const pHipMm = spec.hipOriginMm.clone().applyMatrix4(this.tmpMatCoxa);
      const pKneeMm = spec.kneeOriginMm.clone().applyMatrix4(this.tmpMatFemur);
      const pFootMm = spec.footTipRestMm.clone().applyMatrix4(this.tmpMatTibia);

      this.activePins = [
        {
          worldPos: this.cadMmToWorld(pHipMm),
          text: `1. Coxa 54mm (Yaw ${Math.round(this.ikYawDeg)}°)`,
          colorClass: '',
        },
        {
          worldPos: this.cadMmToWorld(pKneeMm),
          text: `2. Femur 70mm (Hip ${femurDeg.toFixed(0)}°)`,
          colorClass: 'orange',
        },
        {
          worldPos: this.cadMmToWorld(pFootMm),
          text: `3. Tibia 92mm (Knee ${tibiaDeg.toFixed(0)}°)`,
          colorClass: 'green',
        },
      ];
    }
  }

  private update3dMassLoad(): void {
    const effectiveCap = 2.94 * (this.bamVoltageV / 12.0);
    const peakTau = (this.massKg / 1.88) * 1.91;
    const overloaded = peakTau > effectiveCap;
    const verdict = document.getElementById('w-mass-verdict');
    if (verdict) {
      verdict.style.color = overloaded ? '#fda4af' : '#6ee7b7';
      verdict.textContent = overloaded
        ? `Peak: ${peakTau.toFixed(2)} N·m > ${effectiveCap.toFixed(2)} N·m (STALL!)`
        : `Peak: ${peakTau.toFixed(2)} N·m ≤ ${effectiveCap.toFixed(2)} N·m (SAFE)`;
    }

    const col = overloaded ? 0xf43f5e : peakTau > effectiveCap * 0.8 ? 0xf59e0b : 0x10b981;
    this.torqueRingMeshes.forEach((m) => {
      (m.material as THREE.MeshBasicMaterial).color.setHex(col);
      const sc = clamp(peakTau / 2.2, 0.75, 1.45);
      m.scale.setScalar(sc);
    });

    const sagDrop = -clamp((this.massKg - 1.4) / 2.4, 0, 1) * 0.024;
    this.torqueRingMeshes.forEach((m, k) => {
      if (this.torqueRingBaseY[k] !== undefined) {
        m.position.y = this.torqueRingBaseY[k] + sagDrop;
      }
    });

    if (this.beatIdx === 9) {
      this.applyCadVisualOverride('thermal-bam', peakTau / Math.max(0.5, effectiveCap));
      const over = Math.max(0, peakTau / effectiveCap - 0.8);
      if (this.robotRoot) this.robotRoot.position.y = this.robotBaseY + sagDrop * 1.2 + (overloaded ? Math.sin(performance.now() * 0.06) * 0.0025 : 0) - over * 0.01;
    }

    const badge = document.getElementById('insp-badge');
    if (badge && this.beatIdx === 9) badge.textContent = `${this.massKg.toFixed(2)} kg · ${this.bamVoltageV.toFixed(1)}V`;
    this.activePins = [];
  }

  private stopCadAgentAssembly(): void {
    this.cadAssemblyTl?.kill();
    this.cadAssemblyTl = null;
    this.cadActiveLegIdx = -1;
    gsap.killTweensOf(this.cadPromptTypingObj);
    const compEl = document.getElementById('cad-prompt-composer');
    const sendEl = document.getElementById('cad-prompt-send');
    if (compEl) {
      gsap.killTweensOf(compEl);
      compEl.style.opacity = '0';
      compEl.style.display = 'none';
    }
    if (sendEl) {
      gsap.killTweensOf(sendEl);
      sendEl.classList.remove('sent');
    }
    this.cadParts.forEach((p) => {
      gsap.killTweensOf(p.mesh.position);
      gsap.killTweensOf(p.mesh.scale);
      p.mesh.scale.setScalar(1);
      p.mesh.material = p.origMaterial;
    });
    document.getElementById('cad-agent-cursors')?.classList.remove('active');
    for (const st of this.cadCursorState.values()) {
      st.visible = false;
    }
    if (this.cadScanRing) {
      gsap.killTweensOf(this.cadScanRing.position);
      gsap.killTweensOf(this.cadScanRing.scale);
      this.cadScanRing.visible = false;
    }
  }

  private setCadCursor(id: 'architect' | 'arms' | 'verify', worldPos: THREE.Vector3 | null, tag: string): void {
    const tagEl = document.getElementById(`cad-tag-${id}`);
    if (tagEl) tagEl.textContent = tag;

    const existing = this.cadCursorState.get(id);
    if (!worldPos) {
      if (existing) existing.visible = false;
      return;
    }

    if (!existing) {
      this.cadCursorState.set(id, {
        worldPos: worldPos.clone(),
        screenX: 480,
        screenY: 320,
        visible: true,
        tag,
      });
    } else {
      existing.worldPos.copy(worldPos);
      existing.visible = true;
      existing.tag = tag;
    }
  }

  private updateCadAgentCursorsDom(): void {
    const layer = document.getElementById('cad-agent-cursors');
    const host = document.getElementById('three-stage');
    if (!layer || !host) return;

    const active = (this.beatIdx === 10 || this.beatIdx === 11) && layer.classList.contains('active');
    const ids: Array<'architect' | 'arms' | 'verify'> = ['architect', 'arms', 'verify'];
    const w = host.clientWidth;
    const h = host.clientHeight;
    const inspOpen = document.getElementById('stage-side-inspector')?.classList.contains('open');
    const maxRight = inspOpen ? Math.max(320, w - 365) : w - 160;

    for (const id of ids) {
      const el = document.getElementById(`cad-cur-${id}`) as HTMLElement | null;
      if (!el) continue;
      const st = this.cadCursorState.get(id);
      if (!active || !st || !st.visible) {
        el.style.opacity = '0';
        continue;
      }

      const proj = st.worldPos.clone().project(this.camera);
      const targetX = clamp((proj.x * 0.5 + 0.5) * w, 285, maxRight);
      const targetY = clamp((-proj.y * 0.5 + 0.5) * h, 68, h - 135);
      st.screenX += (targetX - st.screenX) * 0.22;
      st.screenY += (targetY - st.screenY) * 0.22;
      el.style.transform = `translate3d(${st.screenX.toFixed(1)}px, ${st.screenY.toFixed(1)}px, 0)`;
      el.style.opacity = '1';
    }
  }

  private playCadAgentAssembly(): void {
    if (!this.robotRoot || this.cadParts.length === 0) return;

    this.snapTl?.kill();
    this.stopCadAgentAssembly();

    document.querySelectorAll<HTMLButtonElement>('[data-stage-pill]').forEach((p) => {
      p.classList.toggle('active', p.dataset.stagePill === 'agent-build');
    });

    const cursorsEl = document.getElementById('cad-agent-cursors');
    cursorsEl?.classList.add('active');

    this.cadBuildPhase = 0;
    this.cadLegsMounted = [false, false, false, false, false, false];
    this.cadActiveLegIdx = -1;
    this.cadMeshesMounted = 0;
    this.controls.autoRotate = false;
    this.activePins = [];

    if (this.cadDimGroup) this.cadDimGroup.visible = true;

    const inspBadge = document.getElementById('insp-badge');
    if (inspBadge) inspBadge.textContent = 'ASSEMBLING...';

    // Stage all 136 meshes off-stage at expanded trajectory vectors in wireframe holo mode
    const spawnPosMap = new Map<CadPartRecord, THREE.Vector3>();
    this.cadParts.forEach((p) => {
      p.mesh.visible = false;
      p.mesh.quaternion.identity();
      const dir = p.explodedPos.clone().sub(p.basePos);
      const spawn = p.basePos.clone().addScaledVector(dir, 1.45);
      spawnPosMap.set(p, spawn);
      p.mesh.position.copy(spawn);
      if (this.cadHolomat) p.mesh.material = this.cadHolomat;
    });

    const setDockTelemetry = (kicker: string, prompt: string, code: string) => {
      const dk = document.getElementById('dock-kicker');
      const dp = document.getElementById('dock-prompt-text');
      const dc = document.getElementById('dock-code-text');
      if (dk) dk.textContent = kicker;
      if (dp) dp.textContent = prompt;
      if (dc) dc.textContent = code;
    };

    const animatePartBatch = (parts: CadPartRecord[], staggerStep = 0.015, dur = 0.56, extraDelayFn?: (p: CadPartRecord) => number) => {
      parts.forEach((p, idx) => {
        const delay = (extraDelayFn ? extraDelayFn(p) : idx * staggerStep);
        const spawn = spawnPosMap.get(p) ?? p.explodedPos;
        p.mesh.position.copy(spawn);
        p.mesh.scale.setScalar(0.86);
        p.mesh.visible = true;
        if (this.cadHolomat) p.mesh.material = this.cadHolomat;

        gsap.to(p.mesh.scale, {
          x: 1,
          y: 1,
          z: 1,
          duration: dur * 0.72,
          delay,
          ease: 'power2.out',
        });

        gsap.to(p.mesh.position, {
          x: p.basePos.x,
          y: p.basePos.y,
          z: p.basePos.z,
          duration: dur,
          delay,
          ease: 'back.out(1.22)',
          onComplete: () => {
            this.cadMeshesMounted = Math.min(this.cadParts.length, this.cadMeshesMounted + 1);
            if (this.cadLockMat) {
              p.mesh.material = this.cadLockMat;
              gsap.delayedCall(0.12, () => {
                if (this.beatIdx === 10 || this.beatIdx === 11) {
                  p.mesh.material = p.origMaterial;
                }
              });
            } else {
              p.mesh.material = p.origMaterial;
            }
          },
        });
      });
    };

    const sweepScanRing = (cx: number, cy: number, zStart: number, zEnd: number, radiusScale: number, duration: number) => {
      if (!this.cadScanRing) return;
      gsap.killTweensOf(this.cadScanRing.position);
      gsap.killTweensOf(this.cadScanRing.scale);
      this.cadScanRing.position.set(cx, cy, zStart);
      this.cadScanRing.scale.setScalar(radiusScale);
      this.cadScanRing.visible = true;
      gsap.to(this.cadScanRing.position, { z: zEnd, duration, ease: 'power1.inOut' });
    };

    const glideCam = (cx: number, cy: number, cz: number, tx = 0, ty = 0.015, tz = 0, dur = 1.1) => {
      gsap.to(this.camera.position, { x: cx, y: cy, z: cz, duration: dur, ease: 'power2.inOut' });
      gsap.to(this.controls.target, { x: tx, y: ty, z: tz, duration: dur, ease: 'power2.inOut' });
    };

    const baseParts = this.cadParts.filter((p) => p.layer === 'base');
    const elecParts = this.cadParts.filter((p) => p.layer === 'electronics');
    const torsoServos = this.cadParts.filter((p) => p.layer === 'servos' && p.legIdx < 0);
    const topParts = this.cadParts.filter((p) => p.layer === 'top');

    const tl = gsap.timeline();
    this.cadAssemblyTl = tl;

    const compEl = document.getElementById('cad-prompt-composer');
    const typedEl = document.getElementById('cad-prompt-typed');
    const sendEl = document.getElementById('cad-prompt-send');
    const compStatusEl = document.getElementById('cad-comp-status');
    const fullPrompt =
      'Build 180×128mm PETG hexapod CAD from 1.93kg BAM v2 spec: ESP32-S3 pins, Waveshare STEP, LiPo XT60, 6× VL53L8CX (incl. top-lid ceiling ToF), cable channels & 15 watertight STLs.';

    // t = 0.00s: Live Prompt Typing over Empty 3D Blueprint Grid
    tl.call(() => {
      glideCam(0.64, 0.42, 0.64, 0, 0.02, 0, 0.75);
      cursorsEl?.classList.remove('active');
      this.setCadCursor('architect', null, '');
      this.setCadCursor('arms', null, '');
      this.setCadCursor('verify', null, '');
      this.activePins = [
        { worldPos: this.cadMmToWorld(new THREE.Vector3(0, -82, 18)), text: 'Chassis Spec: 180.0 × 128.0 mm', colorClass: '' },
      ];
      setDockTelemetry(
        'WAITING FOR PROMPT DISPATCH...',
        'Yusuf types physical CAD constraints & BAM v2 1.93kg hardware tolerances directly into the Antigravity CAD Agent...',
        '// Ready to dispatch parametric directive to build123d + STEP + Trimesh + VTK pipeline'
      );

      this.cadPromptTypingObj.len = 0;
      if (typedEl) typedEl.innerHTML = '<span class="cad-caret"></span>';
      if (sendEl) {
        sendEl.classList.remove('sent');
        sendEl.textContent = 'Send ↵';
      }
      if (compStatusEl) {
        compStatusEl.textContent = 'TYPING DIRECTIVE...';
        compStatusEl.style.color = '#7dd3fc';
      }
      if (compEl) {
        compEl.style.display = 'flex';
        gsap.fromTo(compEl, { opacity: 0, y: 20, scale: 0.95 }, { opacity: 1, y: 0, scale: 1, duration: 0.35, ease: 'power2.out' });
      }
    }, undefined, 0.0);

    tl.to(
      this.cadPromptTypingObj,
      {
        len: fullPrompt.length,
        duration: 1.65,
        ease: 'none',
        onUpdate: () => {
          if (typedEl) {
            const count = Math.floor(this.cadPromptTypingObj.len);
            typedEl.innerHTML = `${fullPrompt.slice(0, count)}<span class="cad-caret"></span>`;
          }
        },
      },
      0.15
    );

    // t = 1.90s: Click Send ↵ & Dispatch to 3 Agents
    tl.call(() => {
      if (typedEl) typedEl.textContent = fullPrompt;
      if (sendEl) {
        sendEl.classList.add('sent');
        sendEl.textContent = '✓ Dispatched';
        gsap.fromTo(sendEl, { scale: 0.93 }, { scale: 1.04, duration: 0.12, yoyo: true, repeat: 1, ease: 'power2.out' });
      }
      if (compStatusEl) {
        compStatusEl.textContent = 'DISPATCHED TO 3 AGENTS ✓';
        compStatusEl.style.color = '#34d399';
      }
    }, undefined, 1.90);

    // t = 2.35s: Composer Glides Down to Bottom Dock & Agents Take Over Stage
    tl.call(() => {
      if (compEl) {
        gsap.to(compEl, {
          opacity: 0,
          y: 72,
          scale: 0.92,
          duration: 0.38,
          ease: 'power2.in',
          onComplete: () => {
            compEl.style.display = 'none';
          },
        });
      }
      cursorsEl?.classList.add('active');
      setDockTelemetry(
        'YUSUF · PARAMETRIC CAD PROMPT',
        `"${fullPrompt}"`,
        'python -m cad.build_hexapod --preset compact  # 1.93kg · ESP32-S3 + Waveshare STEP + 6× ToF'
      );
      this.setCadCursor('architect', this.cadMmToWorld(new THREE.Vector3(0, 0, 42)), 'Parsing WiredWhite spec...');
      this.setCadCursor('verify', this.cadMmToWorld(new THREE.Vector3(96, -55, 18)), 'Calibrating 180×128mm');
    }, undefined, 2.35);

    // t = 2.70s: Phase 1 — Base Deck & Skid Rails
    tl.call(() => {
      this.cadBuildPhase = 1;
      glideCam(0.50, 0.26, 0.52, 0, 0.0, 0, 1.05);
      animatePartBatch(baseParts, 0.025, 0.58);
      sweepScanRing(0, 0, 10, 56, 0.92, 0.85);
      this.setCadCursor('architect', this.cadMmToWorld(new THREE.Vector3(0, 0, 32)), 'Extruding 00_chassis_lower');
      this.setCadCursor('verify', this.cadMmToWorld(new THREE.Vector3(92, -60, 22)), '180×128mm Deck · 0.25mm tol ✓');
      setDockTelemetry(
        'STAGE 01 · PARAMETRIC BASE DECK',
        'build123d extrudes lower deck, M3 nut traps, and dual bottom skid rails around battery bay.',
        'chassis = build_base_deck(len_mm=180.0, wid_mm=128.0, tol=0.25)  # ✓ Watertight'
      );
      this.activePins = [
        { worldPos: this.cadMmToWorld(new THREE.Vector3(0, -68, 20)), text: '01 Base Deck · 180 × 128 mm ✓', colorClass: 'green' },
      ];
    }, undefined, 2.70);

    // t = 4.00s: Phase 2 — 3S LiPo + 5V UBEC + ESP32-S3
    tl.call(() => {
      this.cadBuildPhase = 2;
      glideCam(0.45, 0.36, 0.45, 0, 0.02, 0, 1.0);
      animatePartBatch(elecParts, 0.022, 0.54);
      sweepScanRing(0, 0, 42, 74, 0.58, 0.75);
      this.setCadCursor('architect', this.cadMmToWorld(new THREE.Vector3(0, 0, 62)), 'Packing 3S LiPo + 5V UBEC + ESP32');
      this.setCadCursor('verify', this.cadMmToWorld(new THREE.Vector3(-55, -24, 60)), 'COM Centered (0,0,58mm) ✓');
      setDockTelemetry(
        'STAGE 02 · ESP32-S3, WAVESHARE STEP & PIN WIRING BAY',
        'Mounts 3S LiPo + XT60/JST-XH, isolated 5V UBEC, ESP32-S3 (safe GPIO map), and Waveshare Adapter STEP with routed cable channels.',
        'place_electronics(esp32_s3=True, waveshare_step=True, pin_wiring=True)  # ✓ 1.93 kg'
      );
      this.activePins = [
        { worldPos: this.cadMmToWorld(new THREE.Vector3(0, 0, 68)), text: '02 ESP32-S3 · Waveshare STEP · Pin Wiring ✓', colorClass: 'orange' },
      ];
    }, undefined, 4.00);

    // t = 5.20s: Phase 3 — Torso Yaw Servos
    tl.call(() => {
      this.cadBuildPhase = 3;
      glideCam(0.47, 0.34, 0.47, 0, 0.015, 0, 0.95);
      animatePartBatch(torsoServos, 0.045, 0.48);
      sweepScanRing(0, 0, 50, 66, 0.72, 0.65);
      this.setCadCursor('architect', this.cadMmToWorld(new THREE.Vector3(64, 35, 62)), 'Bolting 6× Torso Yaw Servos');
      this.setCadCursor('verify', this.cadMmToWorld(new THREE.Vector3(-64, 35, 62)), '±24° / ±90° / ±156° Pockets ✓');
      setDockTelemetry(
        'STAGE 03 · 6× YAW SERVO MOUNTS',
        'Locks 6 STS3215 yaw servos into perimeter brass-insert pockets at ±24°, ±90°, and ±156°.',
        'mount_yaw_servos(count=6, torque_cap_nm=2.94, deg=[24, 90, 156])  # ✓ Aligned'
      );
      this.activePins = [
        { worldPos: this.cadMmToWorld(new THREE.Vector3(64, 46, 66)), text: '03 Yaw Servos · 6× M3 Pockets ✓', colorClass: '' },
      ];
    }, undefined, 5.20);

    // t = 6.35s..10.25s: Phase 4..9 — 6× Clamshell Legs mounted ONE BY ONE (L1 -> R1 -> L2 -> R2 -> L3 -> R3)
    const legCamPos: Array<[number, number, number]> = [
      [0.44, 0.25, -0.44], // L1 (front left)
      [0.44, 0.25, 0.44],  // R1 (front right)
      [0.08, 0.30, -0.54], // L2 (mid left)
      [0.08, 0.30, 0.54],  // R2 (mid right)
      [-0.44, 0.26, -0.44], // L3 (rear left)
      [-0.44, 0.26, 0.44],  // R3 (rear right)
    ];

    for (let k = 0; k < 6; k++) {
      const legStartTime = 6.35 + k * 0.78;
      const legParts = this.cadParts.filter((p) => p.legIdx === k);
      const spec = LEG_PIVOT_SPECS[k];
      const legLabel = LEG_NAMES[k];
      const camTargetPos = legCamPos[k];

      tl.call(() => {
        this.cadBuildPhase = 4 + k;
        this.cadActiveLegIdx = k;
        this.cadLegsMounted[k] = true;

        glideCam(camTargetPos[0], camTargetPos[1], camTargetPos[2], 0, 0.01, 0, 0.72);
        animatePartBatch(legParts, 0.01, 0.50, (p) =>
          p.legSegment === 'coxa' ? 0.0 : p.legSegment === 'femur' ? 0.11 : 0.22
        );

        if (spec) {
          sweepScanRing(spec.yawOriginMm.x, spec.yawOriginMm.y, 44, 82, 0.42, 0.52);
          this.setCadCursor('architect', null, '');
          this.setCadCursor('arms', this.cadMmToWorld(spec.kneeOriginMm), `Mounting ${legLabel} · 54/70/92mm`);
          this.setCadCursor('verify', this.cadMmToWorld(spec.footTipRestMm), `${legLabel} Axis + TPU Boot ✓`);
          this.activePins = [
            {
              worldPos: this.cadMmToWorld(spec.kneeOriginMm),
              text: `${legLabel} Clamshell (${k + 1}/6) · 54/70/92mm`,
              colorClass: 'orange',
            },
            {
              worldPos: this.cadMmToWorld(spec.footTipRestMm),
              text: `${legLabel} TPU Tip + Servo Horn ✓`,
              colorClass: 'green',
            },
          ];
        }

        setDockTelemetry(
          `STAGE 04 · ASSEMBLING LEG ${legLabel} (${k + 1} / 6)`,
          `Arm Builder locks Coxa (54mm) → Femur (70mm) → Tibia (92mm) + TPU foot onto ${legLabel} with 0.25mm clearance.`,
          `build_clamshell_leg("${legLabel}", coxa=54, femur=70, tibia=92, tol=0.25)  # ✓ [${k + 1}/6]`
        );
      }, undefined, legStartTime);
    }

    // t = 11.25s: Phase 10 — Top Canopy & Recessed 6° ToF Visor Pod + Full Body Scan
    tl.call(() => {
      this.cadBuildPhase = 10;
      this.cadActiveLegIdx = -1;
      glideCam(0.50, 0.30, 0.50, 0, 0.015, 0, 1.05);
      animatePartBatch(topParts, 0.025, 0.58);
      sweepScanRing(0, 0, 10, 108, 1.15, 1.05);
      this.setCadCursor('architect', this.cadMmToWorld(new THREE.Vector3(20, 0, 96)), 'Closing Canopy, Top ToF & Visor');
      this.setCadCursor('arms', null, '');
      this.setCadCursor('verify', this.cadMmToWorld(new THREE.Vector3(98, 20, 62)), '6× VL53L8CX Clearances ✓');
      setDockTelemetry(
        'STAGE 05 · TOP CANOPY, CEILING TOF & ±6° VISOR SHROUD',
        'Top shell shields electronics with an upward VL53L8CX ceiling ToF + I2C channel while ±6° visor shrouds clear leg L1.',
        'export_bundle(stls=15, glb="1:1", mujoco_xml="model_cad_compact.xml", vtk_deg=35)  # PASS'
      );
      this.activePins = [
        { worldPos: this.cadMmToWorld(new THREE.Vector3(98, 18, 66)), text: '05 Visor + Top-Lid Ceiling ToF ✓', colorClass: 'green' },
      ];
    }, undefined, 11.25);

    // t = 12.50s: Completion & Verified Stamp + Smooth Cursor Fade-Out
    tl.call(() => {
      this.cadMeshesMounted = this.cadParts.length;
      if (this.cadScanRing) this.cadScanRing.visible = false;
      this.setCadCursor('architect', null, '');
      this.setCadCursor('arms', null, '');
      this.setCadCursor('verify', null, '');
      cursorsEl?.classList.remove('active');

      this.controls.autoRotate = true;
      this.controls.autoRotateSpeed = 0.65;

      const badge = document.getElementById('insp-badge');
      if (badge) badge.textContent = '15 STLs + STEP PASS ✓';

      this.activePins = [
        { worldPos: this.cadMmToWorld(new THREE.Vector3(0, 0, 96)), text: '✓ 180×128mm · 1.93 kg · Top ToF Verified', colorClass: 'green' },
        { worldPos: this.cadMmToWorld(LEG_PIVOT_SPECS[0].kneeOriginMm), text: '✓ 6× Legs · 54/70/92mm + 21.4mm Bridge', colorClass: '' },
        { worldPos: this.cadMmToWorld(new THREE.Vector3(98, 22, 60)), text: '✓ ±6° Shroud · ESP32-S3 Wiring ✓', colorClass: 'orange' },
      ];

      setDockTelemetry(
        'COMPLETE · CODE-FIRST CAD → MUJOCO VERIFIED',
        '15 printable STLs, STEP electronics, pin-accurate cable harnesses, and 1:1 WASM GLB verified. Drag to inspect!',
        '✓ All CAD gates PASS · Zero silent drift (click 00 Exploded anytime)'
      );
    }, undefined, 12.50);
  }

  private snapToStage(stage: 'agent-build' | 'exploded' | CadLayerKey): void {
    this.snapTl?.kill();
    if (stage === 'agent-build') {
      this.playCadAgentAssembly();
      return;
    }

    this.stopCadAgentAssembly();
    document.querySelectorAll<HTMLButtonElement>('[data-stage-pill]').forEach((p) => {
      p.classList.toggle('active', p.dataset.stagePill === stage);
    });
    if (this.cadDimGroup) {
      this.cadDimGroup.visible = this.beatIdx === 10 || this.beatIdx === 11;
    }

    const order: CadLayerKey[] = ['base', 'electronics', 'servos', 'legs', 'top'];
    const idx = stage === 'exploded' ? -1 : order.indexOf(stage);
    this.cadBuildPhase = stage === 'exploded' ? 0 : idx === 0 ? 1 : idx === 1 ? 2 : idx === 2 ? 3 : idx === 3 ? 9 : 10;
    this.cadLegsMounted = this.cadLegsMounted.map(() => idx >= 3);
    this.cadMeshesMounted = 0;

    this.cadParts.forEach((p) => {
      p.mesh.visible = true;
      p.mesh.quaternion.identity();
      const pIdx = order.indexOf(p.layer);
      const assembled = pIdx <= idx;
      if (assembled) this.cadMeshesMounted++;
      const target = assembled ? p.basePos : p.explodedPos;
      gsap.to(p.mesh.position, {
        x: target.x,
        y: target.y,
        z: target.z,
        duration: 0.68,
        delay: p.layer === 'legs' ? p.subRank * 0.035 : 0,
        ease: assembled ? 'back.out(1.28)' : 'power2.out',
      });
    });

    if (stage === 'exploded') {
      this.activePins = [
        { worldPos: new THREE.Vector3(0, 0.17, 0), text: 'Layer 5: Top Canopy & Visor Pod', colorClass: '' },
        { worldPos: new THREE.Vector3(0, 0.09, 0), text: 'Layer 2: 3S LiPo + 5V BEC + ESP32-S3', colorClass: 'orange' },
        { worldPos: new THREE.Vector3(0.14, 0.02, -0.12), text: 'Layer 4: Clamshell Legs + TPU Boots', colorClass: 'green' },
        { worldPos: new THREE.Vector3(0, -0.08, 0), text: 'Layer 1: Lower Chassis & Skid Rails', colorClass: '' },
      ];
    } else if (stage === 'top') {
      this.activePins = [
        { worldPos: this.cadMmToWorld(new THREE.Vector3(0, 0, 96)), text: '✓ 5/5 Layers Snapped -> MuJoCo XML Ready', colorClass: 'green' },
      ];
    } else {
      this.activePins = [];
    }
  }

  private playSnapSequence(): void {
    this.snapTl?.kill();
    this.stopCadAgentAssembly();
    this.snapToStage('exploded');
    const order: CadLayerKey[] = ['base', 'electronics', 'servos', 'legs', 'top'];
    const tl = gsap.timeline();
    this.snapTl = tl;
    order.forEach((st, i) => {
      tl.call(() => this.snapToStage(st), undefined, 0.45 + i * 0.85);
    });
  }

  /**
   * Beat 9: Demonstrates front-left leg L1 swinging into the wide uncollimated v1 ToF laser fan,
   * vs our v2 recessed 6-degree visor socket & clamped inner yaw!
   */
  private applyVisorFixState(): void {
    // In v1 bug, L1 swings inward (-14 deg yaw) right into the wide +18°..+42° ToF fan;
    // In v2 fix, inner yaw limit is clamped (-3 deg) and the recessed 6° ToF socket shoots cleanly forward!
    const yawDeg = this.visorFixed ? -3 : -14;
    this.setLegJointAngles(0, (yawDeg * Math.PI) / 180, (-6 * Math.PI) / 180, (8 * Math.PI) / 180);

    // Keep visor pod flush inside its real 3D-printed nose socket (never floating in mid-air!)
    this.cadParts.forEach((p) => {
      if (!p.isVisorGroup) return;
      gsap.to(p.mesh.position, {
        x: p.basePos.x,
        y: p.basePos.y,
        z: p.basePos.z,
        duration: 0.35,
        ease: 'power2.out',
      });
    });

    this.updateTofLaserFanGeometry(this.visorFixed);

    if (this.beatIdx === 12) {
      const hitWorld = this.cadMmToWorld(
        this.visorFixed ? new THREE.Vector3(145, 34, 92.0) : new THREE.Vector3(135, 45, 92.0)
      );
      this.activePins = [
        {
          worldPos: hitWorld,
          text: this.visorFixed
            ? '✓ ±6° Visor Shroud + FK Mask -> Clear Corridor'
            : '! Wide Unshrouded Cone Catches L1 Femur',
          colorClass: this.visorFixed ? 'green' : 'rose',
        },
      ];
    }
  }

  private applyAxisBugState(): void {
    const bugRad = this.axisBugActive ? Math.PI * 0.42 : 0;
    for (let k = 0; k < 6; k++) {
      this.setLegJointAngles(k, 0, 0, 0, bugRad * (k % 2 === 0 ? 1 : -1));
    }
    this.activePins = [
      {
        worldPos: this.cadMmToWorld(new THREE.Vector3(113, 68, 98)),
        text: this.axisBugActive ? '! Simulated Axis Drift (Frame 1 Collapse)' : '✓ SHA-256 Contract Gate: robot.yaml + Weights Verified',
        colorClass: this.axisBugActive ? 'rose' : 'green',
      },
    ];
  }

  private update3dPinsDom(): void {
    const layer = document.getElementById('pins-layer');
    const host = document.getElementById('three-stage');
    if (!layer || !host) return;
    if (BEATS[this.beatIdx]?.stageMode !== '3d' || this.activePins.length === 0) {
      layer.innerHTML = '';
      return;
    }

    const w = host.clientWidth;
    const h = host.clientHeight;
    while (layer.children.length < this.activePins.length) {
      const el = document.createElement('div');
      el.className = 'pin-3d';
      layer.appendChild(el);
    }
    while (layer.children.length > this.activePins.length) {
      layer.lastElementChild?.remove();
    }

    const inspOpen = document.getElementById('stage-side-inspector')?.classList.contains('open');
    const maxRight = inspOpen ? Math.max(320, w - 365) : w - 120;

    this.activePins.forEach((pin, i) => {
      const el = layer.children[i] as HTMLElement;
      const v = pin.worldPos.clone().project(this.camera);
      const sx = (v.x * 0.5 + 0.5) * w;
      const sy = (-v.y * 0.5 + 0.5) * h;
      el.className = `pin-3d ${pin.colorClass}`;
      el.textContent = pin.text;
      el.style.left = `${clamp(sx, 295, maxRight)}px`;
      el.style.top = `${clamp(sy, 68 + i * 28, h - 135)}px`;
    });
  }

  private openIdeTab(idx: number): void {
    const safeIdx = clamp(idx, 0, IDE_FILES.length - 1);
    document.querySelectorAll<HTMLElement>('.ide-tab').forEach((t, i) => t.classList.toggle('active', i === safeIdx));
    document.querySelectorAll<HTMLElement>('.mp-card').forEach((c, i) => c.classList.toggle('lit', i === safeIdx));
    document.querySelectorAll<HTMLElement>('.tree-folder').forEach((f, i) => f.classList.toggle('active-drop', i === safeIdx));

    const ed = document.getElementById('ide-editor-body');
    if (!ed) return;
    const lines = IDE_FILES[safeIdx];
    ed.innerHTML = lines
      .map((line, i) => `<div class="ed-row"><span class="ed-ln">${i + 1}</span><span>${line || ' '}</span></div>`)
      .join('');
  }

  /* ---------------- CHAPTER 1: MULTIPLAYER BUILD & DRAG-DROP FOLDERS ---------------- */
  private playMultiplayerBuild(): void {
    this.openIdeTab(0);
    const board = document.getElementById('mp-board');
    const cY = document.getElementById('cur-yusuf');
    const cA = document.getElementById('cur-agent');
    const cS = document.getElementById('cur-sim');
    const gY = document.getElementById('ghost-yusuf');
    const gA = document.getElementById('ghost-agent');
    const gS = document.getElementById('ghost-sim');
    const burst = document.getElementById('mp-burst');
    const countLbl = document.getElementById('mp-file-count');
    if (!board || !cY || !cA || !cS) return;

    this.mpTl?.kill();
    const cards = [0, 1, 2, 3].map((i) => document.getElementById(`mpc-${i}`));
    const folders = [0, 1, 2, 3, 4].map((i) => document.getElementById(`tf-${i}`));
    const files = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => document.getElementById(`tfile-${i}`));
    const lines = Array.from(document.querySelectorAll<HTMLElement>('#mp-term .mp-line'));

    cards.forEach((c) => c?.classList.remove('lit', 'done'));
    folders.forEach((f) => f?.classList.remove('active-drop', 'populated'));
    files.forEach((f) => f?.classList.remove('spawned'));
    lines.forEach((l) => l.classList.remove('on'));
    if (countLbl) countLbl.textContent = '0 / 5 modules';
    [gY, gA, gS].forEach((g) => g && gsap.set(g, { opacity: 0, scale: 0.8 }));

    const bRect = board.getBoundingClientRect();
    const posOf = (el: HTMLElement | null, fx = 0.55, fy = 0.55) => {
      if (!el || bRect.width < 20) return { x: 240, y: 140 };
      const r = el.getBoundingClientRect();
      return {
        x: r.left - bRect.left + r.width * fx,
        y: r.top - bRect.top + r.height * fy,
      };
    };

    const cardPts = cards.map((c) => posOf(c, 0.62, 0.52));
    const folderPts = folders.map((f) => posOf(f, 0.55, 0.48));
    const termPt = posOf(document.getElementById('mp-term'), 0.45, 0.55);

    const fireClick = (pt: { x: number; y: number }, cursorEl: HTMLElement, color = '#f4f4f5') => {
      gsap.fromTo(cursorEl, { scale: 0.82 }, { scale: 1, duration: 0.22, ease: 'back.out(2)' });
      if (!burst) return;
      gsap.killTweensOf(burst);
      gsap.set(burst, { x: pt.x, y: pt.y, scale: 0.25, opacity: 0.95, borderColor: color });
      gsap.to(burst, { scale: 1.9, opacity: 0, duration: 0.42, ease: 'power2.out' });
    };

    gsap.set(cY, { x: bRect.width * 0.45, y: bRect.height - 60 });
    gsap.set(cA, { x: bRect.width - 170, y: 55 });
    gsap.set(cS, { x: bRect.width * 0.68, y: bRect.height - 55 });

    const tl = gsap.timeline();
    this.mpTl = tl;

    tl.call(() => {
      lines[0]?.classList.add('on');
      lines[1]?.classList.add('on');
    })
      .to(cY, { x: cardPts[0].x, y: cardPts[0].y, duration: 0.48, ease: 'power3.out' })
      .call(() => {
        cards[0]?.classList.add('lit');
        fireClick(cardPts[0], cY, '#f4f4f5');
        if (gY) {
          gY.textContent = '📐 config.py';
          gsap.to(gY, { opacity: 1, scale: 1, duration: 0.18 });
        }
      })
      .to(cY, { x: folderPts[0].x, y: folderPts[0].y, duration: 0.52, ease: 'power2.inOut' })
      .call(() => {
        if (gY) gsap.to(gY, { opacity: 0, scale: 0.75, duration: 0.15 });
        fireClick(folderPts[0], cY, '#f05a28');
        folders[0]?.classList.add('populated');
        files[0]?.classList.add('spawned');
        files[1]?.classList.add('spawned');
        cards[0]?.classList.replace('lit', 'done');
        lines[2]?.classList.add('on');
        this.openIdeTab(0);
        if (countLbl) countLbl.textContent = '1 / 4 modules';
      })
      .to(cS, { x: cardPts[1].x, y: cardPts[1].y, duration: 0.44, ease: 'power3.out' }, '-=0.25')
      .call(() => {
        cards[1]?.classList.add('lit');
        fireClick(cardPts[1], cS, '#34d399');
        if (gS) {
          gS.textContent = '⚡ sizing_1930g.json';
          gsap.to(gS, { opacity: 1, scale: 1, duration: 0.18 });
        }
      })
      .to(cS, { x: folderPts[1].x, y: folderPts[1].y, duration: 0.5, ease: 'power2.inOut' })
      .call(() => {
        if (gS) gsap.to(gS, { opacity: 0, scale: 0.75, duration: 0.15 });
        fireClick(folderPts[1], cS, '#34d399');
        folders[1]?.classList.add('populated');
        files[2]?.classList.add('spawned');
        cards[1]?.classList.replace('lit', 'done');
        lines[3]?.classList.add('on');
        this.openIdeTab(1);
        if (countLbl) countLbl.textContent = '2 / 4 modules';
      })
      .to(cA, { x: cardPts[2].x, y: cardPts[2].y, duration: 0.44, ease: 'power3.out' }, '-=0.22')
      .call(() => {
        cards[2]?.classList.add('lit');
        fireClick(cardPts[2], cA, '#f05a28');
        if (gA) {
          gA.textContent = '🧠 train_walk.py';
          gsap.to(gA, { opacity: 1, scale: 1, duration: 0.18 });
        }
      })
      .to(cA, { x: folderPts[2].x, y: folderPts[2].y, duration: 0.5, ease: 'power2.inOut' })
      .call(() => {
        if (gA) gsap.to(gA, { opacity: 0, scale: 0.75, duration: 0.15 });
        fireClick(folderPts[2], cA, '#f05a28');
        folders[2]?.classList.add('populated');
        files[3]?.classList.add('spawned');
        cards[2]?.classList.replace('lit', 'done');
        lines[4]?.classList.add('on');
        this.openIdeTab(2);
        if (countLbl) countLbl.textContent = '3 / 4 modules';
      })
      .to(cA, { x: cardPts[3].x, y: cardPts[3].y, duration: 0.42, ease: 'power3.out' })
      .to(cY, { x: termPt.x, y: termPt.y, duration: 0.48, ease: 'power2.inOut' }, '<')
      .call(() => {
        cards[3]?.classList.add('lit');
        fireClick(cardPts[3], cA, '#f05a28');
        if (gA) {
          gA.textContent = '🌐 physics.ts + SLAM';
          gsap.to(gA, { opacity: 1, scale: 1, duration: 0.18 });
        }
      })
      .to(cA, { x: folderPts[3].x, y: folderPts[3].y, duration: 0.48, ease: 'power2.inOut' })
      .call(() => {
        if (gA) gsap.to(gA, { opacity: 0, scale: 0.75, duration: 0.15 });
        fireClick(folderPts[3], cA, '#34d399');
        folders[3]?.classList.add('populated');
        files[4]?.classList.add('spawned');
        files[5]?.classList.add('spawned');
        cards[3]?.classList.add('done');
        lines[5]?.classList.add('on');
        this.openIdeTab(3);
        if (countLbl) countLbl.textContent = '4 / 5 modules';
        if (gA) {
          gA.textContent = '📜 contracts.ts + parity';
          gsap.to(gA, { opacity: 1, scale: 1, duration: 0.18 });
        }
      })
      .to(cA, { x: folderPts[4].x, y: folderPts[4].y, duration: 0.48, ease: 'power2.inOut' })
      .call(() => {
        if (gA) gsap.to(gA, { opacity: 0, scale: 0.75, duration: 0.15 });
        fireClick(folderPts[4], cA, '#38bdf8');
        folders[4]?.classList.add('populated');
        files[6]?.classList.add('spawned');
        files[7]?.classList.add('spawned');
        this.openIdeTab(4);
        if (countLbl) countLbl.textContent = '5 / 5 READY ✓';
      })
      // Park all 3 cursors neatly in open margins so no file text is covered
      .to(cY, { x: bRect.width - 175, y: bRect.height - 46, duration: 0.4, ease: 'power2.out' })
      .to(cA, { x: bRect.width - 335, y: bRect.height - 46, duration: 0.4, ease: 'power2.out' }, '<')
      .to(cS, { x: bRect.width - 520, y: bRect.height - 46, duration: 0.4, ease: 'power2.out' }, '<');
  }

  /* ---------------- WIREDWHITE UNIFIED VIDEO & CHAPTERS ---------------- */
  private pauseWiredWhiteMedia(): void {
    const vid = document.getElementById('ww-video') as HTMLVideoElement | null;
    if (vid && !vid.paused) vid.pause();
  }

  private syncWiredWhiteChapterHighlight(chIdx: number): void {
    this.wwChapterIdx = clamp(chIdx, 0, WW_VIDEO_CHAPTERS.length - 1);
    document.querySelectorAll<HTMLButtonElement>('[data-ww-chapter]').forEach((b) => {
      const idx = parseInt(b.dataset.wwChapter || '0', 10);
      b.classList.toggle('active', idx === this.wwChapterIdx);
    });
    document.querySelectorAll<HTMLButtonElement>('[data-w-ww-chapter]').forEach((b) => {
      const idx = parseInt(b.dataset.wWwChapter || '0', 10);
      b.classList.remove('green', 'orange');
      if (idx === this.wwChapterIdx) {
        b.classList.add(idx === 1 ? 'orange' : 'green');
      }
    });
  }

  private playWiredWhiteFilmFromStart(): void {
    const vid = document.getElementById('ww-video') as HTMLVideoElement | null;
    document.getElementById('btn-ww-next-3d')?.classList.remove('pulse');
    this.syncWiredWhiteChapterHighlight(0);
    if (vid) {
      vid.currentTime = 0;
      vid.play().catch(() => { });
    }
  }

  private seekWiredWhiteChapter(idx: number): void {
    const ch = WW_VIDEO_CHAPTERS[clamp(idx, 0, WW_VIDEO_CHAPTERS.length - 1)];
    const vid = document.getElementById('ww-video') as HTMLVideoElement | null;
    document.getElementById('btn-ww-next-3d')?.classList.remove('pulse');
    this.syncWiredWhiteChapterHighlight(ch.id);
    if (vid) {
      vid.currentTime = ch.timeSec;
      vid.play().catch(() => { });
    }
  }

  private computeWiredWhiteMetrics() {
    // 1:1 exact equations matching 18-dof-hexapod-servo-torque-bam-dynamics-power-distribution-.wwcalc.json
    const tauReq = (this.massKg * 9.81 * this.wwLoadMult / 3.0) * 0.15;
    const kt = 1.09;
    const rWind = 4.44;
    const ke = 1.85;
    const rBatt = 0.035;
    const qDot = 1.5;
    const dutyPwm = 0.95;

    const currentA = 3.0 * (tauReq / kt) * 1.45 + 0.5;
    const vOhmic = this.wwBatteryV - rBatt * currentA;
    const effV = this.wwBamEnabled ? Math.max(0.75 * this.wwBatteryV, vOhmic) : this.wwBatteryV;
    const stallCap = (effV * kt) / rWind;

    const vMotor = dutyPwm * effV;
    const tauBam = Math.max(0.0, (kt / rWind) * (vMotor - (this.wwBamEnabled ? ke * qDot : 0.0)));
    const bamFriction = this.wwBamEnabled
      ? 0.035 + 0.025 * Math.exp(-Math.pow(qDot / 0.15, 2)) + 0.04 * tauBam
      : 0.0;
    const tauNet = Math.max(0.0, tauBam - bamFriction);
    const margin = tauNet / Math.max(0.01, tauReq);
    const ubecHeadroom = effV - 6.5;
    return { peakTau: tauReq, tauNet, stallCap, currentA, effV, margin, ubecHeadroom };
  }

  private updateWiredWhiteKPIs(): void {
    const { peakTau, tauNet, margin, ubecHeadroom } = this.computeWiredWhiteMetrics();
    const isFail = margin < 1.0 || tauNet <= 0.05;
    const isWarn = !isFail && margin < 1.5;
    const ubecOk = ubecHeadroom >= 2.5;
    const statusCol = isFail ? '#fb7185' : isWarn ? '#fbbf24' : '#34d399';
    const shortBadge = isFail ? 'FAIL' : isWarn ? 'WARN' : 'PASS';

    const banner = document.getElementById('ww-verdict-banner');
    const badge = document.getElementById('ww-verdict-badge');
    const title = document.getElementById('ww-verdict-title');
    const sub = document.getElementById('ww-verdict-sub');

    if (banner) {
      banner.classList.toggle('warn', isWarn && ubecOk);
      banner.classList.toggle('fail', isFail || !ubecOk);
    }
    if (badge) {
      badge.textContent = isFail || !ubecOk ? '✕ FAIL' : isWarn ? '⚠ WARN' : '✓ PASS';
    }
    if (title && sub) {
      if (!ubecOk) {
        title.textContent = isFail ? 'FAIL · SERVOS STALL & BRAIN BROWNS OUT!' : 'FAIL · 5V BRAIN BROWNOUT RISK!';
        sub.textContent = `Battery sags too low for the 5V regulator (+${ubecHeadroom.toFixed(2)} V headroom). Switch to 3S 12V LiPo.`;
      } else if (isFail) {
        const shortPct = Math.max(1, Math.round((1.0 - margin) * 100));
        title.textContent = `FAIL · SERVOS STALL & BUCKLE! (-${shortPct}% SHORT)`;
        sub.textContent = `${this.massKg.toFixed(2)} kg demands ${peakTau.toFixed(2)} N·m per knee, but servos can only give ${tauNet.toFixed(2)} N·m.`;
      } else if (isWarn) {
        const leftPct = Math.round((margin - 1.0) * 100);
        title.textContent = `WARNING · NEAR LIMIT (+${leftPct}% RESERVE)`;
        sub.textContent = `Holds statically on ${this.wwLoadMult > 1.1 ? 'stairs' : 'flat ground'}, but hard steps leave almost no safety cushion.`;
      } else {
        const extraPct = Math.round((margin - 1.0) * 100);
        title.textContent = `PASS · ${extraPct}% EXTRA POWER`;
        sub.textContent = `Legs stand tall on ${this.wwLoadMult > 1.1 ? '6–10 cm steps' : 'flat ground'} and the isolated 5.00 V ESP32 rail never reboots.`;
      }
    }

    const rd = document.getElementById('ww-wb-readout');
    if (rd) {
      rd.textContent = `${this.massKg.toFixed(2)} kg → ${shortBadge} (${margin.toFixed(2)}×)`;
      rd.style.color = !ubecOk || isFail ? '#fb7185' : statusCol;
    }

    const massVal = document.getElementById('ww-mass-val');
    if (massVal) massVal.textContent = `${this.massKg.toFixed(2)} kg`;
    const massRange = document.getElementById('ww-mass-range') as HTMLInputElement | null;
    if (massRange && Math.abs(parseFloat(massRange.value) - this.massKg) > 0.01) {
      massRange.value = this.massKg.toFixed(2);
    }
    const presetBadge = document.getElementById('ww-preset-badge');
    if (presetBadge) {
      presetBadge.textContent = isFail ? `${this.massKg.toFixed(2)} kg ✕` : `${this.massKg.toFixed(2)} kg ✓`;
      presetBadge.style.color = isFail ? '#fb7185' : isWarn ? '#fbbf24' : '#34d399';
    }
  }

  private bindWiredWhiteVideo(): void {
    const fileIn = document.getElementById('ww-file-input') as HTMLInputElement | null;
    const vid = document.getElementById('ww-video') as HTMLVideoElement | null;
    const playBtn = document.getElementById('ww-vid-play');
    const replayBtn = document.getElementById('ww-vid-replay');
    const speedBtn = document.getElementById('ww-vid-speed');
    const seekEl = document.getElementById('ww-vid-seek') as HTMLInputElement | null;
    const timeLbl = document.getElementById('ww-vid-time');
    const next3dBtn = document.getElementById('btn-ww-next-3d');

    const fmtT = (s: number) => {
      const m = Math.floor(s / 60);
      const ss = Math.floor(s % 60);
      return `${String(m).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
    };

    if (vid) {
      vid.addEventListener('play', () => {
        if (playBtn) playBtn.textContent = '⏸ Pause';
      });
      vid.addEventListener('pause', () => {
        if (playBtn) playBtn.textContent = '▶ Play';
      });
      vid.addEventListener('timeupdate', () => {
        const dur = vid.duration || 38.5;
        if (seekEl) seekEl.value = String((vid.currentTime / Math.max(0.1, dur)) * 100);
        if (timeLbl) timeLbl.textContent = `${fmtT(vid.currentTime)} / ${fmtT(dur)}`;

        // Smart auto-pacing: crisp prompt (1.4x), fast-forward middle waiting (3.2x), normal speed on final calculations (1.0x)
        const targetRate = vid.currentTime < 9.0 ? 1.4 : vid.currentTime < 27.5 ? 3.2 : 1.0;
        if (Math.abs(vid.playbackRate - targetRate) > 0.05) {
          vid.playbackRate = targetRate;
          if (speedBtn) speedBtn.textContent = `⚡ ${targetRate.toFixed(1)}×`;
        }

        let activeCh = 0;
        for (let i = 0; i < WW_VIDEO_CHAPTERS.length; i++) {
          if (vid.currentTime + 0.15 >= WW_VIDEO_CHAPTERS[i].timeSec) activeCh = i;
        }
        if (activeCh !== this.wwChapterIdx) {
          this.syncWiredWhiteChapterHighlight(activeCh);
        }
      });
      vid.addEventListener('ended', () => {
        next3dBtn?.classList.add('pulse');
      });
    }

    playBtn?.addEventListener('click', () => {
      if (!vid) return;
      if (vid.paused) vid.play().catch(() => { });
      else vid.pause();
    });
    replayBtn?.addEventListener('click', () => this.playWiredWhiteFilmFromStart());
    speedBtn?.addEventListener('click', () => {
      if (!vid) return;
      vid.playbackRate = vid.playbackRate > 1.2 ? 1.0 : 1.5;
      speedBtn.textContent = `⚡ ${vid.playbackRate.toFixed(1)}×`;
    });
    seekEl?.addEventListener('input', () => {
      if (!vid || !vid.duration) return;
      vid.currentTime = (parseFloat(seekEl.value) / 100) * vid.duration;
    });

    fileIn?.addEventListener('change', () => {
      const f = fileIn.files?.[0];
      if (f && vid) {
        vid.src = URL.createObjectURL(f);
        this.playWiredWhiteFilmFromStart();
      }
    });

    document.querySelectorAll<HTMLButtonElement>('[data-ww-chapter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const ch = parseInt(btn.dataset.wwChapter || '0', 10);
        this.seekWiredWhiteChapter(ch);
      });
    });

    next3dBtn?.addEventListener('click', () => this.goToBeat(9));
    document.getElementById('btn-ww-show-3d')?.addEventListener('click', () => this.goToBeat(9));

    document.querySelectorAll<HTMLButtonElement>('[data-stage-pill]').forEach((pill) => {
      pill.addEventListener('click', () => {
        const st = (pill.dataset.stagePill as 'agent-build' | 'exploded' | CadLayerKey) || 'exploded';
        this.snapToStage(st);
      });
    });

    this.updateWiredWhiteKPIs();
  }

  private drawWiredWhiteAndScope(): void {
    const sc = document.getElementById('scope-canvas') as HTMLCanvasElement | null;
    if (sc && BEATS[this.beatIdx]?.showScope) {
      const ctx = sc.getContext('2d');
      if (ctx) {
        const w = sc.width;
        const h = sc.height;
        ctx.clearRect(0, 0, w, h);

        const peakTau = (this.massKg / 1.88) * 1.91;
        const overloaded = peakTau > 2.94;

        ctx.strokeStyle = '#34d399';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(8, h - 22);
        ctx.lineTo(w - 8, h - 22);
        ctx.stroke();

        ctx.strokeStyle = overloaded ? '#fb7185' : '#f4f4f5';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let i = 0; i <= 36; i++) {
          const f = i / 36;
          const px = 8 + f * (w - 16);
          const sag = overloaded ? 0.55 + Math.sin(this.clockTime * 18 + i) * 0.14 : 0.14 + Math.sin(this.clockTime * 6 + i * 0.4) * 0.05;
          const py = 18 + sag * (h - 46);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        ctx.fillStyle = overloaded ? '#fda4af' : '#f4f4f5';
        ctx.font = 'bold 11px ui-monospace, monospace';
        ctx.fillText(overloaded ? '3S Bus: 9.1V BROWNOUT!' : '3S Bus: 11.6V Healthy', 10, 14);
        ctx.fillStyle = '#6ee7b7';
        ctx.fillText('5V UBEC -> ESP32-S3: 5.00V Steady', 10, h - 7);
      }
    }
  }

  private drawSideInspectorCanvas(): void {
    const c = document.getElementById('insp-canvas') as HTMLCanvasElement | null;
    const insp = document.getElementById('stage-side-inspector');
    if (!c || !insp || !insp.classList.contains('open')) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const w = c.width;
    const h = c.height;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(255,255,255,0.04)';
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 24) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = 0; y < h; y += 24) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }

    const b = this.beatIdx;

    if (b === 1 || b === 5) {
      const cx = w * 0.5;
      const cy = b === 5 ? h * 0.42 : h * 0.54;
      const aOn = this.tripodMode === 'A' ? true : this.tripodMode === 'B' ? false : Math.sin(this.clockTime * 3.0) >= 0;
      const triA = [
        [cx - 60, cy - 40],
        [cx + 68, cy],
        [cx - 60, cy + 40],
      ];
      const triB = [
        [cx + 60, cy - 40],
        [cx - 68, cy],
        [cx + 60, cy + 40],
      ];
      const activeTri = aOn ? triA : triB;
      ctx.fillStyle = aOn ? 'rgba(52, 211, 153, 0.16)' : 'rgba(240, 90, 40, 0.16)';
      ctx.strokeStyle = aOn ? '#34d399' : '#f05a28';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(activeTri[0][0], activeTri[0][1]);
      ctx.lineTo(activeTri[1][0], activeTri[1][1]);
      ctx.lineTo(activeTri[2][0], activeTri[2][1]);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.strokeStyle = '#7dd3fc';
      ctx.strokeRect(cx - 18, cy - 26, 36, 52);
      ctx.strokeStyle = '#d4d4d8';
      ctx.strokeRect(cx - 30, cy - 38, 60, 76);
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(cx, cy, 4.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = 'bold 10.5px ui-monospace, monospace';
      ctx.fillText(aOn ? 'TRIPOD A (L1·R2·L3) STANCE' : 'TRIPOD B (R1·L2·R3) STANCE', 12, 16);

      if (b === 5) {
        ctx.fillStyle = '#34d399';
        ctx.fillRect(92, h - 42, 148, 11);
        ctx.fillStyle = '#52525b';
        ctx.fillRect(92, h - 24, 52, 11);
        ctx.font = 'bold 9.5px ui-monospace, monospace';
        ctx.fillStyle = '#6ee7b7';
        ctx.fillText('Tripod (3+3)', 12, h - 33);
        ctx.fillText('2.0×', 246, h - 33);
        ctx.fillStyle = '#a1a1aa';
        ctx.fillText('Wave (5+1)', 12, h - 15);
        ctx.fillText('0.6×', 150, h - 15);
      }
      return;
    }

    if (b === 3) {
      ctx.fillStyle = '#a1a1aa';
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText('DEPLOYMENT & BROWSER PARITY', 14, 18);

      const rows = [
        { lbl: 'MuJoCo + WASM', pct: 1.0, val: 'Browser URL: Yes', col: '#34d399' },
        { lbl: 'Gazebo + ROS', pct: 0.45, val: 'Linux / Local', col: '#f59e0b' },
        { lbl: 'Isaac Sim/Lab', pct: 0.45, val: 'GPU / No WASM', col: '#7dd3fc' },
      ];
      rows.forEach((r, idx) => {
        const y = 38 + idx * 46;
        ctx.fillStyle = '#e4e4e7';
        ctx.font = 'bold 10px ui-monospace, monospace';
        ctx.fillText(r.lbl, 14, y);
        ctx.fillStyle = r.col;
        ctx.fillText(r.val, 165, y);
        ctx.fillStyle = '#1c1c22';
        ctx.fillRect(14, y + 8, w - 28, 12);
        ctx.fillStyle = r.col;
        ctx.fillRect(14, y + 8, (w - 28) * r.pct, 12);
      });
      ctx.fillStyle = '#7dd3fc';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText('Zero install · Same C engine in RL & Web', 14, h - 10);
      return;
    }

    if (b === 4) {
      ctx.fillStyle = '#a1a1aa';
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText('1 PYTHON SCRIPT -> 4 STAGES', 14, 16);

      const tools = [
        { lbl: '01 build123d', desc: 'Parametric B-Rep STLs', col: '#38bdf8' },
        { lbl: '02 Trimesh', desc: 'Watertight + Inertia + GLB', col: '#f59e0b' },
        { lbl: '03 VTK', desc: 'Smooth 35° Studio Normals', col: '#34d399' },
        { lbl: '04 MuJoCo', desc: 'Fast Capsules (512 Envs)', col: '#c084fc' },
      ];
      tools.forEach((t, idx) => {
        const y = 26 + idx * 34;
        const active = this.cadPipeStage === idx;
        ctx.fillStyle = active ? 'rgba(255,255,255,0.08)' : '#141418';
        ctx.strokeStyle = active ? t.col : 'rgba(255,255,255,0.12)';
        ctx.lineWidth = active ? 2.0 : 1.0;
        ctx.fillRect(14, y, w - 28, 28);
        ctx.strokeRect(14, y, w - 28, 28);
        ctx.fillStyle = active ? t.col : '#a1a1aa';
        ctx.font = 'bold 10px ui-monospace, monospace';
        ctx.fillText(t.lbl, 22, y + 18);
        ctx.fillStyle = active ? '#f4f4f5' : '#71717a';
        ctx.font = '9.5px ui-monospace, monospace';
        ctx.fillText(t.desc, 122, y + 18);
      });
      ctx.fillStyle = '#71717a';
      ctx.font = '9.5px ui-monospace, monospace';
      ctx.fillText('Click any stage on the left to lock view', 14, h - 8);
      return;
    }

    if (b === 2) {
      // Live PPO (512 Envs) vs SAC/TD3 (Replay Buffer) Convergence Curve + Tool Badges
      const padL = 34;
      const padR = 14;
      const padT = 28;
      const padB = 42;
      const gw = w - padL - padR;
      const gh = h - padT - padB;

      ctx.strokeStyle = 'rgba(255,255,255,0.14)';
      ctx.strokeRect(padL, padT, gw, gh);

      ctx.fillStyle = '#a1a1aa';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText('CONVERGENCE (WALL-CLOCK TIME)', padL, 16);

      const prog = clamp((this.toolBattleTime % 6.0) / 5.2, 0.04, 1.0);
      const maxPts = Math.max(2, Math.floor(prog * 40));

      // SAC / TD3 slow curve
      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let i = 0; i <= maxPts; i++) {
        const u = i / 40;
        const px = padL + u * gw;
        const yVal = 0.34 * (1 - Math.exp(-u * 1.4));
        const py = padT + (1 - yVal) * gh;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // PPO 512-Env fast curve
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let i = 0; i <= maxPts; i++) {
        const u = i / 40;
        const px = padL + u * gw;
        const yVal = 0.94 * (1 - Math.exp(-u * 5.2));
        const py = padT + (1 - yVal) * gh;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      const curU = maxPts / 40;
      const curX = padL + curU * gw;
      const ppoY = padT + (1 - 0.94 * (1 - Math.exp(-curU * 5.2))) * gh;
      const sacY = padT + (1 - 0.34 * (1 - Math.exp(-curU * 1.4))) * gh;
      ctx.fillStyle = '#34d399';
      ctx.beginPath(); ctx.arc(curX, ppoY, 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#fb7185';
      ctx.beginPath(); ctx.arc(curX, sacY, 4.0, 0, Math.PI * 2); ctx.fill();

      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillStyle = '#34d399';
      ctx.fillText('PPO Vectorized (Conceptual)', padL + 8, padT + 14);
      ctx.fillStyle = '#fda4af';
      ctx.fillText('Off-Policy Replay (Slower)', padL + 8, padT + gh - 8);

      ctx.fillStyle = '#7dd3fc';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText('On-policy vectorization beats Replay Buffer', 12, h - 10);
      return;
    }

    if (b === 6 || b === 7) {
      const ox = 46;
      const oy = h * 0.44;
      const sc = 0.95;
      const lC = 54 * sc;
      const lF = 70 * sc;
      const lT = 92 * sc;

      const rPlanar = Math.max(12, this.ikReachMm - 54);
      const d = clamp(Math.hypot(rPlanar, this.ikLiftMm), 24, 160);
      const cosKnee = clamp((70 * 70 + 92 * 92 - d * d) / (2 * 70 * 92), -1, 1);
      const tibiaRad = -(Math.PI - Math.acos(cosKnee));
      const alpha = Math.atan2(this.ikLiftMm, rPlanar);
      const cosBeta = clamp((70 * 70 + d * d - 92 * 92) / (2 * 70 * d), -1, 1);
      const femurRad = alpha + Math.acos(cosBeta);

      const pCoxa = { x: ox + lC, y: oy };
      const pFemur = { x: pCoxa.x + lF * Math.cos(femurRad), y: pCoxa.y - lF * Math.sin(femurRad) };
      const pFoot = { x: pFemur.x + lT * Math.cos(femurRad + tibiaRad), y: pFemur.y - lT * Math.sin(femurRad + tibiaRad) };

      const seg = (x1: number, y1: number, x2: number, y2: number, col: string) => {
        ctx.strokeStyle = col;
        ctx.lineWidth = 5;
        ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      };
      seg(ox, oy, pCoxa.x, pCoxa.y, '#7dd3fc');
      seg(pCoxa.x, pCoxa.y, pFemur.x, pFemur.y, '#f05a28');
      seg(pFemur.x, pFemur.y, pFoot.x, pFoot.y, '#34d399');

      ctx.strokeStyle = 'rgba(250, 204, 21, 0.55)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(pCoxa.x, pCoxa.y);
      ctx.lineTo(pFoot.x, pFoot.y);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#facc15';
      ctx.beginPath(); ctx.arc(pFoot.x, pFoot.y, 4.5, 0, Math.PI * 2); ctx.fill();

      ctx.fillStyle = '#f4f4f5';
      ctx.font = 'bold 10.5px ui-monospace, monospace';
      if (b === 7) {
        ctx.fillStyle = '#34d399';
        ctx.fillRect(108, h - 42, 32, 10);
        ctx.fillStyle = '#fb7185';
        ctx.fillRect(108, h - 24, 152, 10);
        ctx.font = 'bold 9.5px ui-monospace, monospace';
        ctx.fillStyle = '#6ee7b7';
        ctx.fillText('Analytic IK', 12, h - 33);
        ctx.fillText('<0.05ms (0 loop)', 146, h - 33);
        ctx.fillStyle = '#fda4af';
        ctx.fillText('Jacobian IK', 12, h - 15);
        ctx.fillText('0.85ms + Singular', 152, h - 15);
      } else {
        ctx.fillText(`Yaw=${Math.round(this.ikYawDeg)}° | Lever=${Math.round(this.ikReachMm - 54)}mm | Z=${Math.round(this.ikLiftMm)}mm`, 10, h - 7);
      }
      return;
    }

    if (b === 10 || b === 11) {
      const pulse = 0.55 + 0.45 * Math.sin(this.clockTime * 6.0);
      ctx.fillStyle = this.cadBuildPhase >= 10 ? '#34d399' : '#38bdf8';
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText(
        this.cadBuildPhase >= 10 ? '✓ 15 STLS WATERTIGHT · VERIFIED' : 'LIVE AGENT CAD VERIFICATION',
        12,
        16
      );
      ctx.fillStyle = '#a1a1aa';
      ctx.fillText(`${this.cadMeshesMounted}/${this.cadParts.length || 136}`, w - 62, 16);

      // 6-Leg Assembly Progress Strip: [L1] [R1] [L2] [R2] [L3] [R3]
      const boxW = (w - 24 - 25) / 6;
      for (let k = 0; k < 6; k++) {
        const bx = 12 + k * (boxW + 5);
        const mounted = this.cadLegsMounted[k];
        const isActive = this.cadActiveLegIdx === k;
        ctx.fillStyle = isActive ? 'rgba(240, 90, 40, 0.22)' : mounted ? 'rgba(52, 211, 153, 0.16)' : '#141418';
        ctx.strokeStyle = isActive ? '#f05a28' : mounted ? '#34d399' : '#27272a';
        ctx.lineWidth = isActive ? 1.8 : 1.2;
        ctx.fillRect(bx, 26, boxW, 24);
        ctx.strokeRect(bx, 26, boxW, 24);

        ctx.fillStyle = isActive ? '#fdba74' : mounted ? '#6ee7b7' : '#71717a';
        ctx.font = 'bold 9.5px ui-monospace, monospace';
        ctx.fillText(LEG_NAMES[k], bx + boxW * 0.5 - 7, 42);
      }

      // 4 Live Parametric Constraint Rows
      const checks = [
        { lbl: 'Chassis Deck', val: '180 × 128 mm', ok: this.cadBuildPhase >= 1 },
        { lbl: 'Leg Geometry', val: '54 / 70 / 92 mm', ok: this.cadBuildPhase >= 4 },
        { lbl: 'PETG Clearance', val: '0.25 mm (M3)', ok: this.cadBuildPhase >= 3 },
        { lbl: 'Trimesh + VTK', val: 'Watertight · 1.93kg', ok: this.cadBuildPhase >= 10 },
      ];
      checks.forEach((chk, idx) => {
        const ry = 66 + idx * 21;
        ctx.fillStyle = chk.ok ? '#34d399' : `rgba(56, 189, 248, ${0.4 + pulse * 0.4})`;
        ctx.font = 'bold 10px ui-monospace, monospace';
        ctx.fillText(chk.ok ? '✓' : '·', 14, ry);
        ctx.fillStyle = chk.ok ? '#e4e4e7' : '#a1a1aa';
        ctx.fillText(chk.lbl, 28, ry);
        ctx.fillStyle = chk.ok ? '#6ee7b7' : '#71717a';
        ctx.fillText(chk.val, 146, ry);
      });

      return;
    }

    if (b === 9) {
      const tau = (this.massKg / 1.88) * 1.91;
      const stall = tau > 2.94;
      const barW = clamp((tau / 3.8) * (w - 36), 10, w - 36);
      const capX = 18 + (2.94 / 3.8) * (w - 36);
      const busV = Math.max(9.6, 12.0 - 0.55 * tau);

      ctx.fillStyle = '#f4f4f5';
      ctx.font = 'bold 10.5px ui-monospace, monospace';
      ctx.fillText(`Peak Femur Torque: ${tau.toFixed(2)} N·m`, 18, 20);
      ctx.fillStyle = stall ? '#fb7185' : '#38bdf8';
      ctx.fillText(`3S Bus: ${busV.toFixed(1)}V`, w - 98, 20);

      ctx.fillStyle = '#1c1c22';
      ctx.fillRect(18, 28, w - 36, 18);
      ctx.fillStyle = stall ? '#fb7185' : '#34d399';
      ctx.fillRect(18, 28, barW, 18);

      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(capX, 24); ctx.lineTo(capX, 50); ctx.stroke();
      ctx.fillStyle = '#fda4af';
      ctx.font = 'bold 9px ui-monospace, monospace';
      ctx.fillText('2.94 N·m Stall Wall', capX - 54, 62);

      // Concrete Ideal Motor vs Real BAM v2 (Lag + Stribeck + Voltage Sag)
      const gX = 18;
      const gY = 74;
      const gW = w - 36;
      const gH = 68;
      ctx.fillStyle = '#0a0a0f';
      ctx.strokeStyle = 'rgba(255,255,255,0.1)';
      ctx.fillRect(gX, gY, gW, gH);
      ctx.strokeRect(gX, gY, gW, gH);

      const nPts = 44;
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.78)';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i < nPts; i++) {
        const ph = (i / (nPts - 1)) * Math.PI * 2.2 - this.clockTime * 3.0;
        const val = Math.sin(ph);
        const px = gX + 6 + (i / (nPts - 1)) * (gW - 12);
        const py = gY + gH * 0.5 - val * (gH * 0.36);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      const sagGain = stall ? 0.52 : clamp(1.0 - (tau / 2.94) * 0.25, 0.55, 0.96);
      ctx.strokeStyle = stall ? '#fb7185' : '#f59e0b';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i < nPts; i++) {
        const ph = (i / (nPts - 1)) * Math.PI * 2.2 - this.clockTime * 3.0 - 0.52;
        const raw = Math.sin(ph);
        // Stribeck deadband near zero crossing + LiPo sag compression
        const stribeck = Math.abs(raw) < 0.16 ? 0.0 : raw * sagGain;
        const px = gX + 6 + (i / (nPts - 1)) * (gW - 12);
        const py = gY + gH * 0.5 - stribeck * (gH * 0.36);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.font = 'bold 8.5px ui-monospace, monospace';
      ctx.fillStyle = '#7dd3fc';
      ctx.fillText('-- Ideal Sim (0ms)', gX + 6, gY + 11);
      ctx.fillStyle = stall ? '#fda4af' : '#fbbf24';
      ctx.fillText('— BAM v2 (30ms Lag + Stribeck)', gX + 106, gY + 11);

      ctx.fillStyle = stall ? '#fb7185' : '#6ee7b7';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText(
        stall
          ? `STALL & VOLTAGE SAG! Margin ${(2.94 / tau).toFixed(2)}×`
          : `BAM v2 Dynamic Margin ${(2.94 / tau).toFixed(2)}× · Healthy ✓`,
        18,
        h - 8
      );
      return;
    }

    if (b === 12) {
      const visorY = 54;
      ctx.fillStyle = '#27272a';
      ctx.fillRect(20, visorY, 44, 22);
      ctx.fillStyle = '#f4f4f5';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText(this.visorFixed ? '±6° SHROUD' : 'WIDE CONE', 20, visorY - 6);

      const legX = 148;
      const legY = 82 + Math.sin(this.clockTime * 3.2) * 10;
      ctx.fillStyle = '#f05a28';
      ctx.beginPath(); ctx.arc(legX, legY, 16, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#f4f4f5';
      ctx.fillText('L1 Swing', legX - 24, legY + 28);

      const hitLeg = !this.visorFixed && legY < 88;
      ctx.fillStyle = this.visorFixed ? 'rgba(52, 211, 153, 0.22)' : 'rgba(251, 113, 133, 0.26)';
      ctx.strokeStyle = this.visorFixed ? '#34d399' : '#fb7185';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(64, visorY + 11);
      ctx.lineTo(this.visorFixed ? w - 18 : legX - 12, this.visorFixed ? visorY - 6 : legY - 8);
      ctx.lineTo(this.visorFixed ? w - 18 : legX - 12, this.visorFixed ? visorY + 18 : legY + 12);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      if (!this.visorFixed && hitLeg) {
        ctx.fillStyle = '#fb7185';
        ctx.fillText('✕ FALSE HIT', legX - 30, visorY - 6);
      }

      ctx.fillStyle = this.visorFixed ? '#34d399' : '#fb7185';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText(
        this.visorFixed
          ? '✓ ±6° SHROUD + FK MASK -> 63-PT GRID'
          : '! WIDE CONE CATCHES L1 FEMUR',
        18,
        h - 10
      );
      return;
    }

    if (b === 13) {
      const drawFrame = (ox: number, oy: number, rotDeg: number, lbl: string, sub: string, ok: boolean) => {
        ctx.save();
        ctx.translate(ox, oy);
        ctx.rotate((rotDeg * Math.PI) / 180);
        ctx.lineWidth = 2.6;
        // X axis
        ctx.strokeStyle = '#fb7185';
        ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(36, 0); ctx.stroke();
        // Y/Z axis
        ctx.strokeStyle = ok ? '#34d399' : '#f59e0b';
        ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(0, -36); ctx.stroke();
        ctx.restore();
        ctx.fillStyle = ok ? '#34d399' : '#fb7185';
        ctx.font = 'bold 10.5px ui-monospace, monospace';
        ctx.fillText(lbl, ox - 34, oy + 26);
        ctx.fillStyle = '#a1a1aa';
        ctx.font = '10px ui-monospace, monospace';
        ctx.fillText(sub, ox - 34, oy + 40);
      };

      drawFrame(68, 92, 0, 'CAD STL', '+X fwd / +Y hip', true);
      drawFrame(204, 92, this.axisBugActive ? 90 : 0, this.axisBugActive ? 'MUJOCO (90°)' : 'MUJOCO PARITY', this.axisBugActive ? 'Twist collapse!' : 'SHA-256 LOCK ✓', !this.axisBugActive);

      ctx.strokeStyle = this.axisBugActive ? '#fb7185' : '#34d399';
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(116, 82); ctx.lineTo(156, 82); ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = this.axisBugActive ? '#fda4af' : '#6ee7b7';
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText(this.axisBugActive ? '! verifyPolicyIntegrity(): HASH MISMATCH' : '✓ SHA-256: CAD / RL / WASM Locked', 16, h - 14);
      return;
    }

    if (b === 15) {
      // Left Half: Live Raw vs. 3-Sample Median Filter (Sensors focus) OR 2D SLAM + A* Mini-Map
      const mapX = 10;
      const mapY = 12;
      const cell = 13;
      const colsG = 10;
      const rowsG = 9;
      const boxW = colsG * cell;
      const boxH = rowsG * cell;
      ctx.fillStyle = '#0a0a0f';
      ctx.strokeStyle = 'rgba(255,255,255,0.1)';
      ctx.strokeRect(mapX, mapY, boxW, boxH);

      if (this.brainFocusMode === 'lower') {
        // Left Half: Concrete Ideal Sim Motor vs Real BAM v2 Wave
        ctx.strokeStyle = 'rgba(255,255,255,0.06)';
        for (let r = 1; r <= 3; r++) {
          const gy = mapY + (r / 4) * boxH;
          ctx.beginPath(); ctx.moveTo(mapX, gy); ctx.lineTo(mapX + boxW, gy); ctx.stroke();
        }
        const nPts = 32;
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let i = 0; i < nPts; i++) {
          const ph = (i / (nPts - 1)) * Math.PI * 2.2 - this.clockTime * 3.2;
          const px = mapX + 6 + (i / (nPts - 1)) * (boxW - 12);
          const py = mapY + boxH * 0.5 - Math.sin(ph) * (boxH * 0.34);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2.3;
        ctx.beginPath();
        for (let i = 0; i < nPts; i++) {
          const ph = (i / (nPts - 1)) * Math.PI * 2.2 - this.clockTime * 3.2 - 0.52;
          const s = Math.sin(ph);
          const bamVal = Math.abs(s) < 0.16 ? 0.0 : s * 0.82;
          const px = mapX + 6 + (i / (nPts - 1)) * (boxW - 12);
          const py = mapY + boxH * 0.5 - bamVal * (boxH * 0.34);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.font = 'bold 8.5px ui-monospace, monospace';
        ctx.fillStyle = '#7dd3fc';
        ctx.fillText('-- Ideal (0ms)', mapX + 6, mapY + 14);
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('— BAM (30ms+Fric)', mapX + 6, mapY + boxH - 8);
        ctx.fillStyle = '#a1a1aa';
        ctx.font = 'bold 9px ui-monospace, monospace';
        ctx.fillText('BAM v2 MOTOR PHYSICS', mapX + 2, mapY + boxH + 13);
      } else if (this.brainFocusMode === 'sensors') {
        ctx.strokeStyle = 'rgba(255,255,255,0.06)';
        for (let r = 1; r <= 3; r++) {
          const gy = mapY + (r / 4) * boxH;
          ctx.beginPath(); ctx.moveTo(mapX, gy); ctx.lineTo(mapX + boxW, gy); ctx.stroke();
        }
        const nPts = 28;
        const shift = Math.floor(this.clockTime * 7);
        const rawVals: number[] = [];
        for (let i = 0; i < nPts; i++) {
          const tIdx = i + shift;
          const trueDist = 0.62 - 0.14 * Math.sin(tIdx * 0.18);
          const spike = tIdx % 9 === 4 ? -0.38 : 0;
          rawVals.push(clamp(trueDist + spike, 0.12, 0.88));
        }

        ctx.strokeStyle = '#fb7185';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        for (let i = 0; i < nPts; i++) {
          const px = mapX + 6 + (i / (nPts - 1)) * (boxW - 12);
          const py = mapY + (1 - rawVals[i]) * (boxH - 22) + 6;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.strokeStyle = '#34d399';
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        for (let i = 0; i < nPts; i++) {
          const a = rawVals[Math.max(0, i - 2)];
          const bV = rawVals[Math.max(0, i - 1)];
          const c = rawVals[i];
          const med = a + bV + c - Math.min(a, bV, c) - Math.max(a, bV, c);
          const px = mapX + 6 + (i / (nPts - 1)) * (boxW - 12);
          const py = mapY + (1 - med) * (boxH - 22) + 6;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        ctx.font = 'bold 8.5px ui-monospace, monospace';
        ctx.fillStyle = '#fda4af';
        ctx.fillText('Raw Spike', mapX + 6, mapY + boxH - 6);
        ctx.fillStyle = '#6ee7b7';
        ctx.fillText('Median3 ✓', mapX + 68, mapY + boxH - 6);

        ctx.fillStyle = '#a1a1aa';
        ctx.font = 'bold 9px ui-monospace, monospace';
        ctx.fillText('MEDIAN-3 FILTER', mapX + 4, mapY + boxH + 13);
      } else {
        for (let gx = 0; gx < colsG; gx++) {
          for (let gy = 0; gy < rowsG; gy++) {
            const isWall = this.brainScenario !== 'step' && gy === 1 && gx >= 2 && gx <= 7;
            const isStep = this.brainScenario !== 'lidar' && gx >= 4 && gx <= 6 && gy >= 3 && gy <= 6;
            ctx.fillStyle = isWall ? '#fb7185' : isStep ? 'rgba(245, 158, 11, 0.55)' : 'rgba(255, 255, 255, 0.06)';
            ctx.fillRect(mapX + gx * cell + 1, mapY + gy * cell + 1, cell - 2, cell - 2);
          }
        }

        const sweep = Math.sin(this.clockTime * 3.0) * 0.14;
        ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
        ctx.beginPath();
        ctx.moveTo(mapX + 18, mapY + 58);
        ctx.lineTo(mapX + 112, mapY + 34 + sweep * 55);
        ctx.lineTo(mapX + 112, mapY + 82 + sweep * 55);
        ctx.closePath();
        ctx.fill();

        ctx.strokeStyle = '#34d399';
        ctx.lineWidth = 2.6;
        ctx.setLineDash([5, 4]);
        ctx.lineDashOffset = -this.clockTime * 22;
        ctx.beginPath();
        ctx.moveTo(mapX + 18, mapY + 58);
        if (this.brainScenario === 'step') {
          ctx.lineTo(mapX + 68, mapY + 58);
          ctx.lineTo(mapX + 122, mapY + 58);
        } else {
          ctx.lineTo(mapX + 54, mapY + 72);
          ctx.lineTo(mapX + 88, mapY + 92);
          ctx.lineTo(mapX + 120, mapY + 74);
        }
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = '#38bdf8';
        ctx.beginPath();
        ctx.arc(mapX + 18, mapY + 58, 4.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#a1a1aa';
        ctx.font = 'bold 9px ui-monospace, monospace';
        ctx.fillText('2D SLAM + A*', mapX + 4, mapY + boxH + 13);
      }

      const bx = 154;
      const bw = w - bx - 10;
      if (this.brainFocusMode === 'lower') {
        ctx.fillStyle = '#0a0a0f';
        ctx.strokeStyle = 'rgba(255,255,255,0.1)';
        ctx.fillRect(bx, mapY, bw, boxH);
        ctx.strokeRect(bx, mapY, bw, boxH);
        const rows = [
          { lbl: 'FLAT', bam: 1.0 },
          { lbl: 'TUNNEL', bam: 1.0 },
          { lbl: 'STAIR+GAP', bam: 1.0 },
          { lbl: 'RUBBLE', bam: 0.69 },
        ];
        rows.forEach((row, idx) => {
          const ry = mapY + 12 + idx * 26;
          ctx.fillStyle = '#d4d4d8';
          ctx.font = 'bold 8.5px ui-monospace, monospace';
          ctx.fillText(row.lbl, bx + 8, ry + 8);
          ctx.fillStyle = '#27272a';
          ctx.fillRect(bx + 64, ry, bw - 96, 9);
          ctx.fillStyle = '#34d399';
          ctx.fillRect(bx + 64, ry, (bw - 96) * row.bam, 9);
          ctx.fillStyle = '#6ee7b7';
          ctx.fillText(`${Math.round(row.bam * 100)}%`, bx + bw - 28, ry + 8);
        });
        ctx.fillStyle = '#34d399';
        ctx.font = 'bold 9px ui-monospace, monospace';
        ctx.fillText('SIM2SIM TRANSFER (20-40ms)', bx + 2, mapY + boxH + 13);
      } else if (this.brainFocusMode === 'sensors') {
        const zSize = 13;
        const zx0 = bx + 16;
        const zy0 = 14;
        const scanRow = Math.floor(this.clockTime * 6) % 8;
        for (let zr = 0; zr < 8; zr++) {
          for (let zc = 0; zc < 8; zc++) {
            const onWall = this.brainScenario !== 'step' && zc <= 1 && zr >= 1 && zr <= 5;
            const onStep = this.brainScenario !== 'lidar' && zr >= 3 && zr <= 5 && zc >= 2 && zc <= 6;
            ctx.fillStyle = onWall
              ? 'rgba(251, 113, 133, 0.82)'
              : onStep
                ? 'rgba(245, 158, 11, 0.85)'
                : 'rgba(52, 211, 153, 0.28)';
            ctx.fillRect(zx0 + zc * zSize + 1, zy0 + zr * zSize + 1, zSize - 2, zSize - 2);
            if (zr === scanRow) {
              ctx.strokeStyle = 'rgba(56, 189, 248, 0.78)';
              ctx.lineWidth = 1;
              ctx.strokeRect(zx0 + zc * zSize + 1, zy0 + zr * zSize + 1, zSize - 2, zSize - 2);
            }
          }
        }
        ctx.fillStyle = '#38bdf8';
        ctx.font = 'bold 9px ui-monospace, monospace';
        ctx.fillText('8×8 (64-ZONE) -> 9×7 ΔZ', bx + 2, mapY + boxH + 13);
      } else {
        const drawNode = (ny: number, nh: number, col: string, l1: string, l2: string) => {
          ctx.fillStyle = '#14141a';
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.5;
          ctx.fillRect(bx, ny, bw, nh);
          ctx.strokeRect(bx, ny, bw, nh);
          ctx.fillStyle = col;
          ctx.font = 'bold 9.5px ui-monospace, monospace';
          ctx.fillText(l1, bx + 8, ny + 14);
          ctx.fillStyle = '#d4d4d8';
          ctx.font = '9px ui-monospace, monospace';
          ctx.fillText(l2, bx + 8, ny + 26);
        };

        drawNode(12, 33, '#38bdf8', 'UPPER · 10Hz', 'ToF+Med3->SLAM');
        drawNode(62, 33, '#34d399', 'LOWER · 50Hz', 'PPO 250D/132D');
        drawNode(112, 30, this.brainScenario === 'lidar' ? '#fb7185' : '#f05a28', 'SERVOS · 200Hz', this.brainScenario === 'lidar' ? '2.45kg STALL!' : 'BAM < 2.94 Nm');

        const p1Y = 45 + ((this.clockTime * 1.4) % 1) * 17;
        const p2Y = 95 + ((this.clockTime * 1.9) % 1) * 17;
        ctx.fillStyle = '#f59e0b';
        ctx.beginPath(); ctx.arc(bx + bw * 0.5, p1Y, 3.2, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#34d399';
        ctx.beginPath(); ctx.arc(bx + bw * 0.5, p2Y, 3.2, 0, Math.PI * 2); ctx.fill();
      }

      ctx.fillStyle = this.brainScenario === 'lidar' ? '#fb7185' : '#34d399';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText(
        this.brainScenario === 'lidar'
          ? '⚠ LiDAR +220g OVERLOAD | Use VL53L8CX ToF Array (<25g)!'
          : `CMD: vx=+0.32 ωz=${this.brainScenario === 'step' ? '0.00' : '-0.28'} | ToF Array <25g OK`,
        10,
        h - 8
      );
      return;
    }

    // Beat 16: Empty X-Ray Belly vs Front 8×8 ToF + Odometry Memory -> 63-pt Grid
    if (b === 16) {
      const mapX = 10;
      const mapY = 12;
      const boxW = 132;
      const boxH = 117;
      ctx.fillStyle = '#0a0a0f';
      ctx.strokeStyle = 'rgba(255,255,255,0.1)';
      ctx.fillRect(mapX, mapY, boxW, boxH);
      ctx.strokeRect(mapX, mapY, boxW, boxH);

      ctx.fillStyle = '#38bdf8';
      ctx.fillRect(mapX + 14, mapY + 34, 42, 14);
      ctx.fillStyle = '#fda4af';
      ctx.font = 'bold 8px ui-monospace, monospace';
      ctx.fillText('NO BELLY SENSOR', mapX + 10, mapY + 62);
      const floorY = mapY + boxH - 18;
      ctx.strokeStyle = '#52525b';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(mapX + 6, floorY); ctx.lineTo(mapX + boxW - 6, floorY); ctx.stroke();
      ctx.strokeStyle = 'rgba(56,189,248,0.72)';
      for (let r = 0; r < 4; r++) {
        ctx.beginPath(); ctx.moveTo(mapX + 56, mapY + 41); ctx.lineTo(mapX + 68 + r * 14, floorY); ctx.stroke();
      }
      ctx.fillStyle = '#6ee7b7';
      ctx.font = 'bold 9px ui-monospace, monospace';
      ctx.fillText('EMPTY X-RAY BELLY', mapX + 4, mapY + boxH + 13);

      // Right half: Live scrolling 9×7 ΔZ mini-heatmap
      const bx = 154;
      const bw = w - bx - 10;
      ctx.fillStyle = '#0a0a0f';
      ctx.strokeStyle = 'rgba(255,255,255,0.1)';
      ctx.fillRect(bx, mapY, bw, boxH);
      ctx.strokeRect(bx, mapY, bw, boxH);
      const cw = (bw - 18) / 9;
      const ch = (boxH - 20) / 7;
      for (let r = 0; r < 9; r++) {
        const gx = -0.10 + (r / 8) * 0.40;
        const underBelly = gx < 0.095;
        for (let c = 0; c < 7; c++) {
          const gz = -0.15 + (c / 6) * 0.30;
          const onObs = Math.abs(gx - this.fkObstacleX) <= 0.070 && Math.abs(gz) <= 0.11;
          ctx.fillStyle = onObs
            ? (this.fkObstacleKind === 'step' ? '#f59e0b' : '#27272a')
            : underBelly ? 'rgba(52, 211, 153, 0.48)' : 'rgba(56, 189, 248, 0.48)';
          ctx.fillRect(bx + 9 + r * cw + 1, mapY + 10 + c * ch + 1, cw - 2, ch - 2);
        }
      }
      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 9px ui-monospace, monospace';
      ctx.fillText('9×7 (63-pt) ΔZ CARPET', bx + 2, mapY + boxH + 13);
      ctx.fillStyle = '#6ee7b7';
      ctx.fillText(`✓ Odom + Front ToF -> 63 ΔZ (${this.fkObstacleKind.toUpperCase()})`, 10, h - 8);
      return;
    }

    // Beat 17: Canopy Side ToF FK Leg Masking (L1 & L2) + sensor_filter.ts Waveform
    if (b === 17) {
      const mapX = 10;
      const mapY = 12;
      const boxW = 132;
      const boxH = 117;
      ctx.fillStyle = '#0a0a0f';
      ctx.strokeStyle = 'rgba(255,255,255,0.1)';
      ctx.fillRect(mapX, mapY, boxW, boxH);
      ctx.strokeRect(mapX, mapY, boxW, boxH);

      // Top-down wall at top edge (0.23m) + Canopy body + Side ToF cone + L1 / L2 legs
      ctx.fillStyle = 'rgba(251, 113, 133, 0.35)';
      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 1.5;
      ctx.fillRect(mapX + 10, mapY + 10, boxW - 20, 8);
      ctx.strokeRect(mapX + 10, mapY + 10, boxW - 20, 8);
      ctx.fillStyle = '#fda4af';
      ctx.font = 'bold 8px ui-monospace, monospace';
      ctx.fillText('0.23m SIDE WALL', mapX + 26, mapY + 27);

      const snsX = mapX + 64;
      const snsY = mapY + boxH - 22;
      ctx.fillStyle = '#38bdf8';
      ctx.fillRect(snsX - 24, snsY, 48, 16);
      ctx.fillStyle = '#d4d4d8';
      ctx.fillText('SIDE ToF', snsX - 20, snsY + 11);

      const lift1 = this.fkHighLiftDemo ? Math.max(0, Math.sin(this.clockTime * 2.1 + Math.PI)) : 0.25;
      const lift2 = this.fkHighLiftDemo ? Math.max(0, Math.sin(this.clockTime * 2.1)) : 0.25;
      const drawTopLeg = (lx: number, lift: number, label: string) => {
        const yTip = snsY - 22 - lift * 18;
        ctx.strokeStyle = lift > 0.5 ? '#f59e0b' : '#71717a';
        ctx.lineWidth = 4;
        ctx.beginPath(); ctx.moveTo(lx, snsY); ctx.lineTo(lx, yTip); ctx.stroke();
        ctx.fillStyle = '#e4e4e7';
        ctx.font = 'bold 8px ui-monospace, monospace';
        ctx.fillText(label, lx - 6, yTip - 4);
      };
      drawTopLeg(snsX + 20, lift1, 'L1');
      drawTopLeg(snsX - 18, lift2, 'L2');

      const rays = [-0.40, -0.20, 0.0, 0.20, 0.40];
      for (const ang of rays) {
        const hitsL2 = ang < -0.10 && lift2 > 0.48;
        const hitsL1 = ang > 0.10 && lift1 > 0.48;
        const hitLeg = hitsL1 || hitsL2;
        const len = hitLeg ? 34 : 74;
        const ex = snsX + Math.sin(ang) * len;
        const ey = snsY - Math.cos(ang) * len;
        ctx.strokeStyle = hitLeg ? (this.fkMaskEnabled ? '#a855f7' : '#fb7185') : '#34d399';
        ctx.lineWidth = hitLeg ? 1.5 : 1.9;
        ctx.setLineDash(hitLeg ? [2, 2] : []);
        ctx.beginPath(); ctx.moveTo(snsX, snsY); ctx.lineTo(ex, ey); ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.fillStyle = '#a1a1aa';
      ctx.font = 'bold 9px ui-monospace, monospace';
      ctx.fillText('CANOPY SIDE ToF (-Z)', mapX + 4, mapY + boxH + 13);

      // Right Half: ACTUAL LIVE ToFSensorFilter Output (Raw Side Spike vs FK Mask + Median3)
      const bx = 154;
      const bw = w - bx - 10;
      ctx.fillStyle = '#0a0a0f';
      ctx.strokeStyle = 'rgba(255,255,255,0.1)';
      ctx.fillRect(bx, mapY, bw, boxH);
      ctx.strokeRect(bx, mapY, bw, boxH);

      const distToY = (d: number) => mapY + boxH - 12 - clamp(d / 0.28, 0, 1) * (boxH - 28);
      const yWall = distToY(0.23);
      const yThresh = distToY(0.14);
      ctx.strokeStyle = 'rgba(251, 113, 133, 0.35)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(bx + 6, yThresh); ctx.lineTo(bx + bw - 6, yThresh); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#fda4af';
      ctx.font = 'bold 8px ui-monospace, monospace';
      ctx.fillText('0.14m gate', bx + 6, yThresh + 10);
      ctx.fillStyle = '#6ee7b7';
      ctx.fillText('0.23m Wall', bx + 6, yWall - 5);

      const nPts = this.beat17RawHist.length;
      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([3, 2]);
      ctx.beginPath();
      for (let i = 0; i < nPts; i++) {
        const idx = (this.beat17HistHead + i) % nPts;
        const px = bx + 10 + (i / (nPts - 1)) * (bw - 20);
        const py = distToY(this.beat17RawHist[idx]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = this.fkMaskEnabled ? '#34d399' : '#fb7185';
      ctx.lineWidth = 2.3;
      ctx.beginPath();
      for (let i = 0; i < nPts; i++) {
        const idx = (this.beat17HistHead + i) % nPts;
        const px = bx + 10 + (i / (nPts - 1)) * (bw - 20);
        const py = distToY(this.beat17FiltHist[idx]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 9px ui-monospace, monospace';
      ctx.fillText('LIVE SENSOR_FILTER.TS', bx + 2, mapY + boxH + 13);

      ctx.fillStyle = this.fkMaskEnabled ? '#34d399' : '#fb7185';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText(
        this.fkMaskEnabled
          ? `✓ Masked (${this.fkRayHitCount}/64) · Out: ${this.beat17FilteredOutM.toFixed(2)}m`
          : `! GHOST WALL · Out: ${this.beat17FilteredOutM.toFixed(2)}m (${this.fkRayHitCount} hits)`,
        10,
        h - 8
      );
      return;
    }

    if (b === 19) {
      ctx.fillStyle = '#a1a1aa';
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText('COMPLETE PIPELINE SUMMARY (6/6)', 14, 18);
      const steps = [
        '01 · Parametric Skeleton & Analytic IK',
        '02 · BAM v2 + WiredWhite 1.93 kg Cap',
        '03 · build123d CAD + 14/14 Clearances',
        '04 · Visors + 63-pt Grid + Side FK Mask',
        '05 · Two-Brain (10Hz SLAM -> 50Hz PPO)',
        '06 · 1:1 Browser MuJoCo WASM',
      ];
      steps.forEach((s, idx) => {
        const y = 40 + idx * 20;
        ctx.fillStyle = idx === 3 ? '#38bdf8' : '#6ee7b7';
        ctx.font = 'bold 9.5px ui-monospace, monospace';
        ctx.fillText(`✓ ${s}`, 16, y);
      });
      return;
    }

    // Beat 14 Stage 5: Concrete Domain Randomization + Sim-to-Real Transfer Matrix
    if (this.rlStage === 5) {
      const padX = 16;
      ctx.fillStyle = '#f4f4f5';
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText('DOMAIN RAND -> SIM2SIM TRANSFER', padX, 15);
      ctx.fillStyle = '#38bdf8';
      ctx.fillText('20–40ms', w - 62, 15);

      const drRanges = [
        { lbl: 'Friction μ (0.35–1.10)', col: '#38bdf8', ph: 0.0 },
        { lbl: 'UART Lag (20–40 ms)', col: '#f59e0b', ph: 1.4 },
        { lbl: 'Payload (±15% Mass)', col: '#fb7185', ph: 2.8 },
        { lbl: '3S Sag (10.6–12.6 V)', col: '#a855f7', ph: 4.1 },
      ];
      drRanges.forEach((dr, idx) => {
        const y = 26 + idx * 17;
        ctx.fillStyle = '#d4d4d8';
        ctx.font = 'bold 8.5px ui-monospace, monospace';
        ctx.fillText(dr.lbl, padX, y + 8);
        const bx0 = 148;
        const bw0 = w - bx0 - 16;
        ctx.fillStyle = '#1c1c24';
        ctx.fillRect(bx0, y + 1, bw0, 8);
        const u = 0.5 + 0.45 * Math.sin(this.clockTime * 2.1 + dr.ph);
        ctx.fillStyle = dr.col;
        ctx.fillRect(bx0, y + 1, bw0 * u, 8);
      });

      const perf = [
        { lbl: 'FLAT', base: 1.0, bam: 1.0 },
        { lbl: 'TUNNEL', base: 0.0, bam: 1.0 },
        { lbl: 'STAIR+GAP', base: 0.0, bam: 1.0 },
        { lbl: 'RUBBLE', base: 0.0, bam: 0.69 },
      ];
      ctx.fillStyle = '#a1a1aa';
      ctx.font = 'bold 8.5px ui-monospace, monospace';
      ctx.fillText('EVAL BENCHMARK (BASELINE 0% vs BAM v2):', padX, 106);
      perf.forEach((pf, idx) => {
        const y = 114 + idx * 15;
        ctx.fillStyle = '#e4e4e7';
        ctx.fillText(pf.lbl, padX, y + 8);
        const bx0 = 78;
        const bw0 = w - bx0 - 44;
        ctx.fillStyle = '#1c1c24';
        ctx.fillRect(bx0, y + 1, bw0, 8);
        ctx.fillStyle = '#34d399';
        ctx.fillRect(bx0, y + 1, bw0 * pf.bam, 8);
        ctx.fillStyle = '#6ee7b7';
        ctx.fillText(`${Math.round(pf.bam * 100)}%`, w - 38, y + 8);
      });
      return;
    }

    // Beat 11: Real-Time JsonMlpPolicyRunner Action Bars & Layer Activations
    const modeLabels = ['25 ENVS · 9 RESETS', 'policy_walk_bamv2.json', 'policy_wallclimb.json', 'policy_descent_bamv2.json', 'policy_righting_bamv2.json', 'DOMAIN RAND · 4-TERRAIN'];
    const acts = this.rlLastActivations;
    const padX = 16;

    ctx.fillStyle = '#f4f4f5';
    ctx.font = 'bold 10px ui-monospace, monospace';
    ctx.fillText(`MUJOCO: ${modeLabels[this.rlStage]}`, padX, 15);
    ctx.fillStyle = '#34d399';
    ctx.fillText(`t=${this.rlPlaybackTime.toFixed(1)}s · 18-DOF`, w - 102, 15);

    // Top half: 18 real action outputs [-1, +1]
    const barBoxY = 22;
    const barBoxH = 66;
    const midY = barBoxY + barBoxH / 2;
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.strokeRect(padX, barBoxY, w - 32, barBoxH);
    ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();

    const outVec = acts?.[acts.length - 1] ?? this.rlHeroLastAct;
    const bw = (w - 36) / 18;
    for (let i = 0; i < 18; i++) {
      const val = clamp(outVec[i] ?? 0, -1, 1);
      const bh = Math.abs(val) * (barBoxH * 0.44);
      ctx.fillStyle = val >= 0 ? '#34d399' : '#f05a28';
      ctx.fillRect(padX + 2 + i * bw, val >= 0 ? midY - bh : midY, Math.max(2, bw - 2.5), Math.max(1.5, bh));
    }

    // Bottom half: Real sampled neuron activations [132D -> 128 -> 128 -> 18D]
    const cols = [34, 114, 194, 272];
    const counts = [6, 7, 7, 6];
    const netTop = 100;
    const netH = h - netTop - 22;

    for (let cIdx = 0; cIdx < cols.length - 1; cIdx++) {
      for (let i = 0; i < counts[cIdx]; i++) {
        const y1 = netTop + (i / (counts[cIdx] - 1)) * netH;
        for (let j = 0; j < counts[cIdx + 1]; j++) {
          const y2 = netTop + (j / (counts[cIdx + 1] - 1)) * netH;
          ctx.strokeStyle = 'rgba(255,255,255,0.06)';
          ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(cols[cIdx], y1); ctx.lineTo(cols[cIdx + 1], y2); ctx.stroke();
        }
      }
    }
    cols.forEach((cx, cIdx) => {
      const layerVec = acts?.[Math.min(cIdx, (acts?.length ?? 1) - 1)];
      const len = layerVec?.length ?? 1;
      for (let i = 0; i < counts[cIdx]; i++) {
        const cy = netTop + (i / (counts[cIdx] - 1)) * netH;
        const sampleIdx = Math.floor((i / counts[cIdx]) * len);
        const mag = layerVec ? clamp(Math.abs(layerVec[sampleIdx] ?? 0) / 1.5, 0, 1) : 0.2;
        ctx.fillStyle = mag > 0.55 ? '#34d399' : mag > 0.25 ? '#7dd3fc' : '#3f3f46';
        ctx.beginPath(); ctx.arc(cx, cy, 3.0 + mag * 2.5, 0, Math.PI * 2); ctx.fill();
      }
    });
    ctx.fillStyle = '#d4d4d8';
    ctx.font = 'bold 10px ui-monospace, monospace';
    ctx.fillText('250/132D    128      128    19/18D Act', 18, h - 6);
  }

  /* ---------------- TOP CHROME & TELEMETRY ---------------- */
  private bindTopChrome(): void {
    document.getElementById('btn-prev')?.addEventListener('click', () => this.goToBeat(this.beatIdx - 1));
    document.getElementById('btn-next')?.addEventListener('click', () => this.goToBeat(this.beatIdx + 1));
    document.getElementById('btn-mp-replay')?.addEventListener('click', () => this.playMultiplayerBuild());

    document.querySelectorAll<HTMLElement>('[data-focus]').forEach((el) => {
      el.addEventListener('click', () => {
        const idx = parseInt(el.dataset.focus || '0', 10);
        this.openIdeTab(idx);
        const board = document.getElementById('mp-board');
        const cA = document.getElementById('cur-agent');
        const cY = document.getElementById('cur-yusuf');
        const card = document.getElementById(`mpc-${idx}`);
        const folder = document.getElementById(`tf-${idx}`);
        if (!board || !cA || !cY || !card || !folder) return;
        const bRect = board.getBoundingClientRect();
        const cRect = card.getBoundingClientRect();
        const fRect = folder.getBoundingClientRect();
        gsap.to(cA, { x: cRect.left - bRect.left + cRect.width * 0.65, y: cRect.top - bRect.top + cRect.height * 0.55, duration: 0.36, ease: 'back.out(1.4)' });
        gsap.to(cY, { x: fRect.left - bRect.left + fRect.width * 0.6, y: fRect.top - bRect.top + fRect.height * 0.5, duration: 0.4, ease: 'back.out(1.4)' });
      });
    });

    document.getElementById('btn-rl-director')?.addEventListener('click', () => this.playRlAgentDirector());
    document.querySelectorAll<HTMLButtonElement>('#rl-curriculum-bar [data-rl-stage]').forEach((pill) => {
      pill.addEventListener('click', () => {
        const st = parseInt(pill.dataset.rlStage || '0', 10) as 0 | 1 | 2 | 3 | 4 | 5;
        this.setRlStage(st);
      });
    });

    document.querySelectorAll<HTMLButtonElement>('#brain-focus-bar [data-brain-view]').forEach((pill) => {
      pill.addEventListener('click', () => {
        const v = (pill.dataset.brainView as 'tour' | 'sensors' | 'upper' | 'bridge' | 'lower') || 'tour';
        this.setTwoBrainView(v);
      });
    });

    document.querySelectorAll<HTMLElement>('#repo-tree-list .repo-item').forEach((item) => {
      item.addEventListener('click', () => {
        const targetBeat = parseInt(item.dataset.jump || '0', 10);
        this.goToBeat(targetBeat);
      });
    });

    this.chapterTabs.forEach((tab, cIdx) => {
      tab.addEventListener('click', () => {
        const firstBeat = BEATS.findIndex((b) => b.chapterIdx === cIdx);
        if (firstBeat >= 0) this.goToBeat(firstBeat);
      });
    });

    const timerBtn = document.getElementById('btn-timer');
    timerBtn?.addEventListener('click', () => {
      this.timerRunning = !this.timerRunning;
      timerBtn.classList.toggle('running', this.timerRunning);
    });
    timerBtn?.addEventListener('dblclick', () => {
      this.timerRunning = false;
      this.timerSec = 0;
      timerBtn.classList.remove('running');
      timerBtn.textContent = '00:00';
    });

    document.getElementById('btn-notes')?.addEventListener('click', () => this.openSpeakerNotesWindow());
    document.getElementById('btn-qa')?.addEventListener('click', () => this.toggleQa());
    document.getElementById('btn-qa-close')?.addEventListener('click', () => this.toggleQa(false));
    document.getElementById('qa-modal')?.addEventListener('click', (e) => {
      if (e.target === e.currentTarget) this.toggleQa(false);
    });

    window.addEventListener('keydown', (e) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;

      if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {
        e.preventDefault();
        this.goToBeat(this.beatIdx + 1);
      } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
        e.preventDefault();
        this.goToBeat(this.beatIdx - 1);
      } else if (e.key === '?' || e.key === '/') {
        this.toggleQa();
      } else if (e.key.toLowerCase() === 'n') {
        this.openSpeakerNotesWindow();
      } else if (e.key.toLowerCase() === 'r') {
        e.preventDefault();
        this.goToBeat(this.beatIdx);
      } else if (e.key === 'Escape') {
        this.toggleQa(false);
      } else if (e.key >= '1' && e.key <= '7') {
        const cIdx = parseInt(e.key, 10) - 1;
        const firstBeat = BEATS.findIndex((b) => b.chapterIdx === cIdx);
        if (firstBeat >= 0) this.goToBeat(firstBeat);
      }
    });
  }

  private toggleQa(force?: boolean): void {
    const on = force !== undefined ? force : !document.body.classList.contains('show-qa');
    document.body.classList.toggle('show-qa', on);
  }

  private initSpeakerNotesBridge(): void {
    try {
      if (typeof BroadcastChannel === 'undefined') return;
      this.notesChannel = new BroadcastChannel('spider_speaker_notes');
      this.notesChannel.onmessage = (ev) => {
        if (ev.data?.cmd === 'prev') this.goToBeat(this.beatIdx - 1);
        if (ev.data?.cmd === 'next') this.goToBeat(this.beatIdx + 1);
        if (ev.data?.cmd === 'sync') this.syncSpeakerNotesWindow();
      };
    } catch {
      this.notesChannel = null;
    }
  }

  private openSpeakerNotesWindow(): void {
    if (this.notesWin && !this.notesWin.closed) {
      this.notesWin.focus();
      this.syncSpeakerNotesWindow();
      return;
    }
    const w = window.open('', 'spider_speaker_notes', 'width=560,height=740,menubar=no,toolbar=no,location=no');
    if (!w) {
      alert('Popup blocked! Allow popups for localhost to open your private Speaker Notes window.');
      return;
    }
    this.notesWin = w;
    w.document.open();
    w.document.write(`<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>Yusuf — Private Speaker Notes (Do Not Share)</title>
<style>
  body { margin:0; background:#09090b; color:#f4f4f5; font-family:system-ui,-apple-system,sans-serif; display:flex; flex-direction:column; height:100vh; }
  header { padding:12px 18px; background:#111115; border-bottom:1px solid #27272a; display:flex; justify-content:space-between; align-items:center; font-family:ui-monospace,monospace; font-size:12px; }
  .pill { color:#fb7185; border:1px solid rgba(251,113,133,.4); padding:2px 8px; border-radius:999px; font-size:10.5px; }
  main { flex:1; overflow-y:auto; padding:22px 24px; display:flex; flex-direction:column; gap:14px; }
  .kicker { font-family:ui-monospace,monospace; font-size:11px; color:#7dd3fc; letter-spacing:.06em; }
  h1 { margin:0; font-size:21px; line-height:1.25; }
  .script { font-size:18.5px; line-height:1.68; color:#e4e4e7; white-space:pre-line; background:#141418; border:1px solid #27272a; border-left:4px solid #34d399; border-radius:10px; padding:18px 20px; }
  .next-box { font-size:13px; color:#a1a1aa; border-top:1px solid #27272a; padding-top:12px; }
  footer { padding:12px 18px; background:#111115; border-top:1px solid #27272a; display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  button { padding:10px 14px; border-radius:8px; border:1px solid #3f3f46; background:#18181b; color:#f4f4f5; font-size:14px; font-weight:600; cursor:pointer; }
  button.primary { background:#f05a28; border-color:#f05a28; color:#fff; }
</style>
</head>
<body>
  <header>
    <span id="sn-step">1 / 16</span>
    <span class="pill">PRIVATE TELEPROMPTER (DO NOT SHARE)</span>
  </header>
  <main>
    <div class="kicker" id="sn-kicker"></div>
    <h1 id="sn-title"></h1>
    <div class="script" id="sn-body"></div>
    <div class="next-box" id="sn-next"></div>
  </main>
  <footer>
    <button id="sn-prev">← Back</button>
    <button class="primary" id="sn-next-btn">Next Slide →</button>
  </footer>
  <script>
    const ch = new BroadcastChannel('spider_speaker_notes');
    document.getElementById('sn-prev').onclick = () => ch.postMessage({ cmd: 'prev' });
    document.getElementById('sn-next-btn').onclick = () => ch.postMessage({ cmd: 'next' });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowRight' || e.key === ' ') { e.preventDefault(); ch.postMessage({ cmd: 'next' }); }
      if (e.key === 'ArrowLeft') { e.preventDefault(); ch.postMessage({ cmd: 'prev' }); }
    });
    ch.onmessage = (ev) => {
      const d = ev.data;
      if (!d || d.cmd !== 'update') return;
      document.getElementById('sn-step').textContent = d.step;
      document.getElementById('sn-kicker').textContent = d.kicker;
      document.getElementById('sn-title').textContent = d.title;
      document.getElementById('sn-body').textContent = d.notes;
      document.getElementById('sn-next').textContent = d.nextTitle ? ('Up next: ' + d.nextTitle) : 'End of presentation (Open Q&A)';
    };
    ch.postMessage({ cmd: 'sync' });
  </script>
</body>
</html>`);
    w.document.close();
    this.syncSpeakerNotesWindow();
  }

  private syncSpeakerNotesWindow(): void {
    const beat = BEATS[this.beatIdx];
    const nextBeat = BEATS[this.beatIdx + 1];
    if (!beat) return;
    this.notesChannel?.postMessage({
      cmd: 'update',
      step: `${this.beatIdx + 1} / ${BEATS.length}`,
      kicker: beat.kicker,
      title: beat.title,
      notes: beat.speakerNotes,
      nextTitle: nextBeat?.title ?? '',
    });
  }

  private initTelemetryBridge(): void {
    try {
      if (typeof BroadcastChannel === 'undefined') return;
      this.telChannel = new BroadcastChannel('spider_webinar_telemetry');
      this.telChannel.onmessage = (ev) => {
        const d = ev.data;
        if (!d) return;
        const pill = document.getElementById('sim-link-pill');
        if (pill) {
          pill.textContent = '● LIVE LINKED';
          pill.style.color = '#34d399';
        }
        const vx = document.getElementById('sim-vx');
        const vb = document.getElementById('sim-vbus');
        const z = document.getElementById('sim-z');
        if (vx && typeof d.vx === 'number') vx.textContent = d.vx.toFixed(2);
        if (vb && typeof d.vBus === 'number') vb.textContent = d.vBus.toFixed(1);
        if (z && typeof d.z === 'number') z.textContent = d.z.toFixed(2);

        if (Array.isArray(d.legTorques)) {
          for (let i = 0; i < 6; i++) {
            const nm = d.legTorques[i] ?? 0;
            const bar = document.getElementById(`sbar-${i}`);
            const val = document.getElementById(`sval-${i}`);
            if (bar) {
              bar.style.width = `${clamp((nm / 2.94) * 100, 4, 100).toFixed(0)}%`;
              bar.style.background = nm > 2.4 ? '#fb7185' : nm > 1.8 ? '#f59e0b' : '#f4f4f5';
            }
            if (val) val.textContent = `${nm.toFixed(1)} Nm`;
          }
        }
        if (Array.isArray(d.contacts)) {
          for (let i = 0; i < 6; i++) {
            document.getElementById(`sled-${i}`)?.classList.toggle('on', Boolean(d.contacts[i]));
          }
        }
      };
    } catch {
      this.telChannel = null;
    }
  }

  private animateLive3dFrame(dt: number): void {
    if (this.cadParts.length === 0) return;

    if (this.beatIdx === 2) {
      this.toolBattleTime += dt;
      const t = this.toolBattleTime;

      // Animate 9 parallel PPO robots (right side) running fast synchronized tripod gaits
      for (const bot of this.toolPpoRobots) {
        const ph = t * 5.2 + bot.phase;
        const s = Math.sin(ph);
        const c = Math.cos(ph);
        for (let k = 0; k < 6; k++) {
          const isA = k === 0 || k === 3 || k === 4;
          const sw = isA ? s : -s;
          const lift = Math.max(0, sw) * 0.28;
          const yaw = (isA ? c : -c) * 0.14 * (k % 2 === 0 ? 1 : -1);
          bot.yawPivots[k].rotation.y = -(bot.baseYaws[k] + yaw);
          bot.hipPivots[k].rotation.x = -0.558505 - lift;
          bot.kneePivots[k].rotation.x = 1.745329 + lift * 0.65;
        }
      }

      // Stream 18 data packets continuously from parallel PPO robots up to GPU CUDA node
      for (const pkt of this.toolDataPackets) {
        const u = (t * 0.85 + pkt.offset) % 1.0;
        pkt.mesh.position.lerpVectors(pkt.start, pkt.end, u);
        pkt.mesh.position.y += Math.sin(u * Math.PI) * 0.08;
      }

      // Animate 1 slow SAC/TD3 robot + growing heavy Replay Buffer block tower (left side)
      if (this.toolSacRobot) {
        const ph = t * 1.4;
        const s = Math.sin(ph);
        for (let k = 0; k < 6; k++) {
          const isA = k === 0 || k === 3 || k === 4;
          const sw = isA ? s : -s;
          const lift = Math.max(0, sw) * 0.14;
          this.toolSacRobot.hipPivots[k].rotation.x = -0.558505 - lift;
          this.toolSacRobot.kneePivots[k].rotation.x = 1.745329 + lift * 0.5;
        }
      }
      const cycle = (t % 6.0) / 6.0;
      const activeBlocks = Math.max(1, Math.ceil(cycle * this.toolSacBufferBlocks.length));
      this.toolSacBufferBlocks.forEach((blk, idx) => {
        blk.visible = idx < activeBlocks;
      });
      return;
    }

    if (this.beatIdx === 3) {
      this.toolBattleTime += dt;
      const t = this.toolBattleTime;

      if (this.mujocoWalker) {
        const ph = t * 4.4;
        const s = Math.sin(ph);
        const c = Math.cos(ph);
        for (let k = 0; k < 6; k++) {
          const isA = k === 0 || k === 3 || k === 4;
          const sw = isA ? s : -s;
          const lift = Math.max(0, sw) * 0.28;
          const yaw = (isA ? c : -c) * 0.14 * (k % 2 === 0 ? 1 : -1);
          this.mujocoWalker.yawPivots[k].rotation.y = -(this.mujocoWalker.baseYaws[k] + yaw);
          this.mujocoWalker.hipPivots[k].rotation.x = -0.558505 - lift;
          this.mujocoWalker.kneePivots[k].rotation.x = 1.745329 + lift * 0.65;
        }
      }

      for (const pkt of this.mujocoPackets) {
        const u = (t * 0.9 + pkt.offset) % 1.0;
        pkt.mesh.position.lerpVectors(pkt.start, pkt.end, u);
        pkt.mesh.position.y += Math.sin(u * Math.PI) * 0.08;
      }
      return;
    }

    if (this.beatIdx === 4) {
      if (this.cadPipeAuto) {
        this.cadPipeTimer += dt;
        if (this.cadPipeTimer >= 3.6) {
          const next = ((this.cadPipeStage + 1) % 4) as 0 | 1 | 2 | 3;
          this.setCadPipelineStage(next, false);
        }
      }
      return;
    }

    if (this.beatIdx === 5) {
      const phase = this.clockTime * 3.0;
      const s = this.tripodMode === 'A' ? 1 : this.tripodMode === 'B' ? -1 : Math.sin(phase);
      const c = this.tripodMode === 'auto' ? Math.cos(phase) : 0;
      const aStance = s >= 0;
      this.tripodMatA.opacity = aStance ? 0.45 : 0.08;
      this.tripodMatB.opacity = aStance ? 0.08 : 0.45;

      const tripodALegs = [0, 3, 4];
      for (let k = 0; k < 6; k++) {
        const isA = tripodALegs.includes(k);
        const swingSignal = isA ? -s : s;
        const liftHip = Math.max(0, swingSignal) * 0.34;
        const liftKnee = -Math.max(0, swingSignal) * 0.22;
        const yawSwing = (isA ? c : -c) * 0.16 * LEG_PIVOT_SPECS[k].sideSign;
        this.setLegJointAngles(k, yawSwing, liftHip, liftKnee);
      }
      return;
    }

    if ((this.beatIdx === 6 || this.beatIdx === 7) && this.ikAutoCycle) {
      const t = this.clockTime * 2.6;
      this.ikYawDeg = Math.sin(t) * 24;
      this.ikReachMm = 140 + Math.cos(t) * 38;
      this.ikLiftMm = -68 + Math.max(-18, Math.sin(t) * 42);

      const ySlider = document.getElementById('w-yaw-slider') as HTMLInputElement | null;
      const rSlider = document.getElementById('w-reach-slider') as HTMLInputElement | null;
      const lSlider = document.getElementById('w-lift-slider') as HTMLInputElement | null;
      const yl = document.getElementById('w-yaw-lbl');
      const rl = document.getElementById('w-reach-lbl');
      const ll = document.getElementById('w-lift-lbl');
      if (ySlider) ySlider.value = String(Math.round(this.ikYawDeg));
      if (rSlider) rSlider.value = String(Math.round(this.ikReachMm));
      if (lSlider) lSlider.value = String(Math.round(this.ikLiftMm));
      if (yl) yl.textContent = `${Math.round(this.ikYawDeg)}°`;
      if (rl) rl.textContent = `${Math.round(this.ikReachMm)} mm`;
      if (ll) ll.textContent = `${Math.round(this.ikLiftMm)} mm`;
      this.applyLiveIkToL1();
      return;
    }

    if (this.beatIdx === 9 && this.robotRoot) {
      // Twin-Robot BAM v2 Duel powered by real MuJoCo rollout gaits (0ms Ideal Ghost vs Real Lag + Sag + Stribeck)
      const effectiveCap = 2.94 * (this.bamVoltageV / 12.0);
      const peakTau = (this.massKg / 1.88) * 1.91;
      const loadFrac = clamp((this.massKg - 1.4) / 2.4, 0, 1);
      const sagDrop = -loadFrac * 0.024 - (this.bamVoltageV < 11.0 ? (11.0 - this.bamVoltageV) * 0.008 : 0);
      const stallJitter = peakTau > effectiveCap ? Math.sin(this.clockTime * 38) * 0.0018 : 0;

      const lagSec = (this.bamLagMs / 1000) * 6.5; // scaled visually so 30-40ms lag gap stands out clearly
      this.sampleRealMujocoLegDeltas(1, this.clockTime, this.tmpMjDeltas);
      this.sampleRealMujocoLegDeltas(1, this.clockTime - lagSec, this.tmpMjDeltasLag);

      this.robotRoot.position.y = this.robotBaseY + sagDrop + stallJitter;
      const ampScale = peakTau > effectiveCap ? 0.32 : clamp(1.0 - (peakTau / effectiveCap) * 0.35, 0.38, 1.0);
      const buckleHip = loadFrac * 0.34;
      const buckleKnee = -loadFrac * 0.22;

      for (let k = 0; k < 6; k++) {
        const jY = this.tmpMjDeltasLag[k * 3 + 0];
        const jH = this.tmpMjDeltasLag[k * 3 + 1];
        const jK = this.tmpMjDeltasLag[k * 3 + 2];
        // Stribeck static friction threshold around rest
        const deadY = Math.abs(jY) < 0.02 ? 0 : jY * ampScale;
        const deadH = Math.abs(jH) < 0.02 ? 0 : jH * ampScale;
        this.setLegJointAngles(k, deadY, deadH + buckleHip, jK * ampScale + buckleKnee);
      }

      if (this.bamGhostGroup && this.bamGhostLines) {
        this.bamGhostGroup.visible = this.bamShowGhost;
        if (this.bamShowGhost) {
          this.robotRoot.position.y = this.robotBaseY + 0.003;
          this.robotRoot.updateMatrixWorld(true);
          const posAttr = this.bamGhostLines.geometry.getAttribute('position') as THREE.BufferAttribute;
          let wp = 0;
          for (let k = 0; k < 6; k++) {
            this.computeLegWorldPoints(
              k,
              this.tmpMjDeltas[k * 3 + 0],
              this.tmpMjDeltas[k * 3 + 1],
              this.tmpMjDeltas[k * 3 + 2],
              this.tmpL1YawW,
              this.tmpL1HipW,
              this.tmpL1KneeW,
              this.tmpL1FootW
            );
            posAttr.setXYZ(wp++, this.tmpL1YawW.x, this.tmpL1YawW.y, this.tmpL1YawW.z);
            posAttr.setXYZ(wp++, this.tmpL1HipW.x, this.tmpL1HipW.y, this.tmpL1HipW.z);
            posAttr.setXYZ(wp++, this.tmpL1HipW.x, this.tmpL1HipW.y, this.tmpL1HipW.z);
            posAttr.setXYZ(wp++, this.tmpL1KneeW.x, this.tmpL1KneeW.y, this.tmpL1KneeW.z);
            posAttr.setXYZ(wp++, this.tmpL1KneeW.x, this.tmpL1KneeW.y, this.tmpL1KneeW.z);
            posAttr.setXYZ(wp++, this.tmpL1FootW.x, this.tmpL1FootW.y, this.tmpL1FootW.z);
            if (this.bamGhostFeet[k]) this.bamGhostFeet[k].position.copy(this.tmpL1FootW);
          }
          posAttr.needsUpdate = true;
          this.robotRoot.position.y = this.robotBaseY + sagDrop + stallJitter;
          this.robotRoot.updateMatrixWorld(true);
        }
      }
      return;
    }

    if ((this.beatIdx === 10 || this.beatIdx === 11) && this.cadScanRing?.visible) {
      const m = this.cadScanRing.material as THREE.MeshBasicMaterial;
      m.opacity = 0.55 + 0.35 * Math.sin(this.clockTime * 10);
      return;
    }

    if (this.beatIdx === 12 && this.tofHitRing?.visible) {
      const sc = 1.0 + Math.sin(this.clockTime * 10) * 0.25;
      this.tofHitRing.scale.setScalar(sc);
      return;
    }

    if (this.beatIdx === 14) {
      this.animateRlParallelSwarm(dt);
      return;
    }

    if (this.beatIdx === 15) {
      // Animate Two-Brain holographic cores, LiDAR ghost & quad-Bezier data packets
      if (this.brainUpperCore) {
        this.brainUpperCore.rotation.y += dt * 1.4;
        this.brainUpperCore.rotation.x += dt * 0.7;
      }
      if (this.brainLowerCore) {
        this.brainLowerCore.rotation.y -= dt * 2.0;
      }
      if (this.brainLidarGhost?.visible) {
        this.brainLidarGhost.rotation.y += dt * 7.5;
      }

      for (const pkt of this.brainPackets) {
        const u = (this.clockTime * pkt.speed + pkt.offset) % 1.0;
        const inv = 1 - u;
        pkt.mesh.position.set(
          inv * inv * pkt.start.x + 2 * inv * u * pkt.mid.x + u * u * pkt.end.x,
          inv * inv * pkt.start.y + 2 * inv * u * pkt.mid.y + u * u * pkt.end.y,
          inv * inv * pkt.start.z + 2 * inv * u * pkt.mid.z + u * u * pkt.end.z
        );
        const focusBoost =
          (this.brainFocusMode === 'sensors' && pkt.group === 'sensor') ||
            (this.brainFocusMode === 'bridge' && pkt.group === 'bridge') ||
            (this.brainFocusMode === 'lower' && pkt.group === 'motor')
            ? 1.45
            : 1.0;
        pkt.mesh.scale.setScalar(focusBoost);
      }

      if (this.brainScenario === 'lidar') {
        const ph = this.clockTime * 15.0;
        if (this.robotRoot) {
          this.robotRoot.position.y = this.robotBaseY - 0.016 + Math.sin(this.clockTime * 34) * 0.0014;
        }
        for (let k = 0; k < 6; k++) {
          const thrash = Math.sin(ph + k * 1.7) * 0.16;
          this.setLegJointAngles(k, thrash * 0.6, 0.28 + thrash, -0.26);
        }
      } else {
        if (this.robotRoot) this.robotRoot.position.y = this.robotBaseY;
        const mjMode = this.brainScenario === 'step' ? 2 : 1;
        this.sampleRealMujocoLegDeltas(mjMode, this.clockTime, this.tmpMjDeltas);
        for (let k = 0; k < 6; k++) {
          this.setLegJointAngles(k, this.tmpMjDeltas[k * 3 + 0], this.tmpMjDeltas[k * 3 + 1], this.tmpMjDeltas[k * 3 + 2]);
        }
      }
      return;
    }

    // Beat 16: No Belly Sensor -> Front 8×8 ToF + IMU Projection into 63-pt Under-Belly Carpet
    if (this.beatIdx === 16 && this.brainFkGroup) {
      this.brainFkGroup.visible = true;
      this.fkObstacleX -= dt * 0.13;
      if (this.fkObstacleX < -0.24) this.fkObstacleX = 0.42;

      if (this.fkMotionTicks) {
        this.fkMotionTicks.visible = true;
        const tp = this.fkMotionTicks.geometry.getAttribute('position') as THREE.BufferAttribute;
        const scroll = (this.clockTime * 0.13) % 0.12;
        for (let i = 0; i < 6; i++) {
          const tx = 0.44 - i * 0.12 - scroll;
          tp.setXYZ(i * 4 + 0, tx, -0.049, -0.17);
          tp.setXYZ(i * 4 + 1, tx, -0.049, -0.13);
          tp.setXYZ(i * 4 + 2, tx, -0.049, +0.13);
          tp.setXYZ(i * 4 + 3, tx, -0.049, +0.17);
        }
        tp.needsUpdate = true;
      }

      const stepH = 0.032;
      if (this.fkPassObstacle) {
        this.fkPassObstacle.visible = true;
        if (this.fkObstacleKind === 'step') {
          this.fkPassObstacle.scale.set(1, 1, 1);
          this.fkPassObstacle.position.set(this.fkObstacleX, -0.050 + stepH * 0.5, 0.0);
          (this.fkPassObstacle.material as THREE.MeshStandardMaterial).color.setHex(0xf59e0b);
        } else {
          this.fkPassObstacle.scale.set(1, 0.25, 1);
          this.fkPassObstacle.position.set(this.fkObstacleX, -0.056, 0.0);
          (this.fkPassObstacle.material as THREE.MeshStandardMaterial).color.setHex(0x09090b);
        }
      }

      const bellyOnStep = this.fkObstacleKind === 'step' && Math.abs(this.fkObstacleX) < 0.14;
      const bodyLift = bellyOnStep ? 0.028 * Math.cos((this.fkObstacleX / 0.14) * Math.PI * 0.5) : 0.0;
      if (this.robotRoot) {
        this.robotRoot.position.y = this.robotBaseY + bodyLift;
        this.robotRoot.updateMatrixWorld(true);
      }

      this.sampleRealMujocoLegDeltas(2, this.clockTime, this.tmpMjDeltas);
      for (let k = 0; k < 6; k++) {
        this.setLegJointAngles(k, this.tmpMjDeltas[k * 3 + 0], this.tmpMjDeltas[k * 3 + 1], this.tmpMjDeltas[k * 3 + 2]);
      }

      if (this.brainFkRays && this.fkHitDots) {
        const pAttr = this.brainFkRays.geometry.getAttribute('position') as THREE.BufferAttribute;
        const cAttr = this.brainFkRays.geometry.getAttribute('color') as THREE.BufferAttribute;
        const hasStep = this.fkObstacleKind === 'step';
        const stepTopY = -0.050 + stepH;
        const boxMinX = this.fkObstacleX - 0.070;
        const boxMaxX = this.fkObstacleX + 0.070;

        for (let r = 0; r < 64; r++) {
          const isLeft = r < 32;
          const idx32 = isLeft ? r : r - 32;
          const col = idx32 % 8;
          const row = Math.floor(idx32 / 8);
          const src = isLeft ? this.cadAnchorFrontL : this.cadAnchorFrontR;

          const yawSpread = -0.34 + (col / 7) * 0.68 + (isLeft ? -0.14 : 0.14);
          const pitchDown = -0.22 - (row / 3) * 0.34;
          const ox = src.x;
          const oy = src.y + bodyLift;
          const oz = src.z;
          const dx = Math.cos(pitchDown) * Math.cos(yawSpread);
          const dy = Math.sin(pitchDown);
          const dz = Math.cos(pitchDown) * Math.sin(yawSpread);

          let tMin = (-0.050 - oy) / Math.min(-0.05, dy);
          let hitStep = false;

          if (hasStep) {
            const tTop = (stepTopY - oy) / Math.min(-0.05, dy);
            if (tTop > 0.02 && tTop < tMin) {
              const px = ox + dx * tTop;
              const pz = oz + dz * tTop;
              if (px >= boxMinX && px <= boxMaxX && Math.abs(pz) <= 0.11) {
                tMin = tTop;
                hitStep = true;
              }
            }
            if (Math.abs(dx) > 1e-4) {
              const tFace = (boxMinX - ox) / dx;
              if (tFace > 0.02 && tFace < tMin) {
                const py = oy + dy * tFace;
                const pz = oz + dz * tFace;
                if (py >= -0.050 && py <= stepTopY && Math.abs(pz) <= 0.11) {
                  tMin = tFace;
                  hitStep = true;
                }
              }
            }
          }

          const hx = ox + dx * tMin;
          const hy = oy + dy * tMin;
          const hz = oz + dz * tMin;

          const v0 = r * 2;
          pAttr.setXYZ(v0, ox, oy, oz);
          pAttr.setXYZ(v0 + 1, hx, hy, hz);

          const cr = hitStep ? 0.96 : 0.22;
          const cg = hitStep ? 0.62 : 0.78;
          const cb = hitStep ? 0.08 : 0.98;
          cAttr.setXYZ(v0, cr, cg, cb);
          cAttr.setXYZ(v0 + 1, cr, cg, cb);

          this.rlDummy.position.set(hx, hy + 0.002, hz);
          this.rlDummy.rotation.set(0, 0, 0);
          this.rlDummy.scale.setScalar(hitStep ? 1.15 : 0.85);
          this.rlDummy.updateMatrix();
          this.fkHitDots.setMatrixAt(r, this.rlDummy.matrix);
          this.rlColor.setRGB(cr, cg, cb);
          this.fkHitDots.setColorAt(r, this.rlColor);
        }
        pAttr.needsUpdate = true;
        cAttr.needsUpdate = true;
        this.fkHitDots.instanceMatrix.needsUpdate = true;
        if (this.fkHitDots.instanceColor) this.fkHitDots.instanceColor.needsUpdate = true;
      }

      if (this.brainGridInst && this.brainGridWireframe) {
        const posAttr = this.brainGridWireframe.geometry.getAttribute('position') as THREE.BufferAttribute;
        const colAttr = this.brainGridWireframe.geometry.getAttribute('color') as THREE.BufferAttribute;
        const pos = posAttr.array as Float32Array;
        const col = colAttr.array as Float32Array;
        const gxArr = new Float32Array(63);
        const gyArr = new Float32Array(63);
        const gzArr = new Float32Array(63);
        const crArr = new Float32Array(63);
        const cgArr = new Float32Array(63);
        const cbArr = new Float32Array(63);

        let ptr = 0;
        for (let r = 0; r < 9; r++) {
          const gx = -0.10 + (r / 8) * 0.40;
          const underBelly = gx < 0.095;
          for (let c = 0; c < 7; c++) {
            const gz = -0.15 + (c / 6) * 0.30;
            const onObs = Math.abs(gx - this.fkObstacleX) <= 0.070 && Math.abs(gz) <= 0.11;
            const obsY = this.fkObstacleKind === 'step' ? 0.030 : -0.022;
            const colH = onObs ? (this.fkObstacleKind === 'step' ? 0.032 : 0.008) : 0.004;
            const gy = -0.050 + (onObs ? obsY : 0.0);

            gxArr[ptr] = gx;
            gyArr[ptr] = gy;
            gzArr[ptr] = gz;

            this.rlDummy.position.set(gx, -0.050 + colH * 0.5, gz);
            this.rlDummy.rotation.set(0, 0, 0);
            this.rlDummy.scale.set(1.05, colH / 0.0022, 1.05);
            this.rlDummy.updateMatrix();
            this.brainGridInst.setMatrixAt(ptr, this.rlDummy.matrix);

            const cr = onObs ? (underBelly ? 0.98 : 0.96) : (underBelly ? 0.20 : 0.22);
            const cg = onObs ? (underBelly ? 0.72 : 0.56) : (underBelly ? 0.83 : 0.74);
            const cb = onObs ? (underBelly ? 0.14 : 0.04) : (underBelly ? 0.60 : 0.97);
            crArr[ptr] = cr;
            cgArr[ptr] = cg;
            cbArr[ptr] = cb;
            this.rlColor.setRGB(cr, cg, cb);
            this.brainGridInst.setColorAt(ptr, this.rlColor);
            ptr++;
          }
        }
        this.brainGridInst.instanceMatrix.needsUpdate = true;
        if (this.brainGridInst.instanceColor) this.brainGridInst.instanceColor.needsUpdate = true;

        let wp = 0;
        const pushSeg = (ia: number, ib: number) => {
          pos[wp] = gxArr[ia]; pos[wp + 1] = gyArr[ia]; pos[wp + 2] = gzArr[ia];
          pos[wp + 3] = gxArr[ib]; pos[wp + 4] = gyArr[ib]; pos[wp + 5] = gzArr[ib];
          col[wp] = crArr[ia] * 0.85; col[wp + 1] = cgArr[ia] * 0.85; col[wp + 2] = cbArr[ia] * 0.85;
          col[wp + 3] = crArr[ib] * 0.85; col[wp + 4] = cgArr[ib] * 0.85; col[wp + 5] = cbArr[ib] * 0.85;
          wp += 6;
        };
        for (let r = 0; r < 9; r++) {
          for (let c = 0; c < 7; c++) {
            const id = r * 7 + c;
            if (c < 6) pushSeg(id, id + 1);
            if (r < 8) pushSeg(id, id + 7);
          }
        }
        posAttr.needsUpdate = true;
        colAttr.needsUpdate = true;
      }
      return;
    }

    // Beat 17: Canopy Side ToF FK Leg Masking (L1 & L2) matching production sensor_filter.ts 1:1
    if (this.beatIdx === 17 && this.brainFkGroup) {
      this.brainFkGroup.visible = true;
      if (this.robotRoot) {
        this.robotRoot.position.y = this.robotBaseY;
        this.robotRoot.updateMatrixWorld(true);
      }

      const hesitate = !this.fkMaskEnabled && this.fkRayHitCount > 0 ? 0.45 : 1.0;
      this.sampleRealMujocoLegDeltas(2, this.clockTime * hesitate, this.tmpMjDeltas);

      const lift1 = this.fkHighLiftDemo ? Math.pow(Math.max(0, Math.sin(this.clockTime * 2.1 + Math.PI)), 1.4) : 0.0;
      const lift2 = this.fkHighLiftDemo ? Math.pow(Math.max(0, Math.sin(this.clockTime * 2.1)), 1.4) : 0.0;

      const l1Yaw = this.tmpMjDeltas[0];
      const l1Hip = this.tmpMjDeltas[1] + lift1 * 0.30;
      const l1Knee = this.tmpMjDeltas[2] - lift1 * 0.14;
      const l2Yaw = this.tmpMjDeltas[6];
      const l2Hip = this.tmpMjDeltas[7] + lift2 * 0.34;
      const l2Knee = this.tmpMjDeltas[8] - lift2 * 0.16;

      for (let k = 0; k < 6; k++) {
        if (k === 0) {
          this.setLegJointAngles(0, l1Yaw, l1Hip, l1Knee);
        } else if (k === 2) {
          this.setLegJointAngles(2, l2Yaw, l2Hip, l2Knee);
        } else {
          this.setLegJointAngles(k, this.tmpMjDeltas[k * 3 + 0], this.tmpMjDeltas[k * 3 + 1], this.tmpMjDeltas[k * 3 + 2]);
        }
      }

      this.computeLegWorldPoints(0, l1Yaw, l1Hip, l1Knee, this.tmpL1YawW, this.tmpL1HipW, this.tmpL1KneeW, this.tmpL1FootW);
      this.computeLegWorldPoints(2, l2Yaw, l2Hip, l2Knee, this.tmpL2YawW, this.tmpL2HipW, this.tmpL2KneeW, this.tmpL2FootW);

      if (this.fkCapsuleMesh) {
        this.fkCapsuleMesh.visible = this.fkMaskEnabled;
        if (this.fkCapsuleMesh.visible) {
          this.fkCapsuleMesh.position.lerpVectors(this.tmpL2HipW, this.tmpL2KneeW, 0.52);
          this.tmpRayDir.copy(this.tmpL2KneeW).sub(this.tmpL2HipW).normalize();
          this.fkCapsuleMesh.quaternion.setFromUnitVectors(this.tmpUpVec, this.tmpRayDir);
          (this.fkCapsuleMesh.material as THREE.MeshBasicMaterial).opacity = lift2 > 0.45 ? 0.44 : 0.16;
        }
      }
      if (this.fkCapsuleMeshL1) {
        this.fkCapsuleMeshL1.visible = this.fkMaskEnabled;
        if (this.fkCapsuleMeshL1.visible) {
          this.fkCapsuleMeshL1.position.lerpVectors(this.tmpL1HipW, this.tmpL1KneeW, 0.52);
          this.tmpRayDir.copy(this.tmpL1KneeW).sub(this.tmpL1HipW).normalize();
          this.fkCapsuleMeshL1.quaternion.setFromUnitVectors(this.tmpUpVec, this.tmpRayDir);
          (this.fkCapsuleMeshL1.material as THREE.MeshBasicMaterial).opacity = lift1 > 0.45 ? 0.44 : 0.16;
        }
      }

      // Closed-form analytic 8×8 Canopy Side ToF rays shooting along -Z onto 0.23m Wall & L1/L2 FK capsules
      if (this.brainFkRays && this.fkHitDots) {
        const pAttr = this.brainFkRays.geometry.getAttribute('position') as THREE.BufferAttribute;
        const cAttr = this.brainFkRays.geometry.getAttribute('color') as THREE.BufferAttribute;
        const ox = this.cadAnchorSideL.x;
        const oy = this.cadAnchorSideL.y;
        const oz = this.cadAnchorSideL.z;

        const l2TibMidX = 0.5 * (this.tmpL2KneeW.x + this.tmpL2FootW.x);
        const l2TibMidY = 0.5 * (this.tmpL2KneeW.y + this.tmpL2FootW.y);
        const l2TibMidZ = 0.5 * (this.tmpL2KneeW.z + this.tmpL2FootW.z);
        const l1TibMidX = 0.5 * (this.tmpL1KneeW.x + this.tmpL1FootW.x);
        const l1TibMidY = 0.5 * (this.tmpL1KneeW.y + this.tmpL1FootW.y);
        const l1TibMidZ = 0.5 * (this.tmpL1KneeW.z + this.tmpL1FootW.z);

        let hitLegTotal = 0;
        let minLegDist = 0.23;

        for (let r = 0; r < 64; r++) {
          const col = r % 8;
          const row = Math.floor(r / 8);
          const yawSpread = -0.40 + (col / 7) * 0.80;
          const pitch = -0.34 + (row / 7) * 0.56;
          const cp = Math.cos(pitch);
          const dx = cp * Math.sin(yawSpread);
          const dy = Math.sin(pitch);
          const dz = -cp * Math.cos(yawSpread);

          let tMin = 0.36;
          let hitWall = false;
          let hitFloor = false;
          let hitLeg = false;

          // 1) True 0.23m Crimson Side Wall (brainWallMesh inner face at z = -0.232)
          if (dz < -1e-4) {
            const tWall = (-0.232 - oz) / dz;
            if (tWall > 0.02 && tWall < tMin) {
              const px = ox + dx * tWall;
              const py = oy + dy * tWall;
              if (px >= -0.12 && px <= 0.24 && py >= -0.055 && py <= 0.105) {
                tMin = tWall;
                hitWall = true;
              }
            }
          }

          // 2) Floor plane y = -0.050
          if (dy < -0.04) {
            const tFl = (-0.050 - oy) / dy;
            if (tFl > 0.02 && tFl < tMin) {
              tMin = tFl;
              hitWall = false;
              hitFloor = true;
            }
          }

          // 3) Analytic L2 & L1 Femur + Upper Tibia FK Capsules
          const checkCap = (ax: number, ay: number, az: number, bx: number, by: number, bz: number, r2: number) => {
            const tHit = this.intersectRayCapsule(ox, oy, oz, dx, dy, dz, ax, ay, az, bx, by, bz, r2, tMin);
            if (tHit > 0 && tHit < tMin) {
              tMin = tHit;
              hitLeg = true;
              hitWall = false;
              hitFloor = false;
            }
          };
          checkCap(this.tmpL2HipW.x, this.tmpL2HipW.y, this.tmpL2HipW.z, this.tmpL2KneeW.x, this.tmpL2KneeW.y, this.tmpL2KneeW.z, 0.024 * 0.024);
          checkCap(this.tmpL2KneeW.x, this.tmpL2KneeW.y, this.tmpL2KneeW.z, l2TibMidX, l2TibMidY, l2TibMidZ, 0.020 * 0.020);
          checkCap(this.tmpL1HipW.x, this.tmpL1HipW.y, this.tmpL1HipW.z, this.tmpL1KneeW.x, this.tmpL1KneeW.y, this.tmpL1KneeW.z, 0.024 * 0.024);
          checkCap(this.tmpL1KneeW.x, this.tmpL1KneeW.y, this.tmpL1KneeW.z, l1TibMidX, l1TibMidY, l1TibMidZ, 0.020 * 0.020);

          if (hitLeg) {
            hitLegTotal++;
            if (tMin < minLegDist) minLegDist = tMin;
          }

          const hx = ox + dx * tMin;
          const hy = oy + dy * tMin;
          const hz = oz + dz * tMin;

          const v0 = r * 2;
          pAttr.setXYZ(v0, ox, oy, oz);
          pAttr.setXYZ(v0 + 1, hx, hy, hz);

          // Crimson = Unmasked Leg Hit | Violet = FK Masked Leg Hit | Emerald = True 0.23m Wall | Slate-Cyan = Floor
          const maskedOk = hitLeg && this.fkMaskEnabled;
          const dangerHit = hitLeg && !this.fkMaskEnabled;
          const cr = dangerHit ? 1.0 : maskedOk ? 0.64 : hitWall ? 0.20 : hitFloor ? 0.20 : 0.22;
          const cg = dangerHit ? 0.18 : maskedOk ? 0.34 : hitWall ? 0.86 : hitFloor ? 0.65 : 0.78;
          const cb = dangerHit ? 0.34 : maskedOk ? 0.96 : hitWall ? 0.64 : hitFloor ? 0.92 : 0.98;
          cAttr.setXYZ(v0, cr, cg, cb);
          cAttr.setXYZ(v0 + 1, cr, cg, cb);

          this.rlDummy.position.set(hx, hy, hz);
          this.rlDummy.rotation.set(0, 0, 0);
          this.rlDummy.scale.setScalar(dangerHit ? 1.55 : maskedOk ? 1.05 : hitWall ? 1.10 : 0.75);
          this.rlDummy.updateMatrix();
          this.fkHitDots.setMatrixAt(r, this.rlDummy.matrix);
          this.rlColor.setRGB(cr, cg, cb);
          this.fkHitDots.setColorAt(r, this.rlColor);
        }

        this.fkRayHitCount = hitLegTotal;
        pAttr.needsUpdate = true;
        cAttr.needsUpdate = true;
        this.fkHitDots.instanceMatrix.needsUpdate = true;
        if (this.fkHitDots.instanceColor) this.fkHitDots.instanceColor.needsUpdate = true;

        // Run REAL ToFSensorFilter @ 10 Hz using live joint positions & raw ray distance
        this.beat17JointBuf[0] = l1Yaw;
        this.beat17JointBuf[1] = -0.558505 - l1Hip;
        this.beat17JointBuf[2] = 1.745329 - l1Knee;
        this.beat17JointBuf[6] = l2Yaw;
        this.beat17JointBuf[7] = -0.558505 - l2Hip;
        this.beat17JointBuf[8] = 1.745329 - l2Knee;

        this.beat17SampleAccum += dt;
        if (this.beat17SampleAccum >= 0.08) {
          this.beat17SampleAccum = 0;
          const rawIn = hitLegTotal > 0 ? minLegDist : 0.23;
          const filt = this.beat17TofFilter.filter(
            { clearLeft: rawIn, clearRight: 1.0, clearCeil: 1.0 },
            this.beat17JointBuf
          );
          const outVal = this.fkMaskEnabled ? filt.clearLeft : rawIn;
          this.beat17FilteredOutM = outVal;
          this.beat17RawHist[this.beat17HistHead] = rawIn;
          this.beat17FiltHist[this.beat17HistHead] = outVal;
          this.beat17HistHead = (this.beat17HistHead + 1) % this.beat17RawHist.length;
        }

        if (this.fkGhostWall) {
          this.fkGhostWall.visible = !this.fkMaskEnabled && hitLegTotal > 0;
          if (this.fkGhostWall.visible) {
            this.fkGhostWall.scale.setScalar(0.96 + 0.08 * Math.sin(this.clockTime * 14));
          }
        }
      }
      return;
    }
  }

  private buildRealHeroObsFromMujoco(
    skill: RealPolicySlot,
    qw: number,
    qx: number,
    qy: number,
    qz: number,
    qPos: Float32Array,
    qVel: Float32Array,
    lastAct: Float32Array,
    simTime: number,
    zMj: number,
    dxHero: number,
    dyHero: number,
    boxesHero: Array<[number, number, number, number, number]> | null
  ): Float32Array {
    const out = this.rlHeroObs132;
    const defPose = [0.0, -0.558505, 1.745329];
    out.fill(0);

    // Real projected gravity from MuJoCo body quaternion
    out[3] = -2.0 * (qx * qz - qw * qy);
    out[4] = -2.0 * (qy * qz + qw * qx);
    out[5] = -(qw * qw - qx * qx - qy * qy + qz * qz);

    // Commands
    out[6] = skill === 'walk' ? 0.36 : skill === 'climb' ? 0.30 : skill === 'prowl' ? 0.28 : skill === 'righting' ? 0.05 : 0.0;
    out[9] = skill === 'climb' ? 0.06 : skill === 'prowl' ? -0.02 : 0.0;
    out[10] = skill === 'prowl' ? 0.85 : 0.0;
    out[11] = skill === 'prowl' ? 0.85 : 0.0;
    out[12] = skill === 'prowl' ? 1.0 : skill === 'threat' ? 2.0 : skill === 'righting' ? 3.0 : skill === 'climb' ? 4.0 : 0.0;

    for (let i = 0; i < 18; i++) {
      out[13 + i] = qPos[i] - defPose[i % 3];
      out[31 + i] = qVel[i] * 0.05;
      out[49 + i] = lastAct[i];
    }

    const clockHz = skill === 'righting' ? 0.45 : 1.85;
    const ph = 2.0 * Math.PI * clockHz * simTime;
    out[67] = Math.sin(ph);
    out[68] = Math.cos(ph);

    // Real 63-pt (9x7) elevation grid sampled from MuJoCo world position + climb boxes
    const yaw = Math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    let ptr = 0;
    for (let r = 0; r < 9; r++) {
      const lx = -0.10 + (r / 8) * 0.40;
      for (let c = 0; c < 7; c++) {
        const ly = -0.15 + (c / 6) * 0.30;
        const wx = dxHero + cy * lx - sy * ly;
        const wy = dyHero + sy * lx + cy * ly;
        let tz = 0;
        if (boxesHero) {
          for (const [bx, by, hx, hy, bh] of boxesHero) {
            if (Math.abs(wx - bx) <= hx + 0.015 && Math.abs(wy - by) <= hy + 0.015) {
              if (bh > tz) tz = bh;
            }
          }
        }
        const delta = clamp(tz - zMj + 0.060, -0.22, 0.35);
        out[69 + ptr] = clamp(delta * 2.0, -2.0, 2.0);
        ptr++;
      }
    }
    return out;
  }

  /**
   * Plays back verified 200 Hz Python MuJoCo + BAM physics rollouts across all 25 1:1 CAD robots
   * (`hexapod_cad_compact.glb`) on a 5x5 grid with reset-safe interpolation and real JSON-MLP live HUD telemetry.
   */
  private animateRlParallelSwarm(dt: number): void {
    if (!this.rlRollouts || this.rlCadClones.length === 0) return;
    const modeIdx = this.rlStage === 5 ? 1 : this.rlStage;
    const modeData = this.rlRollouts.modes[modeIdx];
    if (!modeData || modeData.frames.length === 0) return;

    const { hz, numFrames, stride } = this.rlRollouts;
    this.rlPlaybackTime += dt;
    this.rlPushPulse = Math.max(0, this.rlPushPulse - dt * 1.45);
    const fFloat = (((this.rlPlaybackTime * hz) % numFrames) + numFrames) % numFrames;
    const f0 = Math.floor(fFloat);
    const f1 = (f0 + 1) % numFrames;
    const alpha = fFloat - f0;

    const statusColors: Record<number, { hex: number; op: number }> = {
      0: { hex: 0x10b981, op: 0.22 }, // Nominal converged locomotion
      1: { hex: 0xf59e0b, op: 0.36 }, // Push disturbance / stumble recovery
      2: { hex: 0xf43f5e, op: 0.56 }, // Fallen -> MuJoCo auto-reset!
      3: { hex: 0xf59e0b, op: 0.28 }, // Physical step climb
      4: { hex: 0x38bdf8, op: 0.26 }, // policy_prowl.json crouch
      5: { hex: 0xa855f7, op: 0.30 }, // policy_threat.json reared stance
      6: { hex: 0xfb7185, op: 0.38 }, // Inverted / self-righting flip in progress
      7: { hex: 0x10b981, op: 0.32 }, // Recovered upright onto all 6 feet
    };

    let heroDx = 0;
    let heroDy = 0;
    let heroZ = 0.061;
    let heroQw = 1;
    let heroQx = 0;
    let heroQy = 0;
    let heroQz = 0;
    let heroStatus = 0;

    for (let i = 0; i < this.rlCadClones.length && i < modeData.frames.length; i++) {
      const clone = this.rlCadClones[i];
      const arr = modeData.frames[i];
      const b0 = f0 * stride;
      const b1 = f1 * stride;

      const dx0 = arr[b0 + 0] * 0.0001;
      const dy0 = arr[b0 + 1] * 0.0001;
      const z0 = arr[b0 + 2] * 0.0001;
      const qw0 = arr[b0 + 3] * 0.001;
      const qx0 = arr[b0 + 4] * 0.001;
      const qy0 = arr[b0 + 5] * 0.001;
      const qz0 = arr[b0 + 6] * 0.001;
      const st0 = arr[b0 + 25];

      const dx1 = arr[b1 + 0] * 0.0001;
      const dy1 = arr[b1 + 1] * 0.0001;
      const z1 = arr[b1 + 2] * 0.0001;
      const qw1 = arr[b1 + 3] * 0.001;
      const qx1 = arr[b1 + 4] * 0.001;
      const qy1 = arr[b1 + 5] * 0.001;
      const qz1 = arr[b1 + 6] * 0.001;
      const st1 = arr[b1 + 25];

      const qDot = qw0 * qw1 + qx0 * qx1 + qy0 * qy1 + qz0 * qz1;
      const isJump =
        f1 === 0 ||
        (st0 === 2 && st1 !== 2) ||
        Math.abs(z1 - z0) > 0.035 ||
        Math.abs(dx1 - dx0) > 0.055 ||
        Math.abs(dy1 - dy0) > 0.055 ||
        Math.abs(qDot) < 0.72;
      const t = isJump ? 0 : alpha;

      const dx = dx0 + (dx1 - dx0) * t;
      const dy = dy0 + (dy1 - dy0) * t;
      const z = z0 + (z1 - z0) * t;

      // Exact MuJoCo -> Three.js glTF mapping: (-mjY, +mjZ, +mjX) and quat (+qy, -qz, -qx, qw)
      clone.root.position.set(-(clone.padMjY + dy), z, clone.padMjX + dx);

      this.rlQuatA.set(+qy0, -qz0, -qx0, qw0).normalize();
      if (t > 0) {
        const sgn = qDot < 0 ? -1 : 1;
        this.rlQuatB.set(sgn * qy1, sgn * -qz1, sgn * -qx1, sgn * qw1).normalize();
        this.rlQuatA.slerp(this.rlQuatB, t);
      }
      clone.root.quaternion.copy(this.rlQuatA);

      for (let k = 0; k < 6; k++) {
        const idxY = b0 + 7 + k * 3;
        const idxY1 = b1 + 7 + k * 3;
        const jYaw = (arr[idxY + 0] + (arr[idxY1 + 0] - arr[idxY + 0]) * t) * 0.001;
        const jHip = (arr[idxY + 1] + (arr[idxY1 + 1] - arr[idxY + 1]) * t) * 0.001;
        const jKnee = (arr[idxY + 2] + (arr[idxY1 + 2] - arr[idxY + 2]) * t) * 0.001;

        clone.yawPivots[k].rotation.y = -(clone.baseYaws[k] + jYaw);
        clone.hipPivots[k].rotation.x = jHip;
        clone.kneePivots[k].rotation.x = jKnee;

        if (i === 12) {
          this.rlHeroPrevQPos[k * 3 + 0] = this.rlHeroQPos[k * 3 + 0];
          this.rlHeroPrevQPos[k * 3 + 1] = this.rlHeroQPos[k * 3 + 1];
          this.rlHeroPrevQPos[k * 3 + 2] = this.rlHeroQPos[k * 3 + 2];
          this.rlHeroQPos[k * 3 + 0] = jYaw;
          this.rlHeroQPos[k * 3 + 1] = jHip;
          this.rlHeroQPos[k * 3 + 2] = jKnee;
        }
      }

      if (i === 12) {
        heroDx = dx;
        heroDy = dy;
        heroZ = z;
        heroQw = qw0;
        heroQx = qx0;
        heroQy = qy0;
        heroQz = qz0;
        heroStatus = st0;
      }

      if (this.rlStage === 5) {
        const drRowPalette = [0x38bdf8, 0xf59e0b, 0xf97316, 0xa855f7, 0x334155];
        const drRow = Math.floor(i / 5);
        clone.padMat.color.setHex(drRowPalette[drRow]);
        clone.padMat.opacity = i === 12 ? 0.42 : 0.32;
        if (clone.drPropGroup) clone.drPropGroup.visible = true;
        const blk = clone.root.getObjectByName('dr_payload_block');
        if (blk) blk.visible = true;
        if (clone.pushArrow) {
          const kickWave = Math.max(0, Math.sin(this.clockTime * 3.2 - i * 0.6));
          const pushStrength = Math.max(this.rlPushPulse, kickWave > 0.72 ? (kickWave - 0.72) / 0.28 : 0);
          clone.pushArrow.visible = pushStrength > 0.05;
          clone.pushArrow.position.x = -clone.padMjY + (1.0 - pushStrength) * -0.07;
          if (pushStrength > 0.05) {
            clone.root.position.x += pushStrength * 0.024;
            clone.root.rotation.z += pushStrength * 0.14;
          }
        }
      } else {
        if (clone.drPropGroup) clone.drPropGroup.visible = false;
        const blk = clone.root.getObjectByName('dr_payload_block');
        if (blk) blk.visible = false;
        const cSpec = statusColors[st0] ?? statusColors[0];
        clone.padMat.color.setHex(i === 12 && st0 === 0 ? 0x38bdf8 : cSpec.hex);
        clone.padMat.opacity = i === 12 ? Math.max(cSpec.op, 0.30) : cSpec.op;
      }

      if (st0 === 2 && (clone.lastStatus !== 2 || isJump)) {
        clone.resetFlash = 1.0;
      } else if (clone.lastStatus === 2 && st0 !== 2) {
        clone.resetFlash = 1.0;
      } else {
        clone.resetFlash = Math.max(0, clone.resetFlash - dt * 1.9);
      }
      clone.lastStatus = st0;

      const showRing = st0 === 2 || clone.resetFlash > 0.04;
      clone.resetRing.visible = showRing;
      if (showRing) {
        clone.resetRingMat.color.setHex(st0 === 2 ? 0xf43f5e : 0x38bdf8);
        clone.resetRingMat.opacity = st0 === 2 ? 0.90 : clone.resetFlash * 0.85;
        const sc = 1.0 + (1.0 - clone.resetFlash) * 0.18;
        clone.resetRing.scale.setScalar(sc);
      }
      clone.stepGroup.visible = modeIdx === 2;
    }

    // Feed Center Hero (clone[12]) real MuJoCo state through JsonMlpPolicyRunner @ 50 Hz for live Inspector graph
    const heroSlots: RealPolicySlot[] = ['walk', 'walk', 'climb', heroStatus === 5 ? 'threat' : 'prowl', 'righting'];
    const heroSlot = heroSlots[modeIdx];
    const runner = this.rlPolicyRunners.get(heroSlot) || this.rlPolicyRunners.get('walk');
    const boxesHero = modeIdx === 2 ? (modeData.stepBoxes?.[12] ?? null) : null;

    this.rlPolicyStepAccum = Math.min(0.08, this.rlPolicyStepAccum + dt);
    if (runner && (this.rlPolicyStepAccum >= 0.02 || !this.rlLastActivations)) {
      this.rlPolicyStepAccum = 0;
      const qVelEst = new Float32Array(18);
      const invDt = dt > 0.002 ? 1.0 / dt : 25.0;
      for (let j = 0; j < 18; j++) {
        qVelEst[j] = clamp((this.rlHeroQPos[j] - this.rlHeroPrevQPos[j]) * invDt, -10.0, 10.0);
      }
      const obs = this.buildRealHeroObsFromMujoco(
        heroSlot,
        heroQw,
        heroQx,
        heroQy,
        heroQz,
        this.rlHeroQPos,
        qVelEst,
        this.rlHeroLastAct,
        this.rlPlaybackTime,
        heroZ,
        heroDx,
        heroDy,
        boxesHero
      );
      const { action, activations } = runner.act(obs);
      for (let j = 0; j < 18; j++) this.rlHeroLastAct[j] = action[j] ?? 0;
      this.rlLastActivations = activations.map((buf) => buf.slice());
    }

    // Update 63-pt Terrain Elevation Scanner around Center Hero (clone[12]) inside rlSwarmGroup
    if (this.rlTerrainDotsInst) {
      const yaw = Math.atan2(2.0 * (heroQw * heroQz + heroQx * heroQy), 1.0 - 2.0 * (heroQy * heroQy + heroQz * heroQz));
      const cy = Math.cos(yaw);
      const sy = Math.sin(yaw);
      const dotHex = statusColors[heroStatus]?.hex ?? 0x10b981;
      let ptr = 0;
      for (let r = 0; r < 9; r++) {
        const lx = -0.10 + (r / 8) * 0.40;
        for (let c = 0; c < 7; c++) {
          const ly = -0.15 + (c / 6) * 0.30;
          const wx = heroDx + cy * lx - sy * ly;
          const wy = heroDy + sy * lx + cy * ly;
          let tz = 0;
          if (boxesHero) {
            for (const [bx, by, hx, hy, bh] of boxesHero) {
              if (Math.abs(wx - bx) <= hx + 0.015 && Math.abs(wy - by) <= hy + 0.015) {
                if (bh > tz) tz = bh;
              }
            }
          }
          // Convert MuJoCo (wx, wy, tz) -> rlSwarmGroup (-wy, tz + 0.005, wx)
          this.rlDummy.position.set(-wy, tz + 0.005, wx);
          this.rlDummy.rotation.set(0, 0, 0);
          this.rlDummy.scale.setScalar(1);
          this.rlDummy.updateMatrix();
          this.rlTerrainDotsInst.setMatrixAt(ptr, this.rlDummy.matrix);
          this.rlColor.setHex(tz > 0.012 ? 0xf59e0b : dotHex);
          this.rlTerrainDotsInst.setColorAt(ptr, this.rlColor);
          ptr++;
        }
      }
      this.rlTerrainDotsInst.instanceMatrix.needsUpdate = true;
      if (this.rlTerrainDotsInst.instanceColor) this.rlTerrainDotsInst.instanceColor.needsUpdate = true;
    }
  }

  private startLoops(): void {
    const timerBtn = document.getElementById('btn-timer');
    setInterval(() => {
      if (!this.timerRunning || !timerBtn) return;
      this.timerSec++;
      const mm = String(Math.floor(this.timerSec / 60)).padStart(2, '0');
      const ss = String(this.timerSec % 60).padStart(2, '0');
      timerBtn.textContent = `${mm}:${ss}`;
    }, 1000);

    let last = performance.now();
    const tick = (now: number) => {
      requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      this.clockTime += dt;

      const mode = BEATS[this.beatIdx]?.stageMode;
      if (mode === '3d') {
        this.animateLive3dFrame(dt);
        this.controls.update();
        this.renderer.render(this.scene, this.camera);
        this.update3dPinsDom();
        this.updateCadAgentCursorsDom();
        this.updateRlAgentCursorsDom();
        this.drawSideInspectorCanvas();
      }
      if (BEATS[this.beatIdx]?.showScope) {
        this.drawWiredWhiteAndScope();
      }
    };
    requestAnimationFrame(tick);
  }
}

new WebinarKeynote();
