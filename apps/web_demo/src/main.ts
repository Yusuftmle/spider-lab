import * as THREE from 'three';
import { SimulationRenderer } from './renderer';
import { MujocoWasmPhysics, type RobotPhysicsState } from './physics';
import { JsonMlpPolicyRunner } from '../../../packages/web/policy-port/json_mlp';
import type { PolicyArtifact } from '../../../packages/web/contracts';
import { verifyPolicyIntegrity } from '../../../packages/web/contracts/checksum';
import { buildObservationVector, type WebObservationContext } from '../../../packages/web/observations/builder';
import { ScriptedKinematicExpert, type TacticalPerceptionInput } from './expert';
import { TelemetryLogger } from './telemetry_logger';
import { UsarTerrainCourse } from './terrain';
import { UsarEnvironmentLibrary } from './environment_library';
import { OnboardTofMazeMapper } from './maze_mapper';
import { CadHexapodController, type CadMeta, type JointLabMode } from './cad_gait';
import { ToFSensorFilter } from './sensor_filter';
import { SmartSnagReflex } from './snag_reflex';

class SpiderWebDemoApp {
  private renderer: SimulationRenderer;
  private physics: MujocoWasmPhysics;
  private policy: JsonMlpPolicyRunner;
  private visionRunner: JsonMlpPolicyRunner;
  private navPolicy: JsonMlpPolicyRunner;
  private navTestPolicy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private navGruPolicy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private navGruObsBuf: Float32Array = new Float32Array(90);
  private isNavGruValid: boolean = false;
  private navGruTestMode: boolean = false;
  private navGruVxErrEma: number = 0.0;
  private navFootContactEma: Float32Array = new Float32Array([1, 1, 1, 1, 1, 1]);
  private squeezeTestPolicy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private wallclimbTestPolicy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private squeezeTestArtifact: PolicyArtifact | null = null;
  private wallclimbTestArtifact: PolicyArtifact | null = null;
  private squeezeBamV2Policy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private wallclimbBamV2Policy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private walkBamV2Policy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private rightingBamV2Policy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private descentBamV2Policy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private squeezeBamV2Artifact: PolicyArtifact | null = null;
  private wallclimbBamV2Artifact: PolicyArtifact | null = null;
  private walkBamV2Artifact: PolicyArtifact | null = null;
  private rightingBamV2Artifact: PolicyArtifact | null = null;
  private descentBamV2Artifact: PolicyArtifact | null = null;
  private unifiedBamV3Policy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private unifiedBamV3Artifact: PolicyArtifact | null = null;
  private readonly useUnifiedBamV3: boolean = false;
  private tofClearancesBuf: Float32Array = new Float32Array([1.0, 1.0, 1.0]);
  private gravNavGridBuf: Float32Array = new Float32Array(63);
  private isPolicyValid: boolean = false;
  private isNavPolicyValid: boolean = false;
  private isNavTestPolicyValid: boolean = false;
  private parkourTestMode: boolean = true;
  private bamV2TestMode: boolean = true;
  private oracleGruTestMode: boolean = false;
  private oracleGruPolicy: JsonMlpPolicyRunner = new JsonMlpPolicyRunner();
  private oracleGruObsBuf: Float32Array = new Float32Array(215);
  private isOracleGruValid: boolean = false;
  private wspLabMode: 'off' | 'surgical' | 'boost' = 'off';

  private syncAllPoliciesWeightSpaceMode(): void {
    for (const runner of [
      this.navPolicy,
      this.navTestPolicy,
      this.walkBamV2Policy,
      this.wallclimbBamV2Policy,
      this.squeezeBamV2Policy,
      this.descentBamV2Policy,
      this.policy,
      this.wallclimbTestPolicy,
      this.squeezeTestPolicy,
    ]) {
      runner?.setWeightSpaceMode(this.wspLabMode);
    }
  }
  private tofFilter: ToFSensorFilter = new ToFSensorFilter();
  private snagReflex: SmartSnagReflex = new SmartSnagReflex();
  private lastLowerActionScale: number = 0.75;
  private telemetry: TelemetryLogger = new TelemetryLogger();
  private terrainCourse: UsarTerrainCourse = new UsarTerrainCourse();
  private lastElevationGrid: Float32Array = new Float32Array(63);
  private navObsBuf: Float32Array = new Float32Array(96);
  private navElevGridBuf: Float32Array = new Float32Array(63);
  private walkElevGridBuf: Float32Array = new Float32Array(63);
  private walkElevConfBuf: Float32Array = new Float32Array(63);
  private jointTrackErrHist: Float32Array = new Float32Array(54);
  private prevCmdPdTargetBuf: Float32Array = new Float32Array(18);
  private hasPrevCmdPdTarget: boolean = false;
  private gaitPhaseRad: number = 0.0;
  private lastPhaseWarp: number = 0.0;
  private adaptivePhaseActive: boolean = false;
  private navMazeMapper: OnboardTofMazeMapper = new OnboardTofMazeMapper();
  private navImuSumVx: number = 0.0;
  private navImuSumVy: number = 0.0;
  private navImuSumWz: number = 0.0;
  private navImuSumRoll: number = 0.0;
  private navImuSumPitch: number = 0.0;
  private navImuCount: number = 0;
  private navLatchedTurn: number = 0.0;
  private navMazeSealed: boolean = false;
  private navHistVx: Float32Array = new Float32Array(4);
  private navHistWz: Float32Array = new Float32Array(4);
  private navHistFrontZ: Float32Array = new Float32Array(4);
  private navStallEma: number = 0.0;
  private navEscapePhase: number = 0.0;
  private navPosHist: Array<{ x: number; y: number }> = [];
  private navStepCounter: number = 0;
  private ceilExitLatchSec: number = 0.0;
  private corridorExitLatchSec: number = 0.0;
  private wallMantleLatchSec: number = 0.0;
  private descentLatchSec: number = 0.0;
  private gapExitHoldSec: number = 0.0;
  private parkourActiveMode: 'NORMAL' | 'NARROW_SLIT' | 'LOW_WIDE_CRAWL' | 'WALL_MANTLE' | 'DESCENT_DROP' = 'NORMAL';
  private lastResolvedSlot: string = 'walk';
  private policyBlendTimer: number = 0.0;
  private prevPdTargetsBuf: Float32Array = new Float32Array(18);
  private lastSupportGroundZ: number = 0.0;
  private cmdBodyH: number = -0.008;
  private cmdAlphaL: number = 0.0;
  private cmdAlphaR: number = 0.0;
  private navModeLabel: string = 'RL-NAV: CRUISE';
  private navTargetVx: number = 0.52;
  private navTargetVy: number = 0.0;
  private navTargetWz: number = 0.0;
  private navTargetBodyH: number = -0.008;
  private navTargetAlphaL: number = 0.0;
  private navTargetAlphaR: number = 0.0;
  private invertedDuration: number = 0.0;
  private uprightDuration: number = 0.0;
  private skillBeforeFall: string = 'walk';

  private controlSource: 'POLICY' | 'SCRIPTED' = 'POLICY';
  private expert: ScriptedKinematicExpert = new ScriptedKinematicExpert();
  private controlSourceBadge!: HTMLElement;
  private btnModeRl: HTMLElement | null = null;
  private btnModeIk: HTMLElement | null = null;
  private btnTofVis: HTMLElement | null = null;
  private btnSlamMap: HTMLElement | null = null;
  private btnParkourTest: HTMLElement | null = null;
  private btnBamV2Test: HTMLElement | null = null;
  private btnOracleGruTest: HTMLElement | null = null;
  private slamMapCard: HTMLElement | null = null;
  private slamModeTag: HTMLElement | null = null;
  private slamStatsVal: HTMLElement | null = null;
  private slamMapCtx: CanvasRenderingContext2D | null = null;
  private slamOffCanvas: HTMLCanvasElement | null = null;
  private slamOffCtx: CanvasRenderingContext2D | null = null;
  private slamImgData: ImageData | null = null;
  private slamMapVisible: boolean = true;
  private lastMazeMapTick: number = -1;
  private slamDrawSkip: number = 0;
  private pushAngleIndex: number = 0;
  private readonly pushAngles: number[] = [45, 180, 0, -90]; // Dururken (+45°), İleri (+180°), Geri (0°), Yandan (-90°)

  private isPaused: boolean = false;
  private toggleJointLabDrawer: () => void = () => { };
  private cadController: CadHexapodController | null = null;
  private jointLabMode: JointLabMode = 'ik_walk';
  private rlManualTargets: Float32Array = new Float32Array(18);
  private jointTorqueEma: Float32Array = new Float32Array(18);
  private jointLabDrawer: HTMLElement | null = null;
  private jointLabStatusEl: HTMLElement | null = null;
  private jointLabSliders: HTMLInputElement[] = [];
  private jointLabAngEls: HTMLElement[] = [];
  private jointLabTorqEls: HTMLElement[] = [];
  private jointLabTorqBars: HTMLElement[] = [];
  private jointLabRows: HTMLElement[] = [];
  private jointLabModeBtns: Partial<Record<JointLabMode, HTMLButtonElement | null>> = {};
  private lastTime: number = 0;
  private accumulator: number = 0;
  private readonly dtPolicy: number = 0.02; // 50 Hz

  // Komut ve Kontrol Durumu (1:1 CAD Robot Optimum Seyir Hızı)
  private readonly defaultCruiseVx: number = 0.34;
  private cmdVelX: number = 0.34;
  private cmdVelY: number = 0.0;
  private cmdYaw: number = 0.0;
  private simTime: number = 0.0;
  private lastAction: Float32Array = new Float32Array(18);
  private blendedAction: Float32Array = new Float32Array(18);
  private pdTargetsBuf: Float32Array = new Float32Array(18);
  private policyObsBuf: Float32Array | null = null;
  private readonly robotVisPosTmp = new THREE.Vector3();
  private lastTelemetryDispatchMs = 0;
  private currentRobotModel: 'octopod' | 'hexapod' = 'hexapod';

  private blendedBasePose: Float32Array | null = null;

  private lastTacticalPerception: TacticalPerceptionInput = {
    clearLeft: 1.0,
    clearRight: 1.0,
    clearCeil: 1.0,
    frontStepMaxZ: 0.0,
    feetContact: [true, true, true, true, true, true],
    legSnagTimers: new Float32Array(6),
    isInverted: false,
  };

  private getTargetDefaultPose(): Float32Array {
    return this.physics.defaultPose;
  }

  /** Beceri değişiminde temel duruşu 150 ms LERP ile yumuşatır (ek dış poz kilitleri olmadan saf RL duruşu). */
  private stepBasePoseBlend(): void {
    const defaultTarget = this.getTargetDefaultPose();
    if (!this.blendedBasePose || this.blendedBasePose.length !== defaultTarget.length) {
      this.blendedBasePose = new Float32Array(defaultTarget);
      return;
    }
    const a = 1.0 - Math.exp(-this.dtPolicy / 0.150);
    for (let i = 0; i < defaultTarget.length; i++) {
      this.blendedBasePose[i] += a * (defaultTarget[i] - this.blendedBasePose[i]);
    }
  }

  private getActiveDefaultPose(): Float32Array {
    return this.blendedBasePose ?? this.getTargetDefaultPose();
  }

  // Hedef Takibi (Red Waypoint Orb) & Tuş Takibi
  private targetSimPos: { x: number; y: number } | null = { x: 5.10, y: 0.0 };
  private activeKeys: Set<string> = new Set();
  private userOverrodeWaypoint: boolean = false;

  // 1:1 CAD Gauntlet Sıralı Hedef Kapıları (Staged Course Gates)
  private readonly miniCourseGates: { x: number; y: number; label: string }[] = [
    { x: 1.45, y: 0.0, label: 'Rubble Exit' },
    { x: 2.20, y: 0.0, label: '36cm Squeeze Tunnel' },
    { x: 3.05, y: 0.0, label: 'Stairs Start' },
    { x: 4.14, y: 0.0, label: 'Bridge Peak' },
    { x: 5.25, y: 0.0, label: 'Descent Ramp End' },
    { x: 5.75, y: 0.0, label: 'Thermal Beacon' },
  ];

  private readonly parkourShowcaseGates: { x: number; y: number; label: string }[] = [
    { x: 1.75, y: 0.0, label: '28cm Slit Exit' },
    { x: 2.85, y: 0.0, label: '11.2cm Beams Exit' },
    { x: 4.10, y: 0.0, label: '95mm Wall Top' },
    { x: 5.35, y: 0.0, label: 'Thermal Beacon' },
  ];

  // Multi-Skill Hot-Swap Durumu (Microduck Mimarisi)
  private currentSkill: string = 'walk';
  private skillStartTime: number = 0.0;
  private skillPolicies: Map<string, PolicyArtifact> = new Map();
  private btnSkills: Map<string, HTMLElement> = new Map();

  // RGB + Termal (MLX90640) & ToF Üst-Beyin Vizyon Katmanı
  private lastTof: { clearLeft: number; clearRight: number; clearCeil: number; clearCeilAhead?: number } = {
    clearLeft: 1.0,
    clearRight: 1.0,
    clearCeil: 1.0,
    clearCeilAhead: 1.0,
  };
  private lastVisualNav: {
    thermalDetected: boolean;
    thermalBearingRad: number;
    thermalDistM: number;
    visualAvoidSteer: number;
    frontClearanceScore: number;
  } = {
      thermalDetected: false,
      thermalBearingRad: 0.0,
      thermalDistM: 9.9,
      visualAvoidSteer: 0.0,
      frontClearanceScore: 1.0,
    };
  private isVisionValid: boolean = true;
  private visionStatusLabel!: HTMLElement;
  private visionNavBadge!: HTMLElement;
  private raycaster: THREE.Raycaster = new THREE.Raycaster();
  private mouse: THREE.Vector2 = new THREE.Vector2();
  private mouseDownPos: { x: number; y: number } = { x: 0, y: 0 };
  private isDraggingRobot: boolean = false;
  private grabPlane: THREE.Plane = new THREE.Plane();
  private grabHitPoint: THREE.Vector3 = new THREE.Vector3();
  private torsoPickSphere: THREE.Sphere = new THREE.Sphere(new THREE.Vector3(), 0.24);
  private isDraggingBall: boolean = false;
  private ballPickSphere: THREE.Sphere = new THREE.Sphere(new THREE.Vector3(), 0.22);
  private lastBallSimPos: { x: number; y: number; z: number } = { x: 0, y: 0, z: 0 };
  private lastBallPointerTime: number = 0;
  private ballFlingVelocity: { x: number; y: number; z: number } = { x: 0, y: 0, z: 0 };

  // HUD Elemanları
  private fpsLabel!: HTMLElement;
  private vxLabel!: HTMLElement;
  private vyLabel!: HTMLElement;
  private yawLabel!: HTMLElement;
  private zLabel!: HTMLElement;
  private cmdValLabel!: HTMLElement;
  private robotHashLabel!: HTMLElement;
  private parityStatusLabel!: HTMLElement;
  private phaseFill!: HTMLElement;
  private phaseDeg!: HTMLElement;
  private footCards: HTMLElement[] = [];
  private footStatuses: HTMLElement[] = [];
  private telemetryChartCtx: CanvasRenderingContext2D | null = null;
  private gaitChartCtx: CanvasRenderingContext2D | null = null;
  private jlTotalPowerEl: HTMLElement | null = null;
  private jlTotalBarEl: HTMLElement | null = null;
  private readonly chartHistLen = 90;
  private vxHist = new Float32Array(90);
  private cmdVxHist = new Float32Array(90);
  private torqueHist = new Float32Array(90);
  private contactHist = new Uint8Array(90);
  private chartHead = 0;
  private chartFrameSkip = 0;
  private rawRobotXml: string = '';
  private webinarChannel: BroadcastChannel | null = null;

  // Benchmark UI & State (Staging Quality Gatekeeper)
  private btnToggleBenchmark!: HTMLElement | null;
  private benchmarkPanel!: HTMLElement | null;
  private btnBenchmarkClose!: HTMLElement | null;
  private btnBenchmarkStart!: HTMLElement | null;
  private btnBenchmarkStop!: HTMLElement | null;
  private benchmarkPhaseText!: HTMLElement | null;
  private benchmarkTimerLabel!: HTMLElement | null;
  private benchVerdictBox!: HTMLElement | null;
  private benchBadges: HTMLElement[] = [];
  private benchVals: HTMLElement[] = [];
  private benchRows: HTMLElement[] = [];

  private benchmarkActive: boolean = false;
  private benchmarkPhase: number = 0;
  private benchmarkTimer: number = 0;
  private benchmarkStageElapsed: number = 0;
  private benchmarkMetrics = {
    vxSum: 0,
    vxCount: 0,
    wzSum: 0,
    wzCount: 0,
    maxRollDeg: 0,
    minZ: 99.0,
    initialX: 0,
    deltaX: 0,
    pushApplied: false,
  };
  private benchmarkResults: boolean[] = [false, false, false, false, false];

  constructor() {
    this.renderer = new SimulationRenderer('canvas-container');
    this.renderer.setTerrainCourse(this.terrainCourse);
    this.physics = new MujocoWasmPhysics();
    this.policy = new JsonMlpPolicyRunner();
    this.visionRunner = new JsonMlpPolicyRunner();
    this.navPolicy = new JsonMlpPolicyRunner();
    try {
      if (typeof BroadcastChannel !== 'undefined') {
        this.webinarChannel = new BroadcastChannel('spider_webinar_telemetry');
      }
    } catch {
      this.webinarChannel = null;
    }

    this.initUI();
    this.bindEvents();
  }

  private initUI(): void {
    this.fpsLabel = document.getElementById('fps-val')!;
    this.vxLabel = document.getElementById('vx-val')!;
    this.vyLabel = document.getElementById('vy-val')!;
    this.yawLabel = document.getElementById('yaw-val')!;
    this.zLabel = document.getElementById('z-val')!;
    this.cmdValLabel = document.getElementById('cmd-val')!;
    this.robotHashLabel = document.getElementById('robot-hash-label') as HTMLElement;
    this.parityStatusLabel = document.getElementById('parity-status') as HTMLElement;
    this.phaseFill = document.getElementById('phase-fill')!;
    this.phaseDeg = document.getElementById('phase-deg')!;
    this.visionStatusLabel = document.getElementById('vision-status') as HTMLElement;
    this.visionNavBadge = document.getElementById('vision-nav-badge') as HTMLElement;
    this.controlSourceBadge = document.getElementById('control-source-badge')!;
    this.btnModeRl = document.getElementById('btn-mode-rl');
    this.btnModeIk = document.getElementById('btn-mode-ik');
    this.btnTofVis = document.getElementById('btn-tof-vis');
    this.btnSlamMap = document.getElementById('btn-slam-map');
    this.btnParkourTest = document.getElementById('btn-parkour-test');
    this.btnBamV2Test = document.getElementById('btn-bamv2-test');
    this.btnOracleGruTest = document.getElementById('btn-oracle-gru-test');
    this.slamMapCard = document.getElementById('slam-map-card');
    this.slamModeTag = document.getElementById('slam-mode-tag');
    this.slamStatsVal = document.getElementById('slam-stats-val');
    const slamCanvas = document.getElementById('slam-map-canvas') as HTMLCanvasElement | null;
    if (slamCanvas) this.slamMapCtx = slamCanvas.getContext('2d');
    const telCanvas = document.getElementById('telemetry-chart') as HTMLCanvasElement | null;
    if (telCanvas) this.telemetryChartCtx = telCanvas.getContext('2d');
    const gaitCanvas = document.getElementById('gait-chart') as HTMLCanvasElement | null;
    if (gaitCanvas) this.gaitChartCtx = gaitCanvas.getContext('2d');
    this.jlTotalPowerEl = document.getElementById('jl-total-power');
    this.jlTotalBarEl = document.getElementById('jl-total-bar');
    this.syncControlModeUI();
    this.syncTofVisUI();
    this.syncSlamMapUI();
    this.syncParkourTestUI();
    this.syncBamV2TestUI();

    // Benchmark UI
    this.btnToggleBenchmark = document.getElementById('btn-toggle-benchmark');
    this.benchmarkPanel = document.getElementById('benchmark-panel');
    this.btnBenchmarkClose = document.getElementById('btn-benchmark-close');
    this.btnBenchmarkStart = document.getElementById('btn-benchmark-start');
    this.btnBenchmarkStop = document.getElementById('btn-benchmark-stop');
    this.benchmarkPhaseText = document.getElementById('benchmark-phase-text');
    this.benchmarkTimerLabel = document.getElementById('benchmark-timer');
    this.benchVerdictBox = document.getElementById('bench-verdict-box');

    for (let i = 1; i <= 5; i++) {
      const bBadge = document.getElementById(`bench-badge-${i}`);
      const bVal = document.getElementById(`bench-val-${i}`);
      const bRow = document.getElementById(`bench-row-${i}`);
      if (bBadge) this.benchBadges.push(bBadge);
      if (bVal) this.benchVals.push(bVal);
      if (bRow) this.benchRows.push(bRow);
    }
  }

  private setupFootHUD(footNames: string[]): void {
    const feetGrid = document.getElementById('feet-grid');
    if (!feetGrid) return;
    feetGrid.innerHTML = '';
    this.footCards = [];
    this.footStatuses = [];

    for (let i = 0; i < footNames.length; i++) {
      const name = footNames[i];
      const card = document.createElement('div');
      card.className = 'foot-card';
      card.id = `foot-${name}`;

      const nameSpan = document.createElement('span');
      nameSpan.className = 'foot-name';
      nameSpan.innerText = name;

      const statusSpan = document.createElement('span');
      statusSpan.className = 'foot-status';
      statusSpan.id = `status-${name}`;
      statusSpan.innerText = 'AIR';

      card.appendChild(nameSpan);
      card.appendChild(statusSpan);
      feetGrid.appendChild(card);

      this.footCards.push(card);
      this.footStatuses.push(statusSpan);
    }
  }

  private bindEvents(): void {
    document.getElementById('btn-reset')?.addEventListener('click', () => this.resetSimulation());
    document.getElementById('btn-pause')?.addEventListener('click', () => {
      this.isPaused = !this.isPaused;
    });
    document.getElementById('btn-push')?.addEventListener('click', () => {
      this.physics.applyTorsoImpulse(0.0, 0.45, 0.0);
    });
    document.getElementById('btn-throw-ball')?.addEventListener('click', () => {
      this.throwHeavyBall();
    });
    document.getElementById('btn-cam')?.addEventListener('click', () => {
      this.renderer.camera.position.set(0.85, 0.50, 0.90);
      this.renderer.controls.target.set(0, 0.14, 0);
    });

    // Control Mode: [RL Policy] vs [Inverse Kinematics]
    this.btnModeRl?.addEventListener('click', () => this.setControlSource('POLICY'));
    this.btnModeIk?.addEventListener('click', () => this.setControlSource('SCRIPTED'));
    this.btnTofVis?.addEventListener('click', () => {
      this.renderer.toggleTofVisuals();
      this.syncTofVisUI();
    });
    this.btnSlamMap?.addEventListener('click', () => this.toggleSlamMap());
    this.btnParkourTest?.addEventListener('click', () => this.toggleParkourTestMode());
    this.btnBamV2Test?.addEventListener('click', () => this.toggleBamV2TestMode());
    this.btnOracleGruTest?.addEventListener('click', () => this.toggleOracleGruTestMode());
    this.physics.bamV2Mode = this.bamV2TestMode;
    const btnWsp = document.getElementById('btn-wsp-lab') as HTMLButtonElement | null;
    btnWsp?.addEventListener('click', () => {
      const order: Array<'off' | 'surgical' | 'boost'> = ['off', 'surgical', 'boost'];
      this.wspLabMode = order[(order.indexOf(this.wspLabMode) + 1) % order.length];
      this.syncAllPoliciesWeightSpaceMode();
      if (this.wspLabMode === 'off') {
        btnWsp.textContent = 'WSP: OFF';
        btnWsp.style.borderColor = '';
        btnWsp.style.color = '';
      } else if (this.wspLabMode === 'surgical') {
        btnWsp.textContent = 'WSP: 10+50Hz FIX';
        btnWsp.style.borderColor = 'rgba(52,211,153,0.88)';
        btnWsp.style.color = '#6ee7b7';
      } else {
        btnWsp.textContent = 'WSP: BOOST 1.45×';
        btnWsp.style.borderColor = 'rgba(167,139,250,0.90)';
        btnWsp.style.color = '#c4b5fd';
      }
    });

    // Staging Benchmark Parkur Paneli ve Tetikleyicileri
    this.btnToggleBenchmark?.addEventListener('click', () => {
      if (!this.benchmarkPanel) return;
      const isVisible = this.benchmarkPanel.style.display === 'block';
      this.benchmarkPanel.style.display = isVisible ? 'none' : 'block';
    });

    this.btnBenchmarkClose?.addEventListener('click', () => {
      if (!this.benchmarkPanel) return;
      this.benchmarkPanel.style.display = 'none';
      if (this.benchmarkActive) this.stopBenchmark();
    });

    this.btnBenchmarkStart?.addEventListener('click', () => {
      this.startBenchmark();
    });

    this.btnBenchmarkStop?.addEventListener('click', () => {
      this.stopBenchmark();
    });

    this.initJointLabUI();

    // Multi-Skill Butonları (Walk, Prowl, Threat, Recover, Climb)
    const skillList = ['walk', 'prowl', 'threat', 'righting', 'climb'];
    for (const sk of skillList) {
      const btn = document.getElementById(`skill-${sk}`);
      if (btn) {
        this.btnSkills.set(sk, btn);
        btn.addEventListener('click', () => this.setSkill(sk));
      }
    }

    // USAR Parkur / Çevre Seçici (Modüler USAR Library)
    const selectEnv = document.getElementById('select-environment') as HTMLSelectElement | null;
    if (selectEnv) {
      selectEnv.addEventListener('change', (e) => {
        const presetId = (e.target as HTMLSelectElement).value;
        this.renderer.currentPresetId = presetId;
        this.userOverrodeWaypoint = false;

        // MuJoCo WASM fizik motoruna da seçilen parkurun fiziksel sınırlarını dinamik enjekte et
        if (this.rawRobotXml) {
          const injectedXml = UsarEnvironmentLibrary.getInstance().injectEnvironmentIntoXml(
            this.rawRobotXml,
            presetId
          );
          this.physics.reloadModel(injectedXml);
          this.renderer.syncObstaclesFromMujoco(
            this.physics.model,
            this.physics.data,
            this.physics.mujoco
          );
          this.targetSimPos = this.renderer.targetSimPos;
          this.resetSimulation();
        } else {
          this.terrainCourse.resetToFMemory();
          const res = this.renderer.loadEnvironmentPreset(presetId, this.terrainCourse);
          this.targetSimPos = res.targetPos;
        }
        console.log(`[Spider Lab] USAR Parkuru ve Fiziksel Katı Sınırlar Dinamik Güncellendi: ${presetId}`);
      });
    }

    // Ground Click-to-Move, Robot ve 3.5 kg Ağır Topu Mouse ile Tutup Havaya Kaldırma / Fırlatma
    window.addEventListener('pointerdown', (e) => {
      this.mouseDownPos = { x: e.clientX, y: e.clientY };
      if ((e.target as HTMLElement).closest('.interactive')) return;
      if (e.button !== 0 || e.shiftKey) return;

      this.mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
      this.mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
      this.raycaster.setFromCamera(this.mouse, this.renderer.camera);

      // 1. Önce 3.5 kg Ağır Darbe Topuna tıklandı mı kontrol et!
      let hitBall = false;
      if (this.renderer.heavyBallMesh) {
        this.ballPickSphere.center.copy(this.renderer.heavyBallMesh.position);
        const ballHits = this.raycaster.intersectObject(this.renderer.heavyBallMesh, true);
        hitBall = ballHits.length > 0 || this.raycaster.ray.intersectsSphere(this.ballPickSphere);
      }

      if (hitBall && this.renderer.heavyBallMesh) {
        this.isDraggingBall = true;
        this.renderer.controls.enabled = false;
        document.body.style.cursor = 'grabbing';

        const camDir = new THREE.Vector3();
        this.renderer.camera.getWorldDirection(camDir);
        this.grabPlane.setFromNormalAndCoplanarPoint(camDir, this.renderer.heavyBallMesh.position);

        const currentPos = this.renderer.heavyBallMesh.position;
        const simX = currentPos.z;
        const simY = -currentPos.x;
        const simZ = Math.max(0.12, currentPos.y + 0.10); // yerden hafifçe kaldır
        this.lastBallSimPos = { x: simX, y: simY, z: simZ };
        this.lastBallPointerTime = performance.now();
        this.ballFlingVelocity = { x: 0, y: 0, z: 0 };
        this.physics.setBallGrab(simX, simY, simZ);
        return;
      }

      // 2. Robota tıklandı mı kontrol et
      const st = this.physics.getState();
      const torsoVis = new THREE.Vector3(-st.basePos[1], st.basePos[2], st.basePos[0]);
      this.torsoPickSphere.center.copy(torsoVis);

      const meshHits = this.renderer.robotGroup.visible
        ? this.raycaster.intersectObject(this.renderer.robotGroup, true)
        : [];
      const customHits =
        this.renderer.customModelGroup && this.renderer.customModelGroup.visible
          ? this.raycaster.intersectObject(this.renderer.customModelGroup, true)
          : [];
      const cadHits =
        this.renderer.cadSkinGroup && this.renderer.cadSkinGroup.visible
          ? this.raycaster.intersectObject(this.renderer.cadSkinGroup, true)
          : [];
      const hitSphere = this.raycaster.ray.intersectsSphere(this.torsoPickSphere);

      if (meshHits.length > 0 || customHits.length > 0 || cadHits.length > 0 || hitSphere) {
        this.isDraggingRobot = true;
        this.renderer.controls.enabled = false;
        document.body.style.cursor = 'grabbing';

        const camDir = new THREE.Vector3();
        this.renderer.camera.getWorldDirection(camDir);
        this.grabPlane.setFromNormalAndCoplanarPoint(camDir, torsoVis);

        // İlk tutulduğu anda hafifçe yukarı kaldır (+10 cm)
        const liftZ = Math.max(0.24, st.basePos[2] + 0.10);
        this.physics.setGrabTarget(st.basePos[0], st.basePos[1], liftZ);
      }
    });

    window.addEventListener('pointermove', (e) => {
      // 1. Ağır Top Taşınıyor
      if (this.isDraggingBall) {
        this.mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
        this.mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
        this.raycaster.setFromCamera(this.mouse, this.renderer.camera);

        if (this.raycaster.ray.intersectPlane(this.grabPlane, this.grabHitPoint)) {
          const simX = this.grabHitPoint.z;
          const simY = -this.grabHitPoint.x;
          const simZ = Math.max(0.09, Math.min(2.50, this.grabHitPoint.y));

          const now = performance.now();
          const dt = (now - this.lastBallPointerTime) / 1000;
          if (dt > 0.005) {
            const rawVx = (simX - this.lastBallSimPos.x) / dt;
            const rawVy = (simY - this.lastBallSimPos.y) / dt;
            const rawVz = (simZ - this.lastBallSimPos.z) / dt;
            this.ballFlingVelocity.x = this.ballFlingVelocity.x * 0.35 + rawVx * 0.65;
            this.ballFlingVelocity.y = this.ballFlingVelocity.y * 0.35 + rawVy * 0.65;
            this.ballFlingVelocity.z = this.ballFlingVelocity.z * 0.35 + rawVz * 0.65;
            this.lastBallSimPos = { x: simX, y: simY, z: simZ };
            this.lastBallPointerTime = now;
          }

          this.physics.setBallGrab(
            simX,
            simY,
            simZ,
            this.ballFlingVelocity.x,
            this.ballFlingVelocity.y,
            this.ballFlingVelocity.z
          );
        }
        return;
      }

      // 2. Robot Taşınıyor
      if (this.isDraggingRobot) {
        this.mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
        this.mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
        this.raycaster.setFromCamera(this.mouse, this.renderer.camera);

        if (this.raycaster.ray.intersectPlane(this.grabPlane, this.grabHitPoint)) {
          const simX = this.grabHitPoint.z;
          const simY = -this.grabHitPoint.x;
          const simZ = Math.max(0.10, Math.min(1.60, this.grabHitPoint.y));
          this.physics.setGrabTarget(simX, simY, simZ);
        }
        return;
      }

      // 3. Hover Durumu: Topun üzerine gelindiğinde 'grab' imleci göster
      if (!this.isDraggingRobot && !this.isDraggingBall) {
        this.mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
        this.mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
        this.raycaster.setFromCamera(this.mouse, this.renderer.camera);
        if (this.renderer.heavyBallMesh) {
          this.ballPickSphere.center.copy(this.renderer.heavyBallMesh.position);
          if (this.raycaster.ray.intersectsSphere(this.ballPickSphere)) {
            document.body.style.cursor = 'grab';
            return;
          } else if (document.body.style.cursor === 'grab') {
            document.body.style.cursor = '';
          }
        }
      }
    });

    const endBallGrab = (): boolean => {
      if (!this.isDraggingBall) return false;
      this.isDraggingBall = false;
      this.renderer.controls.enabled = true;
      document.body.style.cursor = '';
      this.physics.releaseBallGrab(
        this.ballFlingVelocity.x,
        this.ballFlingVelocity.y,
        this.ballFlingVelocity.z
      );
      return true;
    };

    const endRobotGrab = (): boolean => {
      if (!this.isDraggingRobot) return false;
      this.isDraggingRobot = false;
      this.renderer.controls.enabled = true;
      document.body.style.cursor = '';
      this.physics.releaseGrab();
      this.renderer.updateGrabVisual(false);
      return true;
    };

    window.addEventListener('pointercancel', () => {
      endBallGrab();
      endRobotGrab();
    });

    window.addEventListener('pointerup', (e) => {
      if (endBallGrab()) return;
      if (endRobotGrab()) return;

      const dx = Math.abs(e.clientX - this.mouseDownPos.x);
      const dy = Math.abs(e.clientY - this.mouseDownPos.y);
      if (dx > 5 || dy > 5) return; // OrbitControls sürüklemelerini yoksay

      // UI tıklamalarını yoksay
      if ((e.target as HTMLElement).closest('.interactive')) return;

      this.mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
      this.mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
      this.raycaster.setFromCamera(this.mouse, this.renderer.camera);

      const pickTargets = [
        this.renderer.groundMesh,
        ...this.renderer.sceneColliders,
      ].filter(Boolean);
      const intersects = this.raycaster.intersectObjects(pickTargets, true);
      if (intersects.length > 0) {
        const hit = intersects[0].point;
        const simX = hit.z;
        const simY = -hit.x;

        // Shift + Tık veya Sağ Tık: Robotu doğrudan o noktaya taşı (Mouse Pick & Teleport)
        if (e.shiftKey || e.button === 2) {
          this.physics.teleport(simX, simY, 0.22);
          this.resetSimulation();
          console.log(`[Mouse Teleport] Robot relocated to (${simX.toFixed(2)}, ${simY.toFixed(2)})`);
        } else {
          // Normal Tık: Hedef İşaretçisini Taşı (Red Orb) ve Otonom Takip Başlat
          this.userOverrodeWaypoint = true;
          this.targetSimPos = { x: simX, y: simY };
          this.navLatchedTurn = 0.0;
          this.navMazeSealed = false;
          this.navPosHist.length = 0;
          this.renderer.updateTargetVisual(simX, simY);
          console.log(`[Target Waypoint] User Target: (${simX.toFixed(2)}, ${simY.toFixed(2)})`);
        }
      }
    });

    // Çift Tık: Robotu doğrudan zeminde tıklandığı yere kaldırıp bırak
    window.addEventListener('dblclick', (e) => {
      this.mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
      this.mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
      this.raycaster.setFromCamera(this.mouse, this.renderer.camera);
      const pickTargets = [
        this.renderer.groundMesh,
        ...this.renderer.sceneColliders,
      ].filter(Boolean);
      const intersects = this.raycaster.intersectObjects(pickTargets, true);
      if (intersects.length > 0) {
        const hit = intersects[0].point;
        this.physics.teleport(hit.z, -hit.x, 0.22);
        this.resetSimulation();
        console.log(`[Double Click Teleport] Robot moved to (${hit.z.toFixed(2)}, ${(-hit.x).toFixed(2)})`);
      }
    });

    // Sayfa veya kanvas tıklandığında odağı pencereye al (Klavye tuşlarının her zaman çalışması için)
    window.addEventListener('click', () => {
      window.focus();
    });

    // Manuel Tuş Takibi
    const updateManualCommands = () => {
      const fwdPressed = this.activeKeys.has('w') || this.activeKeys.has('arrowup');
      const revPressed = this.activeKeys.has('s') || this.activeKeys.has('arrowdown');
      const turnLeft = this.activeKeys.has('a') || this.activeKeys.has('arrowleft');
      const turnRight = this.activeKeys.has('d') || this.activeKeys.has('arrowright');
      const turnActive = turnLeft !== turnRight;

      let vy = 0.0;
      if (this.activeKeys.has('q')) vy += 0.25;
      if (this.activeKeys.has('e')) vy -= 0.25;

      let vx = this.defaultCruiseVx; // Varsayılan sürekli ileri akış
      if (fwdPressed) {
        vx = turnActive ? 0.38 : 0.75;
      } else if (revPressed) {
        vx = -0.45;
      } else if (turnActive || vy !== 0.0) {
        // Sadece A/D (veya Q/E) basıldığında sıfır yarıçaplı yerinde çevik dönüş / yengeç kayması
        vx = 0.0;
      }

      const yawRate = fwdPressed || revPressed ? 1.35 : 1.55;
      let yaw = 0.0;
      if (turnLeft) yaw += yawRate;
      if (turnRight) yaw -= yawRate;

      this.cmdVelX = vx;
      this.cmdVelY = vy;
      this.cmdYaw = yaw;
    };

    const toggleHud = () => {
      const hidden = document.body.classList.toggle('hud-hidden');
      const hudBtn = document.getElementById('btn-toggle-hud');
      if (hudBtn) hudBtn.textContent = hidden ? 'Show HUD [H]' : 'Hide HUD [H]';
    };
    document.getElementById('btn-toggle-hud')?.addEventListener('click', toggleHud);

    window.addEventListener('keydown', (e) => {
      if ((e.target as HTMLElement).tagName === 'INPUT' || (e.target as HTMLElement).tagName === 'TEXTAREA') return;

      const k = e.key.toLowerCase();

      if (['w', 's', 'a', 'd', 'q', 'e', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright', ' '].includes(k)) {
        e.preventDefault();
      }

      if (['w', 's', 'a', 'd', 'q', 'e', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(k)) {
        this.activeKeys.add(k);
        updateManualCommands();
      }

      if (k === 'r') this.resetSimulation();
      if (e.key === ' ') this.isPaused = !this.isPaused;
      if (k === 'p') {
        // Robotu havaya kaldırıp serbest bırak (sıkışmadan kurtar)
        this.physics.applyTorsoImpulse(0.0, 0.0, 2.8);
      }

      if (k === 't' || k === 'm') {
        this.toggleControlSource();
      }
      if (k === 'i') {
        this.applyBenchmarkPush();
      }
      if (k === 'b') {
        this.throwHeavyBall();
      }
      if (k === 'j') {
        this.toggleJointLabDrawer();
      }
      if (k === 'f') {
        this.renderer.toggleTofVisuals();
        this.syncTofVisUI();
      }
      if (k === 'g') {
        this.toggleSlamMap();
      }
      if (k === 'h') {
        toggleHud();
      }
      if (k === 'k') {
        this.toggleParkourTestMode();
      }
      if (k === 'u') {
        this.navGruTestMode = !this.navGruTestMode;
        this.navGruPolicy.reset();
        console.log(`[Spider Lab] 10Hz GRU Upper Brain: ${this.navGruTestMode ? 'ON' : 'OFF (default parkour)'}`);
      }
      if (k === 'v') {
        this.renderer.camera.position.set(0.85, 0.50, 0.90);
        this.renderer.controls.target.set(0, 0.14, 0);
      }

      // 1, 2, 3, 4, 5 yetenek tuşları (Saf RL Politika Modları)
      if (e.key === '1') this.setSkill('walk');
      if (e.key === '2') this.setSkill('prowl');
      if (e.key === '3') this.setSkill('threat');
      if (e.key === '4') this.setSkill('righting');
      if (e.key === '5') this.setSkill('climb');
    });

    window.addEventListener('keyup', (e) => {
      const k = e.key.toLowerCase();
      this.activeKeys.delete(k);
      updateManualCommands();
    });

    window.addEventListener('blur', () => {
      this.activeKeys.clear();
      updateManualCommands();
    });

    window.addEventListener('pagehide', () => {
      this.physics.dispose();
      this.renderer.dispose();
    });
  }

  public setControlSource(source: 'POLICY' | 'SCRIPTED'): void {
    const changed = this.controlSource !== source;
    this.controlSource = source;
    if (source === 'SCRIPTED') {
      this.adaptivePhaseActive = false;
      this.lastPhaseWarp = 0.0;
    } else if (changed) {
      this.lastPhaseWarp = 0.0;
      this.hasPrevCmdPdTarget = false;
      this.jointTrackErrHist.fill(0);
    }
    if (this.jointLabMode === 'manual' && this.cadController) {
      this.setJointLabModeUI('ik_walk');
    }
    this.syncControlModeUI();
  }

  public toggleControlSource(): void {
    this.setControlSource(this.controlSource === 'POLICY' ? 'SCRIPTED' : 'POLICY');
  }

  private syncControlModeUI(): void {
    const isRl = this.controlSource === 'POLICY';
    if (this.controlSourceBadge) {
      this.controlSourceBadge.innerText = isRl
        ? (this.bamV2TestMode ? '[BAM v3 · 20ms]' : (this.parkourTestMode ? '[PARKOUR TEST]' : '[RL] 1:1 CAD'))
        : '[IK] 1:1 CAD';
      this.controlSourceBadge.className = isRl ? 'badge-policy' : 'badge-scripted';
    }
    if (this.btnModeRl) {
      this.btnModeRl.style.background = isRl ? '#0f172a' : '#ffffff';
      this.btnModeRl.style.borderColor = isRl ? '#059669' : 'rgba(15, 23, 42, 0.20)';
      this.btnModeRl.style.color = isRl ? '#ffffff' : '#334155';
      this.btnModeRl.style.fontWeight = isRl ? '700' : '600';
    }
    if (this.btnModeIk) {
      this.btnModeIk.style.background = !isRl ? '#0f172a' : '#ffffff';
      this.btnModeIk.style.borderColor = !isRl ? '#d97706' : 'rgba(15, 23, 42, 0.20)';
      this.btnModeIk.style.color = !isRl ? '#ffffff' : '#334155';
      this.btnModeIk.style.fontWeight = !isRl ? '700' : '600';
    }
  }

  private syncTofVisUI(): void {
    if (!this.btnTofVis) return;
    const on = this.renderer.isTofVisualsEnabled();
    this.btnTofVis.style.background = on ? '#0f172a' : '#ffffff';
    this.btnTofVis.style.borderColor = on ? '#0284c7' : 'rgba(15, 23, 42, 0.20)';
    this.btnTofVis.style.color = on ? '#ffffff' : '#334155';
    this.btnTofVis.style.fontWeight = on ? '700' : '600';
  }

  private toggleSlamMap(): void {
    this.slamMapVisible = !this.slamMapVisible;
    if (this.slamMapCard) {
      this.slamMapCard.style.display = this.slamMapVisible ? 'block' : 'none';
    }
    if (this.slamMapVisible) {
      this.slamDrawSkip = 0;
    }
    this.syncSlamMapUI();
  }

  private syncSlamMapUI(): void {
    if (this.slamMapCard) {
      this.slamMapCard.style.display = this.slamMapVisible ? 'block' : 'none';
    }
    if (!this.btnSlamMap) return;
    const on = this.slamMapVisible;
    this.btnSlamMap.style.background = on ? '#0f172a' : '#ffffff';
    this.btnSlamMap.style.borderColor = on ? '#0284c7' : 'rgba(15, 23, 42, 0.20)';
    this.btnSlamMap.style.color = on ? '#ffffff' : '#334155';
    this.btnSlamMap.style.fontWeight = on ? '700' : '600';
  }

  private toggleParkourTestMode(): void {
    this.parkourTestMode = !this.parkourTestMode;
    if (!this.parkourTestMode && this.bamV2TestMode) {
      this.bamV2TestMode = false;
      this.physics.bamV2Mode = false;
      this.physics.resetBamV2State();
      this.resetProprioPhaseState();
      this.syncBamV2TestUI();
    }
    this.syncParkourTestUI();
    this.syncControlModeUI();
    console.log(`[Spider Lab] Two-Brain Parkour Test Mode: ${this.parkourTestMode ? 'ON' : 'OFF'}`);
  }

  private syncParkourTestUI(): void {
    if (!this.btnParkourTest) return;
    const on = this.parkourTestMode;
    this.btnParkourTest.style.background = on ? '#0f172a' : '#ffffff';
    this.btnParkourTest.style.borderColor = on ? '#10b981' : 'rgba(15, 23, 42, 0.20)';
    this.btnParkourTest.style.color = on ? '#34d399' : '#334155';
    this.btnParkourTest.style.fontWeight = on ? '700' : '600';
  }

  private resetProprioPhaseState(): void {
    this.jointTrackErrHist.fill(0);
    this.prevCmdPdTargetBuf.fill(0);
    this.hasPrevCmdPdTarget = false;
    this.gaitPhaseRad = 0.0;
    this.lastPhaseWarp = 0.0;
    this.adaptivePhaseActive = false;
    this.snagReflex.reset();
    if (this.isOracleGruValid) {
      this.oracleGruPolicy.reset();
    }
  }

  private async toggleOracleGruTestMode(): Promise<void> {
    this.oracleGruTestMode = !this.oracleGruTestMode;
    if (this.oracleGruTestMode && !this.isOracleGruValid) {
      try {
        const res = await fetch('/assets/hexapod_cad/policy_oracle_gru_test.json');
        if (res.ok) {
          const art = await res.json();
          this.oracleGruPolicy.load(art);
          this.isOracleGruValid = true;
        }
        if (!this.unifiedBamV3Artifact) {
          const uRes = await fetch('/assets/hexapod_cad/policy_unified_bamv3_test.json');
          if (uRes.ok) {
            this.unifiedBamV3Artifact = await uRes.json();
          }
        }
      } catch (err) {
        console.warn('[Spider Lab] Failed to load policy_oracle_gru_test.json:', err);
        this.oracleGruTestMode = false;
      }
    }
    if (this.isOracleGruValid) {
      this.oracleGruPolicy.reset();
    }
    this.resetProprioPhaseState();
    this.syncOracleGruTestUI();
    console.log(`[Spider Lab] TEST: ORACLE GRU Mode: ${this.oracleGruTestMode ? 'ON' : 'OFF'}`);
  }

  private syncOracleGruTestUI(): void {
    if (!this.btnOracleGruTest) return;
    const on = this.oracleGruTestMode;
    this.btnOracleGruTest.style.background = on ? '#0f172a' : '#ffffff';
    this.btnOracleGruTest.style.borderColor = on ? '#38bdf8' : 'rgba(15, 23, 42, 0.20)';
    this.btnOracleGruTest.style.color = on ? '#38bdf8' : '#334155';
    this.btnOracleGruTest.style.fontWeight = on ? '700' : '600';
  }

  private toggleBamV2TestMode(): void {
    this.bamV2TestMode = !this.bamV2TestMode;
    if (this.bamV2TestMode && !this.parkourTestMode) {
      this.parkourTestMode = true;
      this.syncParkourTestUI();
    }
    this.physics.bamV2Mode = this.bamV2TestMode;
    this.physics.resetBamV2State();
    this.resetProprioPhaseState();
    this.syncBamV2TestUI();
    this.syncControlModeUI();
    console.log(`[Spider Lab] STS3215 BAM v2 Sim-to-Real Mode: ${this.bamV2TestMode ? 'ON (20ms delay)' : 'OFF'}`);
  }

  private syncBamV2TestUI(): void {
    if (!this.btnBamV2Test) return;
    const on = this.bamV2TestMode;
    this.btnBamV2Test.style.background = on ? '#0f172a' : '#ffffff';
    this.btnBamV2Test.style.borderColor = on ? '#f59e0b' : 'rgba(15, 23, 42, 0.20)';
    this.btnBamV2Test.style.color = on ? '#fbbf24' : '#334155';
    this.btnBamV2Test.style.fontWeight = on ? '700' : '600';
  }

  public applyBenchmarkPush(): void {
    const deg = this.pushAngles[this.pushAngleIndex % this.pushAngles.length];
    this.pushAngleIndex++;
    const rad = (deg * Math.PI) / 180.0;
    const mag = 1.4; // 1.4 m/s benchmark darbe
    const kx = mag * Math.cos(rad);
    const ky = mag * Math.sin(rad);
    this.physics.applyTorsoImpulse(kx, ky, 0.0);
    console.log(`[Darbe Uygulandı] 1.4 m/s @ ${deg}° (kx=${kx.toFixed(2)}, ky=${ky.toFixed(2)})`);
  }

  private throwDirectionIndex: number = 0;
  private readonly throwDirections: Array<'front' | 'side' | 'diagonal' | 'drop'> = ['front', 'side', 'diagonal', 'drop'];
  private readonly throwLabels: string[] = ['FRONT', 'SIDE', 'DIAGONAL', 'DROP'];

  public throwHeavyBall(): void {
    const state = this.physics.getState();
    const ryaw = this.getYawFromQuat(state.baseQuat);
    const dir = this.throwDirections[this.throwDirectionIndex % this.throwDirections.length];
    const lbl = this.throwLabels[this.throwDirectionIndex % this.throwLabels.length];
    this.throwDirectionIndex++;

    this.physics.throwHeavyBall(state.basePos, ryaw, dir, 5.0);

    const btn = document.getElementById('btn-throw-ball');
    if (btn) {
      btn.innerText = `Thrown (${lbl})`;
      setTimeout(() => {
        btn.innerText = 'Throw Ball (B)';
      }, 1200);
    }
  }

  async start(): Promise<void> {
    const overlay = document.getElementById('loading-overlay');
    const loadingText = document.getElementById('loading-text');

    try {
      if (loadingText) loadingText.innerText = 'Loading Policies & CAD Model...';

      // 1. 1:1 CAD Hexapod Modeli, Tüm RL Politikaları (Walk/Climb/Prowl/Threat/Righting) ve Üst Navigasyon Beynini Yükle
      const t = Date.now();
      const [xmlRes, yamlRes, metaRes, walkRes, prowlRes, threatRes, rightingRes, climbRes, visionRes, navRes] = await Promise.all([
        fetch(`/assets/hexapod_cad/model_cad_compact.xml?v=${t}`),
        fetch(`/assets/hexapod_cad/robot_cad_compact.yaml?v=${t}`),
        fetch(`/assets/hexapod_cad/hexapod_cad_compact.json?v=${t}`),
        fetch(`/assets/hexapod_cad/policy_walk.json?v=${t}`),
        fetch(`/assets/hexapod_cad/policy_prowl.json?v=${t}`),
        fetch(`/assets/hexapod_cad/policy_threat.json?v=${t}`),
        fetch(`/assets/hexapod_cad/policy_righting.json?v=${t}`),
        fetch(`/assets/hexapod_cad/policy_climb.json?v=${t}`),
        fetch(`/assets/policies/policy_vision.json?v=${t}`),
        fetch(`/assets/hexapod_cad/policy_nav.json?v=${t}`),
      ]);

      const xmlText = await xmlRes.text();
      const yamlText = await yamlRes.text();
      const cadMeta: CadMeta = await metaRes.json();
      const walkArtifact: PolicyArtifact = await walkRes.json();
      const prowlArtifact: PolicyArtifact = await prowlRes.json();
      const threatArtifact: PolicyArtifact = await threatRes.json();
      const rightingArtifact: PolicyArtifact = await rightingRes.json();
      const climbArtifact: PolicyArtifact = climbRes.ok ? await climbRes.json() : walkArtifact;
      const visionArtifact: PolicyArtifact = await visionRes.json();

      this.visionRunner.load(visionArtifact);
      this.isVisionValid = true;
      if (navRes.ok) {
        try {
          const navArtifact: PolicyArtifact = await navRes.json();
          this.navPolicy.load(navArtifact);
          this.isNavPolicyValid = true;
          console.log('[Spider Lab] 10Hz Hierarchical Upper-Brain RL (policy_nav.json) Loaded');
        } catch (navErr) {
          console.warn('[Spider Lab] policy_nav.json load warning:', navErr);
        }
      }

      // Non-destructive optional Parkour Test policies (*_test.json + *_bamv2_test.json + unified_bamv3)
      const [navTestRes, navGruRes, sqzTestRes, wcTestRes, walkBamV2Res, rightingBamV2Res, descentBamV2Res, sqzBamV2Res, wcBamV2Res, unifiedBamV3Res] = await Promise.all([
        fetch(`/assets/hexapod_cad/policy_nav_test.json?v=${t}`).catch(() => null),
        fetch(`/assets/hexapod_cad/policy_nav_gru.json?v=${t}`).catch(() => null),
        fetch(`/assets/hexapod_cad/policy_squeeze_test.json?v=${t}`).catch(() => null),
        fetch(`/assets/hexapod_cad/policy_wallclimb_test.json?v=${t}`).catch(() => null),
        fetch(`/assets/hexapod_cad/policy_walk_bamv2_test.json?v=${t}`).catch(() => null),
        fetch(`/assets/hexapod_cad/policy_righting_bamv2_test.json?v=${t}`).catch(() => null),
        fetch(`/assets/hexapod_cad/policy_descent_bamv2_test.json?v=${t}`).catch(() => null),
        fetch(`/assets/hexapod_cad/policy_squeeze_bamv2_test.json?v=${t}`).catch(() => null),
        fetch(`/assets/hexapod_cad/policy_wallclimb_bamv2_test.json?v=${t}`).catch(() => null),
        fetch(`/assets/hexapod_cad/policy_unified_bamv3_test.json?v=${t}`).catch(() => null),
      ]);
      if (navGruRes && navGruRes.ok) {
        try {
          this.navGruPolicy.load(await navGruRes.json());
          this.isNavGruValid = true;
          console.log('[Spider Lab] 10Hz Sensor-Grounded GRU Upper Brain (policy_nav_gru.json) Loaded');
        } catch (gruErr) {
          console.warn('[Spider Lab] policy_nav_gru.json load warning:', gruErr);
        }
      }
      if (navTestRes && navTestRes.ok) {
        try {
          this.navTestPolicy.load(await navTestRes.json());
          this.isNavTestPolicyValid = true;
          console.log('[Spider Lab] [TEST] policy_nav_test.json Loaded');
        } catch { /* optional */ }
      }
      if (sqzTestRes && sqzTestRes.ok) {
        try {
          const art: PolicyArtifact = await sqzTestRes.json();
          this.squeezeTestPolicy.load(art);
          this.squeezeTestArtifact = art;
          console.log('[Spider Lab] [TEST] policy_squeeze_test.json Loaded');
        } catch { /* optional */ }
      }
      if (wcTestRes && wcTestRes.ok) {
        try {
          const art: PolicyArtifact = await wcTestRes.json();
          this.wallclimbTestPolicy.load(art);
          this.wallclimbTestArtifact = art;
          console.log('[Spider Lab] [TEST] policy_wallclimb_test.json Loaded');
        } catch { /* optional */ }
      }
      if (walkBamV2Res && walkBamV2Res.ok) {
        try {
          const art: PolicyArtifact = await walkBamV2Res.json();
          this.walkBamV2Policy.load(art);
          this.walkBamV2Artifact = art;
          console.log('[Spider Lab] [BAM v2] policy_walk_bamv2_test.json Loaded');
        } catch { /* optional */ }
      }
      if (rightingBamV2Res && rightingBamV2Res.ok) {
        try {
          const art: PolicyArtifact = await rightingBamV2Res.json();
          this.rightingBamV2Policy.load(art);
          this.rightingBamV2Artifact = art;
          console.log('[Spider Lab] [BAM v2] policy_righting_bamv2_test.json Loaded');
        } catch { /* optional */ }
      }
      if (descentBamV2Res && descentBamV2Res.ok) {
        try {
          const art: PolicyArtifact = await descentBamV2Res.json();
          this.descentBamV2Policy.load(art);
          this.descentBamV2Artifact = art;
          console.log('[Spider Lab] [BAM v2] policy_descent_bamv2_test.json Loaded');
        } catch { /* optional */ }
      }
      if (sqzBamV2Res && sqzBamV2Res.ok) {
        try {
          const art: PolicyArtifact = await sqzBamV2Res.json();
          this.squeezeBamV2Policy.load(art);
          this.squeezeBamV2Artifact = art;
          console.log('[Spider Lab] [BAM v2] policy_squeeze_bamv2_test.json Loaded');
        } catch { /* optional */ }
      }
      if (wcBamV2Res && wcBamV2Res.ok) {
        try {
          const art: PolicyArtifact = await wcBamV2Res.json();
          this.wallclimbBamV2Policy.load(art);
          this.wallclimbBamV2Artifact = art;
          console.log('[Spider Lab] [BAM v2] policy_wallclimb_bamv2_test.json Loaded');
        } catch { /* optional */ }
      }
      if (unifiedBamV3Res && unifiedBamV3Res.ok) {
        try {
          const art: PolicyArtifact = await unifiedBamV3Res.json();
          this.unifiedBamV3Policy.load(art);
          this.unifiedBamV3Artifact = art;
          console.log('[Spider Lab] [UNIFIED BAM v3] policy_unified_bamv3_test.json Loaded (253D -> 19D)');
        } catch (uErr) {
          console.warn('[Spider Lab] policy_unified_bamv3_test.json load warning:', uErr);
        }
      }
      console.log('[Spider Lab] 1:1 CAD Model + Trained RL Policies Loaded');

      // 2. MuJoCo WASM Init
      if (loadingText) loadingText.innerText = 'Compiling MuJoCo WASM Runtime...';
      this.rawRobotXml = xmlText;
      const injectedXml = UsarEnvironmentLibrary.getInstance().injectEnvironmentIntoXml(
        xmlText,
        this.renderer.currentPresetId
      );
      await this.physics.init(injectedXml, yamlText);
      this.lastAction = new Float32Array(this.physics.numDof);
      this.blendedAction = new Float32Array(this.physics.numDof);
      this.setupFootHUD(this.physics.footNames.length > 0 ? this.physics.footNames : []);

      // 3. Cryptographic Contract Verification
      const verif = await verifyPolicyIntegrity(walkArtifact, yamlText);
      const fullHash = walkArtifact.manifest?.robot_hash || '';
      if (this.robotHashLabel) {
        this.robotHashLabel.innerText = fullHash ? fullHash.replace('sha256:', '').slice(0, 8) : 'cad160';
      }

      if (this.parityStatusLabel) {
        if (verif.valid) {
          this.parityStatusLabel.innerText = 'VERIFIED';
          this.parityStatusLabel.className = 'badge-verified';
        } else {
          this.parityStatusLabel.innerText = 'HASH MISMATCH';
          this.parityStatusLabel.className = 'badge-error';
        }
      }

      // 4. Yetenekleri Önbelleğe Al & Ters Kinematik Denetleyicisini Hazırla (Sadece IK / Lab modunda aktifleşir)
      this.skillPolicies.set('walk', walkArtifact);
      this.skillPolicies.set('climb', climbArtifact);
      this.skillPolicies.set('prowl', prowlArtifact);
      this.skillPolicies.set('threat', threatArtifact);
      this.skillPolicies.set('righting', rightingArtifact);

      this.cadController = new CadHexapodController(cadMeta);
      this.cadController.mode = this.jointLabMode;
      this.syncJointLabSlidersFromTargets(this.cadController.getNominalPose());
      this.syncControlModeUI();

      // Varsayılan yeteneği aktif et (RL Policy modu)
      this.setSkill('walk');

      // 5. Three.js Sahnelerini ve 1:1 VTK 35° Gerçek CAD Görünümünü İnşa Et
      this.renderer.buildRobotFromMujoco(this.physics.model, this.physics.data, this.physics.mujoco);
      try {
        await this.renderer.loadCadSkin('compact');
        this.renderer.updateGeomPoses(this.physics.data, this.physics.defaultPose);
      } catch (cadErr) {
        console.warn('[Spider Lab] CAD skin yüklenemedi, Procedural fallback kullanılıyor:', cadErr);
        this.renderer.setSkin('procedural');
      }

      // Yükleme ekranını kapat
      if (overlay) {
        overlay.style.opacity = '0';
        setTimeout(() => overlay.remove(), 500);
      }

      // Hiyerarşik RL Modu Etiketi
      if (this.visionStatusLabel) {
        this.visionStatusLabel.innerText = '132D ToF RL // RGB + MLX90640 NAV';
        this.visionStatusLabel.style.color = '#38bdf8';
      }

      this.lastTime = performance.now();
      requestAnimationFrame((t) => this.loop(t));
    } catch (err: any) {
      console.error('Başlatma hatası:', err);
      if (loadingText) {
        loadingText.innerText = `Hata: ${err.message}`;
        loadingText.style.color = '#f43f5e';
      }
    }
  }

  public setSkill(skillName: string): void {
    const artifact = this.skillPolicies.get(skillName);
    if (!artifact) return;

    this.currentSkill = skillName;
    this.skillStartTime = this.simTime;
    this.lastPhaseWarp = 0.0;

    try {
      this.policy.load(artifact);
      this.isPolicyValid = true;
      if (this.parityStatusLabel) {
        this.parityStatusLabel.innerText = `SKILL: ${skillName.toUpperCase()}`;
        this.parityStatusLabel.className = 'badge-verified';
      }
    } catch (err) {
      console.error('Skill load error:', err);
    }

    // Update active button state
    this.btnSkills.forEach((btn, name) => {
      if (name === skillName) {
        btn.classList.add('active');
      } else {
        btn.classList.remove('active');
      }
    });

    console.log(`[Spider Lab] Active Brain Swapped to: ${skillName.toUpperCase()}`);
  }

  private initJointLabUI(): void {
    const btnOpen = document.getElementById('btn-joint-lab');
    const drawer = document.getElementById('joint-lab-drawer');
    const btnClose = document.getElementById('btn-jl-close');
    const btnWalk = document.getElementById('jl-mode-walk') as HTMLButtonElement | null;
    const btnSweep = document.getElementById('jl-mode-sweep') as HTMLButtonElement | null;
    const btnManual = document.getElementById('jl-mode-manual') as HTMLButtonElement | null;
    const btnReset = document.getElementById('btn-jl-reset');
    const grid = document.getElementById('jl-grid');

    this.jointLabDrawer = drawer;
    this.jointLabStatusEl = document.getElementById('jl-status');
    this.jointLabModeBtns = {
      ik_walk: btnWalk,
      auto_sweep: btnSweep,
      manual: btnManual,
    };

    this.toggleJointLabDrawer = () => {
      if (!drawer) return;
      const visible = drawer.style.display === 'block';
      drawer.style.display = visible ? 'none' : 'block';
      if (btnOpen) {
        btnOpen.style.background = !visible ? '#0f172a' : 'rgba(2, 132, 199, 0.10)';
        btnOpen.style.color = !visible ? '#ffffff' : '#0369a1';
      }
      if (!visible) {
        const st = this.physics.getState();
        this.updateJointLabTelemetry(st, true);
      }
    };

    btnOpen?.addEventListener('click', () => this.toggleJointLabDrawer());
    btnClose?.addEventListener('click', () => {
      if (drawer) drawer.style.display = 'none';
      if (btnOpen) {
        btnOpen.style.background = 'rgba(2, 132, 199, 0.10)';
        btnOpen.style.color = '#0369a1';
      }
    });

    btnWalk?.addEventListener('click', () => {
      this.setJointLabModeUI('ik_walk');
    });

    btnSweep?.addEventListener('click', () => {
      this.setJointLabModeUI('auto_sweep');
    });

    btnManual?.addEventListener('click', () => {
      const st = this.physics.getState();
      if (this.cadController) {
        this.cadController.setManualFromCurrent(st.jointPos);
      } else {
        for (let i = 0; i < 18 && i < st.jointPos.length; i++) this.rlManualTargets[i] = st.jointPos[i];
      }
      this.setJointLabModeUI('manual');
      this.syncJointLabSlidersFromTargets(
        this.cadController ? this.cadController.manualTargets : this.rlManualTargets
      );
    });

    btnReset?.addEventListener('click', () => {
      if (this.cadController) {
        this.cadController.resetToNominal();
        this.syncJointLabSlidersFromTargets(this.cadController.getNominalPose());
      } else {
        for (let i = 0; i < 18 && i < this.physics.defaultPose.length; i++) {
          this.rlManualTargets[i] = this.physics.defaultPose[i];
        }
        this.syncJointLabSlidersFromTargets(this.physics.defaultPose);
      }
    });

    if (!grid) return;
    grid.innerHTML = '';
    this.jointLabSliders = [];
    this.jointLabAngEls = [];
    this.jointLabTorqEls = [];
    this.jointLabTorqBars = [];
    this.jointLabRows = [];

    const legMetaUI = [
      { code: 'L1', desc: 'Front Left (UART1)' },
      { code: 'R1', desc: 'Front Right (UART2)' },
      { code: 'L2', desc: 'Mid Left (UART1)' },
      { code: 'R2', desc: 'Mid Right (UART2)' },
      { code: 'L3', desc: 'Rear Left (UART1)' },
      { code: 'R3', desc: 'Rear Right (UART2)' },
    ];
    const jointsUI = [
      { label: 'Yaw', min: -43, max: 43 },
      { label: 'Hip', min: -98, max: 98 },
      { label: 'Knee', min: -125, max: 138 },
    ];

    legMetaUI.forEach((leg, lIdx) => {
      const card = document.createElement('div');
      card.className = 'jl-leg-card';
      card.innerHTML = `<div style="display:flex;justify-content:space-between;font-size:10.5px;font-weight:700;color:#0f172a;margin-bottom:2px;"><span>${leg.code} — ${leg.desc}</span><span style="color:#64748b;font-family:monospace;">ID ${lIdx * 3 + 1}..${lIdx * 3 + 3}</span></div>`;

      jointsUI.forEach((jSpec, subIdx) => {
        const idx = lIdx * 3 + subIdx;
        const row = document.createElement('div');
        row.className = 'jl-row';
        row.innerHTML = `
          <span style="color:#475569;font-weight:600;">${jSpec.label}</span>
          <input type="range" id="jl-slider-${idx}" min="${jSpec.min}" max="${jSpec.max}" step="0.5" value="0" />
          <span id="jl-ang-${idx}" style="font-family:monospace;text-align:right;color:#0f172a;font-weight:700;">0.0°</span>
          <div>
            <div id="jl-torq-${idx}" style="font-family:monospace;font-size:9.5px;text-align:right;color:#047857;font-weight:700;">0.00Nm</div>
            <div class="jl-tbar-wrap"><div id="jl-tbar-${idx}" class="jl-tbar"></div></div>
          </div>
        `;
        card.appendChild(row);

        const slider = row.querySelector(`#jl-slider-${idx}`) as HTMLInputElement;
        const angEl = row.querySelector(`#jl-ang-${idx}`) as HTMLElement;
        const torqEl = row.querySelector(`#jl-torq-${idx}`) as HTMLElement;
        const barEl = row.querySelector(`#jl-tbar-${idx}`) as HTMLElement;

        slider.addEventListener('input', () => {
          if (this.jointLabMode !== 'manual') {
            const st = this.physics.getState();
            if (this.cadController) this.cadController.setManualFromCurrent(st.jointPos);
            else {
              for (let k = 0; k < 18 && k < st.jointPos.length; k++) this.rlManualTargets[k] = st.jointPos[k];
            }
            this.setJointLabModeUI('manual');
          }
          const rad = (parseFloat(slider.value) * Math.PI) / 180.0;
          if (this.cadController) this.cadController.manualTargets[idx] = rad;
          this.rlManualTargets[idx] = rad;
          angEl.textContent = `${parseFloat(slider.value).toFixed(1)}°`;
        });

        this.jointLabRows.push(row);
        this.jointLabSliders.push(slider);
        this.jointLabAngEls.push(angEl);
        this.jointLabTorqEls.push(torqEl);
        this.jointLabTorqBars.push(barEl);
      });
      grid.appendChild(card);
    });
  }

  private setJointLabModeUI(mode: JointLabMode): void {
    this.jointLabMode = mode;
    if (this.cadController) this.cadController.mode = mode;
    (Object.keys(this.jointLabModeBtns) as JointLabMode[]).forEach((m) => {
      const btn = this.jointLabModeBtns[m];
      if (!btn) return;
      if (m === mode) btn.classList.add('active');
      else btn.classList.remove('active');
    });
  }

  private syncJointLabSlidersFromTargets(targets: Float32Array): void {
    for (let i = 0; i < Math.min(18, targets.length, this.jointLabSliders.length); i++) {
      const deg = (targets[i] * 180.0) / Math.PI;
      this.jointLabSliders[i].value = deg.toFixed(1);
      if (this.jointLabAngEls[i]) this.jointLabAngEls[i].textContent = `${deg.toFixed(1)}°`;
    }
  }

  private updateJointLabTelemetry(st: RobotPhysicsState, forceSliderSync = false): void {
    if (!this.jointLabDrawer || this.jointLabDrawer.style.display === 'none') return;
    if (this.jointLabStatusEl) {
      if (this.cadController && (this.controlSource === 'SCRIPTED' || this.jointLabMode !== 'ik_walk')) {
        this.jointLabStatusEl.textContent = this.cadController.sweepStatusLabel;
      } else if (this.jointLabMode === 'manual') {
        this.jointLabStatusEl.textContent = 'Manual 18-Joint Control (1:1 CAD)';
      } else {
        this.jointLabStatusEl.textContent = 'RL Policy (1:1 CAD Live 18-Joint Telemetry)';
      }
    }

    const activeSet = new Set(this.cadController?.activeSweepJoints ?? []);
    const n = Math.min(18, st.jointPos.length, this.jointLabSliders.length);
    let totalTorque = 0.0;
    for (let i = 0; i < n; i++) {
      const deg = (st.jointPos[i] * 180.0) / Math.PI;
      if (this.jointLabMode !== 'manual' || forceSliderSync) {
        if (document.activeElement !== this.jointLabSliders[i]) {
          this.jointLabSliders[i].value = deg.toFixed(1);
        }
      }
      this.jointLabAngEls[i].textContent = `${deg.toFixed(1)}°`;

      const rawTauAbs = Math.abs(this.physics.jointTorques[i] ?? 0.0);
      const tauAbs = this.jointTorqueEma[i] + 0.18 * (rawTauAbs - this.jointTorqueEma[i]);
      this.jointTorqueEma[i] = tauAbs;
      totalTorque += tauAbs;
      this.jointLabTorqEls[i].textContent = `${tauAbs.toFixed(2)}Nm`;
      this.jointLabTorqEls[i].style.color = tauAbs > 2.4 ? '#dc2626' : tauAbs > 1.6 ? '#d97706' : '#047857';
      const pct = Math.min(100, (tauAbs / 2.94) * 100);
      const bar = this.jointLabTorqBars[i];
      bar.style.width = `${pct.toFixed(0)}%`;
      bar.style.background = pct > 82 ? '#dc2626' : pct > 55 ? '#d97706' : '#059669';

      if (activeSet.has(i)) this.jointLabRows[i].classList.add('jl-active');
      else this.jointLabRows[i].classList.remove('jl-active');
    }
    if (this.jlTotalPowerEl) {
      this.jlTotalPowerEl.textContent = `${totalTorque.toFixed(2)} N·m`;
    }
    if (this.jlTotalBarEl) {
      const loadPct = Math.min(100, (totalTorque / 52.92) * 100);
      this.jlTotalBarEl.style.width = `${loadPct.toFixed(0)}%`;
      this.jlTotalBarEl.style.background = loadPct > 72 ? '#dc2626' : loadPct > 45 ? '#d97706' : '#0284c7';
    }
  }

  private resetSimulation(): void {
    this.physics.reset();
    const activePreset = this.renderer.envLibrary.getPreset(this.renderer.currentPresetId);
    if (activePreset?.defaultRobotSpawn && activePreset.defaultRobotSpawn[2] > 0.12) {
      const [sx, sy, sz] = activePreset.defaultRobotSpawn;
      this.physics.teleport(sx, sy, sz);
    }
    if (this.cadController) this.cadController.resetToNominal();
    this.simTime = 0.0;
    this.cmdVelX = this.defaultCruiseVx; // Sürekli ileri akış (0.65 m/s)
    this.cmdVelY = 0.0;
    this.cmdYaw = 0.0;
    const target = activePreset?.defaultTargetWaypoint ?? { x: 5.10, y: 0.0 };
    this.targetSimPos = target;
    this.userOverrodeWaypoint = false;
    this.renderer.updateTargetVisual(target.x, target.y);
    this.accumulator = 0.0;
    this.lastTime = performance.now();
    this.lastAction.fill(0);
    this.blendedAction.fill(0);
    this.blendedBasePose = null;
    this.navHistVx.fill(0);
    this.navHistWz.fill(0);
    this.navHistFrontZ.fill(0);
    this.vxHist.fill(0);
    this.cmdVxHist.fill(0);
    this.torqueHist.fill(0);
    this.contactHist.fill(0);
    this.chartHead = 0;
    this.chartFrameSkip = 0;
    this.lastMazeMapTick = -1;
    this.slamDrawSkip = 0;
    this.navMazeMapper.reset();
    this.navGruPolicy.reset();
    this.navGruVxErrEma = 0.0;
    this.navFootContactEma.fill(1.0);
    this.navImuSumVx = 0.0;
    this.navImuSumVy = 0.0;
    this.navImuSumWz = 0.0;
    this.navImuSumRoll = 0.0;
    this.navImuSumPitch = 0.0;
    this.navImuCount = 0;
    this.navLatchedTurn = 0.0;
    this.navMazeSealed = false;
    this.navStallEma = 0.0;
    this.navEscapePhase = 0.0;
    this.navPosHist.length = 0;
    this.navStepCounter = 0;
    this.ceilExitLatchSec = 0.0;
    this.corridorExitLatchSec = 0.0;
    this.wallMantleLatchSec = 0.0;
    this.descentLatchSec = 0.0;
    this.gapExitHoldSec = 0.0;
    this.tofFilter.reset();
    this.terrainCourse.resetToFMemory();
    this.resetProprioPhaseState();
    this.parkourActiveMode = 'NORMAL';
    this.lastResolvedSlot = this.currentSkill;
    this.policyBlendTimer = 0.0;
    this.prevPdTargetsBuf.fill(0);
    this.lastSupportGroundZ = 0.0;
    this.cmdBodyH = -0.008;
    this.cmdAlphaL = 0.0;
    this.cmdAlphaR = 0.0;
    this.navModeLabel = 'RL-NAV: CRUISE';
    this.navTargetVx = 0.52;
    this.navTargetVy = 0.0;
    this.navTargetWz = 0.0;
    this.navTargetBodyH = -0.008;
    this.navTargetAlphaL = 0.0;
    this.navTargetAlphaR = 0.0;
  }

  public async switchRobotModel(modelType: 'octopod' | 'hexapod'): Promise<void> {
    if (this.currentRobotModel === modelType) return;
    this.currentRobotModel = modelType;

    const t = Date.now();
    const policyPrefix = modelType === 'hexapod' ? '/assets/hexapod' : '/assets/policies';
    const xmlUrl = modelType === 'hexapod' ? `/assets/hexapod/model.xml?v=${t}` : `/assets/model.xml?v=${t}`;
    const yamlUrl = modelType === 'hexapod' ? `/assets/hexapod/robot.yaml?v=${t}` : `/assets/robot.yaml?v=${t}`;

    try {
      const [xmlRes, yamlRes, walkRes, prowlRes, threatRes, rightingRes] = await Promise.all([
        fetch(xmlUrl),
        fetch(yamlUrl),
        fetch(`${policyPrefix}/policy_walk.json?v=${t}`),
        fetch(`${policyPrefix}/policy_prowl.json?v=${t}`),
        fetch(`${policyPrefix}/policy_threat.json?v=${t}`),
        fetch(`${policyPrefix}/policy_righting.json?v=${t}`),
      ]);

      const xmlText = await xmlRes.text();
      const yamlText = await yamlRes.text();
      const walkArtifact: PolicyArtifact = await walkRes.json();
      const prowlArtifact: PolicyArtifact = await prowlRes.json();
      const threatArtifact: PolicyArtifact = await threatRes.json();
      const rightingArtifact: PolicyArtifact = await rightingRes.json();

      this.rawRobotXml = xmlText;
      const injectedXml = UsarEnvironmentLibrary.getInstance().injectEnvironmentIntoXml(
        xmlText,
        this.renderer.currentPresetId
      );
      await this.physics.init(injectedXml, yamlText);
      this.lastAction = new Float32Array(this.physics.numDof);
      this.blendedAction = new Float32Array(this.physics.numDof);
      this.setupFootHUD(this.physics.footNames.length > 0 ? this.physics.footNames : []);

      let climbArtifact: PolicyArtifact = walkArtifact;
      try {
        const climbRes = await fetch(`${policyPrefix}/policy_climb.json?v=${t}`);
        if (climbRes.ok) climbArtifact = await climbRes.json();
      } catch {
        climbArtifact = walkArtifact;
      }

      this.skillPolicies.set('walk', walkArtifact);
      this.skillPolicies.set('climb', climbArtifact);
      this.skillPolicies.set('prowl', prowlArtifact);
      this.skillPolicies.set('threat', threatArtifact);
      this.skillPolicies.set('righting', rightingArtifact);
      this.setSkill('walk');

      this.isNavPolicyValid = false;
      if (modelType === 'hexapod') {
        try {
          const navRes = await fetch(`${policyPrefix}/policy_nav.json?v=${t}`);
          if (navRes.ok) {
            const navArtifact: PolicyArtifact = await navRes.json();
            this.navPolicy.load(navArtifact);
            this.isNavPolicyValid = true;
          }
        } catch {
          this.isNavPolicyValid = false;
        }
      }

      const verif = await verifyPolicyIntegrity(walkArtifact, yamlText);
      const fullHash = walkArtifact.manifest?.robot_hash || '';
      if (this.robotHashLabel) {
        this.robotHashLabel.innerText = fullHash ? fullHash.replace('sha256:', '').slice(0, 8) : (modelType === 'hexapod' ? 'hexapod6' : 'octopod8');
      }
      if (verif.valid && this.parityStatusLabel) {
        this.parityStatusLabel.innerText = `VERIFIED (${modelType.toUpperCase()})`;
        this.parityStatusLabel.className = 'badge-verified';
      }

      this.renderer.buildRobotFromMujoco(this.physics.model, this.physics.data, this.physics.mujoco);

      // Buton stillerini güncelle
      const btnOcto = document.getElementById('model-octopod');
      const btnHexa = document.getElementById('model-hexapod');
      if (btnOcto && btnHexa) {
        if (modelType === 'hexapod') {
          btnHexa.style.background = 'rgba(56, 189, 248, 0.2)';
          btnHexa.style.borderColor = '#38bdf8';
          btnOcto.style.background = '';
          btnOcto.style.borderColor = '';
        } else {
          btnOcto.style.background = 'rgba(56, 189, 248, 0.2)';
          btnOcto.style.borderColor = '#38bdf8';
          btnHexa.style.background = '';
          btnHexa.style.borderColor = '';
        }
      }

      this.resetSimulation();
      console.log(`[Spider Lab] Robot Modeli Değiştirildi: ${modelType.toUpperCase()} (${this.physics.numDof}-DOF)`);
    } catch (err) {
      console.error('[Spider Lab] Robot switch error:', err);
    }
  }

  /**
   * 10 Hz Hiyerarşik Üst Beyin RL + Deterministik Güvenlik Kalkanı (EC-1 .. EC-12)
   */
  /**
   * Unified BAM v3 açıkken çalışan sade, yerçekimi-düzeltmeli (gravity-aligned) 3-durumlu üst yönlendirici:
   *   1. GOAL_REACHED: Hedefe varışta dur.
   *   2. TRUE_HAZARD_AVOID: Yalnızca gerçekten geçilmez dik duvar (>13.5 cm ve tavan/kiriş açıklığı yok)
   *      veya bacak boyunu aşan gerçek uçurum (<-25 cm dünya-Z) varsa SLAM A* etrafından dolaş.
   *   3. DIRECT_OR_ASTAR_DRIVE: Basamak, köprü boşluğu, 9.5 cm duvar, 28 cm dar yarık, alçak tavan ve
   *      24 cm kademeli inişlerde mod değiştirmeden veya sahte UNJAM/CLIFF geri vitesi basmadan akıcı sür.
   */
  private stepUnifiedUpperNav(
    st: RobotPhysicsState,
    ryaw: number,
    tof: { clearLeft: number; clearRight: number; clearCeil: number; clearCeilAhead?: number },
    visualNav: { thermalDetected: boolean; thermalDistM: number; visualAvoidSteer: number; frontClearanceScore: number },
    distToTarget: number,
    effectiveDeltaYaw: number
  ): void {
    const effectiveCeil = Math.min(tof.clearCeil, tof.clearCeilAhead ?? tof.clearCeil);
    const cy50 = Math.cos(ryaw);
    const sy50 = Math.sin(ryaw);
    const vx50 = cy50 * st.baseLinVel[0] + sy50 * st.baseLinVel[1];
    this.navImuSumVx += vx50;
    this.navImuCount++;

    // Gövde pitch/roll eğiminden BAĞIMSIZ (gravity-aligned) dünya-Z yükseklik farkı
    this.gravNavGridBuf = this.terrainCourse.computeElevationGrid(
      st.basePos[0],
      st.basePos[1],
      st.basePos[2],
      ryaw,
      this.gravNavGridBuf,
      false,
      -0.30,
      0.40,
      0.0,
      0.0,
      this.lastSupportGroundZ,
      true
    );

    const runUpperTick = this.navStepCounter % 5 === 0;
    this.navStepCounter++;

    if (runUpperTick) {
      const vxAvg = this.navImuSumVx / Math.max(1, this.navImuCount);
      this.navImuSumVx = 0.0;
      this.navImuCount = 0;

      const frontCenter: number[] = [];
      const nearFront: number[] = [];
      const farCenter: number[] = [];
      for (let r = 0; r < 9; r++) {
        const lx = this.terrainCourse.gridLocalX[r * 7];
        for (let c = 0; c < 7; c++) {
          const ly = this.terrainCourse.gridLocalY[c];
          const v = this.gravNavGridBuf[r * 7 + c];
          if (lx >= 0.12 && Math.abs(ly) <= 0.065) frontCenter.push(v);
          if (lx >= 0.08 && lx <= 0.22 && Math.abs(ly) <= 0.105) nearFront.push(v);
          if (lx >= 0.20 && Math.abs(ly) <= 0.085) farCenter.push(v);
        }
      }
      frontCenter.sort((a, b) => a - b);
      nearFront.sort((a, b) => a - b);
      farCenter.sort((a, b) => a - b);

      const gravFrontPeak = frontCenter.length > 0 ? frontCenter[Math.max(0, frontCenter.length - 2)] : 0.0;
      const gravNearPeak = nearFront.length > 0 ? nearFront[Math.max(0, nearFront.length - 3)] : 0.0;
      const gravNearLow = nearFront.length > 0 ? nearFront[Math.min(nearFront.length - 1, 2)] : 0.0;
      const gravFarPeak = farCenter.length > 0 ? farCenter[Math.max(0, farCenter.length - 2)] : 0.0;

      const isCrossableGap =
        gravNearLow < -0.065 &&
        gravFarPeak - gravNearLow >= 0.060 &&
        gravFarPeak >= -0.040 &&
        gravFrontPeak <= 0.130;

      const underLowBeam = effectiveCeil < 0.21 && gravFrontPeak <= 0.045;
      const rawFwdRays = underLowBeam ? [] : this.renderer.getForwardToFFan(st.basePos, ryaw);
      const centerFwdDist = underLowBeam ? 0.85 : (rawFwdRays[2]?.dist ?? 0.85);

      const isMazePreset =
        this.renderer.currentPresetId === 'zero_exit_labyrinth' ||
        this.renderer.currentPresetId === 'dead_end_u_maze' ||
        this.renderer.currentPresetId === 'narrow_squeeze_maze';

      // Gerçekten geçilmez dik duvar (>13.5 cm) veya gerçek uçurum (<-25 cm dünya-Z)
      const isTrueTallWall =
        !underLowBeam &&
        effectiveCeil >= 0.22 &&
        (gravFrontPeak > 0.135 || (gravNearPeak > 0.135 && centerFwdDist < 0.26));
      const isTrueAbyss =
        gravNearLow < -0.25 &&
        !isCrossableGap &&
        this.renderer.currentPresetId !== 'rubble_slope_descent';

      this.navMazeMapper.updateFromToF(
        st.basePos[0],
        st.basePos[1],
        ryaw,
        this.terrainCourse.gridLocalX,
        this.terrainCourse.gridLocalY,
        this.gravNavGridBuf,
        tof.clearLeft,
        tof.clearRight,
        rawFwdRays,
        isTrueAbyss
      );
      this.lastMazeMapTick = Math.round(this.simTime / this.dtPolicy);

      const rawHdg = ryaw + effectiveDeltaYaw;
      const curGoalX = st.basePos[0] + distToTarget * Math.cos(rawHdg);
      const curGoalY = st.basePos[1] + distToTarget * Math.sin(rawHdg);
      const mapBlocked = this.navMazeMapper.hasObstacleOnSegment(st.basePos[0], st.basePos[1], curGoalX, curGoalY, 2.2);

      let planDeltaYaw = effectiveDeltaYaw;
      this.navMazeSealed = false;
      if (isMazePreset || isTrueTallWall || isTrueAbyss || mapBlocked) {
        const sub = this.navMazeMapper.planSubgoal(st.basePos[0], st.basePos[1], curGoalX, curGoalY);
        this.navMazeSealed = sub.sealed;
        const subHdg = Math.atan2(sub.subY - st.basePos[1], sub.subX - st.basePos[0]);
        planDeltaYaw = Math.atan2(Math.sin(subHdg - ryaw), Math.cos(subHdg - ryaw));
      } else {
        this.navMazeMapper.clearLastPath();
      }

      // Yalnızca gerçek dik duvara burun dayalıyken (labirent köşesi) yumuşak geri-dönüş izni
      if (isTrueTallWall && Math.abs(vxAvg) < 0.03 && this.cmdVelX > 0.15) {
        this.navStallEma = Math.min(1.0, this.navStallEma + 0.18);
      } else {
        this.navStallEma = Math.max(0.0, this.navStallEma - 0.15);
      }

      this.parkourActiveMode = 'NORMAL';
      const absYaw = Math.abs(planDeltaYaw);
      let tVx = 0.30;
      let tVy = 0.0;
      let tWz = Math.max(-1.25, Math.min(1.25, 2.15 * planDeltaYaw));
      let label = 'UNIFIED v3: CRUISE';

      // Durum 1: GOAL_REACHED
      if (distToTarget <= 0.095) {
        tVx = 0.0;
        tVy = 0.0;
        tWz = 0.0;
        label = 'UNIFIED v3: GOAL REACHED';
      }
      // Durum 2: TRUE_HAZARD_AVOID (yalnızca >13.5 cm gerçek duvar veya <-25 cm gerçek uçurum)
      else if (isTrueAbyss) {
        tVx = gravNearLow < -0.27 ? -0.14 : 0.0;
        tWz = planDeltaYaw >= 0.0 ? 1.20 : -1.20;
        label = 'UNIFIED v3: ABYSS AVOID';
      } else if (isTrueTallWall && (centerFwdDist < 0.24 || this.navStallEma > 0.65)) {
        const turnSign = Math.abs(planDeltaYaw) > 0.20
          ? (planDeltaYaw >= 0.0 ? 1.0 : -1.0)
          : (tof.clearLeft >= tof.clearRight ? 1.0 : -1.0);
        tVx = this.navStallEma > 0.65 ? -0.18 : 0.04;
        tWz = 1.25 * turnSign;
        label = 'UNIFIED v3: WALL ROUTE';
      }
      // Durum 3: DIRECT_OR_ASTAR_DRIVE (tüm basamak, boşluk, 9.5 cm duvar, dar yarık, alçak tavan ve inişler!)
      else {
        if (absYaw > 0.95) {
          tVx = 0.04;
          tWz = 1.35 * (planDeltaYaw >= 0.0 ? 1.0 : -1.0);
        } else {
          const turnScale = Math.max(0.25, Math.cos(absYaw * 1.15));
          const baseSpeed = distToTarget < 0.45 ? Math.max(0.18, distToTarget * 0.72) : 0.31;
          tVx = baseSpeed * turnScale;
        }

        // Dar koridor / yarık içinde yumuşak Y-merkezleme (merdivenlerde asla sahte yaw üretmez)
        if ((tof.clearLeft + tof.clearRight) < 0.48 && effectiveCeil > 0.08) {
          tVy = Math.max(-0.09, Math.min(0.09, (tof.clearLeft - tof.clearRight) * 0.85));
          label = effectiveCeil < 0.165 ? 'UNIFIED v3: LOW-ROOF SQUEEZE' : 'UNIFIED v3: SLIT FOLD';
        } else if (effectiveCeil < 0.165) {
          label = 'UNIFIED v3: LOW CROUCH';
        } else if (isCrossableGap) {
          tVx = Math.max(tVx, 0.30);
          label = 'UNIFIED v3: GAP CROSS';
        } else if (gravFrontPeak >= 0.055 && gravFrontPeak <= 0.130) {
          tVx = Math.max(tVx, 0.30);
          label = 'UNIFIED v3: WALL CLIMB';
        } else if (gravFrontPeak >= 0.018 && gravFrontPeak < 0.055) {
          label = 'UNIFIED v3: STAIR CLIMB';
        } else if (gravNearLow < -0.035) {
          tVx = Math.min(tVx, 0.27);
          label = 'UNIFIED v3: DESCENT';
        } else if (visualNav.thermalDetected) {
          label = `UNIFIED v3: IR LOCK ${visualNav.thermalDistM.toFixed(1)}m`;
        } else if (isMazePreset || mapBlocked) {
          label = 'UNIFIED v3: A* ROUTE';
        }
      }

      this.navTargetVx = tVx;
      this.navTargetVy = tVy;
      this.navTargetWz = tWz;
      this.navTargetBodyH = 0.0;
      this.navTargetAlphaL = 0.0;
      this.navTargetAlphaR = 0.0;
      this.navModeLabel = label;

      if (this.visionNavBadge) {
        this.visionNavBadge.innerText = label;
        this.visionNavBadge.style.color =
          label.includes('AVOID') || label.includes('WALL ROUTE')
            ? '#fbbf24'
            : label.includes('CRUISE') || label.includes('ROUTE')
              ? '#38bdf8'
              : '#34d399';
      }
    }

    const k = 0.30;
    const kYaw = 0.55;
    this.cmdVelX += k * (this.navTargetVx - this.cmdVelX);
    this.cmdVelY += k * (this.navTargetVy - this.cmdVelY);
    this.cmdYaw += kYaw * (this.navTargetWz - this.cmdYaw);
    this.cmdBodyH = 0.0;
    this.cmdAlphaL = 0.0;
    this.cmdAlphaR = 0.0;
  }

  private stepUpperNavPolicy(
    st: RobotPhysicsState,
    ryaw: number,
    tof: { clearLeft: number; clearRight: number; clearCeil: number; clearCeilAhead?: number },
    visualNav: { thermalDetected: boolean; thermalDistM: number; visualAvoidSteer: number; frontClearanceScore: number },
    distToTarget: number,
    effectiveDeltaYaw: number
  ): void {
    if (this.useUnifiedBamV3 && this.bamV2TestMode && this.unifiedBamV3Artifact) {
      this.stepUnifiedUpperNav(st, ryaw, tof, visualNav, distToTarget, effectiveDeltaYaw);
      return;
    }
    const qw50 = st.baseQuat[0], qx50 = st.baseQuat[1], qy50 = st.baseQuat[2], qz50 = st.baseQuat[3];
    const roll50 = Math.atan2(2 * (qw50 * qx50 + qy50 * qz50), 1 - 2 * (qx50 * qx50 + qy50 * qy50));
    const pitch50 = Math.asin(Math.max(-1, Math.min(1, 2 * (qw50 * qy50 - qz50 * qx50))));
    const effectiveCeil = Math.min(tof.clearCeil, tof.clearCeilAhead ?? tof.clearCeil);

    this.navElevGridBuf = this.terrainCourse.computeElevationGrid(
      st.basePos[0],
      st.basePos[1],
      st.basePos[2],
      ryaw,
      this.navElevGridBuf,
      true,
      -0.25,
      0.40,
      pitch50,
      roll50,
      this.lastSupportGroundZ
    );

    const cy50 = Math.cos(ryaw);
    const sy50 = Math.sin(ryaw);
    const vx50 = cy50 * st.baseLinVel[0] + sy50 * st.baseLinVel[1];
    const vy50 = -sy50 * st.baseLinVel[0] + cy50 * st.baseLinVel[1];
    const wz50 = st.baseAngVel[2];
    this.navImuSumVx += vx50;
    this.navImuSumVy += vy50;
    this.navImuSumWz += wz50;
    this.navImuSumRoll += roll50;
    this.navImuSumPitch += pitch50;
    this.navImuCount++;
    for (let fi = 0; fi < 6; fi++) {
      const c = st.feetContact[fi] ? 1.0 : 0.0;
      this.navFootContactEma[fi] = 0.90 * this.navFootContactEma[fi] + 0.10 * c;
    }

    const runUpperTick = this.navStepCounter % 5 === 0;
    this.navStepCounter++;

    if (runUpperTick) {
      // Ön bölge (r=5..8, c=1..5) ve yakın/uzak alt bölgelerden gürültüye dayanıklı 2. uç değerleri çıkar
      const frontVals: number[] = [];
      const frontCenterVals: number[] = [];
      const farCenterVals: number[] = [];
      const frontLeftEdgeVals: number[] = [];
      const frontRightEdgeVals: number[] = [];
      const frontLeftVals: number[] = [];
      const frontRightVals: number[] = [];
      const nearFrontVals: number[] = [];
      let leftEdgeSum = 0.0;
      let leftEdgeN = 0;
      let rightEdgeSum = 0.0;
      let rightEdgeN = 0;

      for (let r = 0; r < 9; r++) {
        const lx = this.terrainCourse.gridLocalX[r * 7];
        for (let c = 0; c < 7; c++) {
          const v = this.navElevGridBuf[r * 7 + c];
          const ly = this.terrainCourse.gridLocalY[c];
          if (lx >= 0.14 && Math.abs(ly) <= 0.105) frontVals.push(v);
          if (lx >= 0.14 && Math.abs(ly) <= 0.055) frontCenterVals.push(v);
          if (lx >= 0.20 && Math.abs(ly) <= 0.08) farCenterVals.push(v);
          if (lx >= 0.14 && ly > 0.055) frontLeftEdgeVals.push(v);
          if (lx >= 0.14 && ly < -0.055) frontRightEdgeVals.push(v);
          if (lx >= 0.14 && ly > 0.02) frontLeftVals.push(v);
          if (lx >= 0.14 && ly < -0.02) frontRightVals.push(v);
          if (lx >= 0.08 && lx <= 0.22 && Math.abs(ly) <= 0.105) nearFrontVals.push(v);
          if (lx >= 0.0 && ly >= 0.095) {
            leftEdgeSum += v;
            leftEdgeN++;
          }
          if (lx >= 0.0 && ly <= -0.095) {
            rightEdgeSum += v;
            rightEdgeN++;
          }
        }
      }

      const topK = (arr: number[], k: number): number => {
        if (arr.length === 0) return 0.0;
        const s = [...arr].sort((a, b) => a - b);
        return s[Math.max(0, s.length - k)];
      };
      const top3 = (arr: number[]): number => topK(arr, 3);
      const bot3 = (arr: number[]): number => {
        if (arr.length === 0) return 0.0;
        const s = [...arr].sort((a, b) => a - b);
        return s[Math.min(s.length - 1, 2)];
      };

      const frontWallPeak = top3(frontVals);
      const frontCenterPeak = topK(frontCenterVals, 2);
      const farCenterPeak = topK(farCenterVals, 2);
      const frontLeftEdgePeak = topK(frontLeftEdgeVals, 2);
      const frontRightEdgePeak = topK(frontRightEdgeVals, 2);
      const nearWallPeak = top3(nearFrontVals);
      const frontCliffLow = bot3(frontVals);
      const nearCliffLow = bot3(nearFrontVals);
      const frontLeftPeak = top3(frontLeftVals);
      const frontRightPeak = top3(frontRightVals);
      const leftEdgeMean = leftEdgeN > 0 ? leftEdgeSum / leftEdgeN : 0.0;
      const rightEdgeMean = rightEdgeN > 0 ? rightEdgeSum / rightEdgeN : 0.0;

      const invN = 1.0 / Math.max(1, this.navImuCount);
      const vx_b = this.navImuSumVx * invN;
      const vy_b = this.navImuSumVy * invN;
      const wz_b = this.navImuSumWz * invN;
      const rollRad = this.navImuSumRoll * invN;
      const pitchRad = this.navImuSumPitch * invN;
      this.navImuSumVx = 0.0;
      this.navImuSumVy = 0.0;
      this.navImuSumWz = 0.0;
      this.navImuSumRoll = 0.0;
      this.navImuSumPitch = 0.0;
      this.navImuCount = 0;

      const crouchBias = Math.max(0.0, (this.lastSupportGroundZ + 0.060) - st.basePos[2]);
      const effFrontCenterPeak = Math.max(0.0, frontCenterPeak - crouchBias);
      const effFrontWallPeak = Math.max(0.0, frontWallPeak - crouchBias);
      const effNearWallPeak = Math.max(0.0, nearWallPeak - crouchBias);
      const hasClimbHeadroom =
        effectiveCeil >= Math.max(effFrontCenterPeak, this.lastTacticalPerception.frontStepMaxZ) + 0.145;

      // Yerleşik ToF 2D doluluk haritasını güncelle & çok-dönüşlü labirent alt-hedefini planla
      const rawFwdRays = this.renderer.getForwardToFFan(st.basePos, ryaw);
      // getForwardToFFan angles: [-0.45 (frOuter), -0.22 (frRay), 0.0 (center), +0.22 (flRay), +0.45 (flOuter)]
      const frOuter = rawFwdRays[0]?.dist ?? 0.85;
      const frRay = rawFwdRays[1]?.dist ?? 0.85;
      const underPassableBeam = effectiveCeil < 0.21 && effFrontCenterPeak < 0.03;
      const centerFwdDist = underPassableBeam ? 0.85 : (rawFwdRays[2]?.dist ?? 0.85);
      const flRay = rawFwdRays[3]?.dist ?? 0.85;
      const flOuter = rawFwdRays[4]?.dist ?? 0.85;
      const nearOrFrontCliff = Math.min(frontCliffLow, nearCliffLow);
      const farRecovery = farCenterPeak - nearOrFrontCliff;
      const isCrossableGap =
        nearOrFrontCliff < -0.075 &&
        farRecovery >= 0.065 &&
        farCenterPeak >= -0.035 &&
        effFrontCenterPeak <= 0.125;
      this.navMazeMapper.updateFromToF(
        st.basePos[0],
        st.basePos[1],
        ryaw,
        this.terrainCourse.gridLocalX,
        this.terrainCourse.gridLocalY,
        this.navElevGridBuf,
        tof.clearLeft,
        tof.clearRight,
        underPassableBeam ? [] : rawFwdRays,
        !isCrossableGap && this.renderer.currentPresetId !== 'rubble_slope_descent'
      );
      this.lastMazeMapTick = Math.round(this.simTime / this.dtPolicy);
      const isMazePreset =
        this.renderer.currentPresetId === 'zero_exit_labyrinth' ||
        this.renderer.currentPresetId === 'dead_end_u_maze';
      if (isCrossableGap) {
        this.gapExitHoldSec = 1.25;
      } else {
        this.gapExitHoldSec = Math.max(0.0, this.gapExitHoldSec - 0.10);
      }
      const onClimbableStep =
        !isMazePreset &&
        hasClimbHeadroom &&
        effFrontWallPeak <= 0.125 &&
        effNearWallPeak <= 0.125 &&
        ((effFrontCenterPeak >= 0.018 && effFrontCenterPeak <= 0.125) ||
          (this.lastTacticalPerception.frontStepMaxZ >= 0.018 &&
            this.lastTacticalPerception.frontStepMaxZ <= 0.125));
      if (this.navStallEma > 0.42 && !onClimbableStep && !isCrossableGap && this.gapExitHoldSec <= 0.0) {
        const sideY =
          frontRightEdgePeak > frontLeftEdgePeak + 0.02 || frOuter + 0.08 < flOuter
            ? -0.10
            : frontLeftEdgePeak > frontRightEdgePeak + 0.02 || flOuter + 0.08 < frOuter
              ? 0.10
              : 0.0;
        const cYaw = Math.cos(ryaw);
        const sYaw = Math.sin(ryaw);
        for (const dMark of [0.16, 0.24]) {
          this.navMazeMapper.markObstaclePoint(
            st.basePos[0] + cYaw * dMark - sYaw * sideY,
            st.basePos[1] + sYaw * dMark + cYaw * sideY,
            2.0
          );
        }
      }
      const rawHdg = ryaw + effectiveDeltaYaw;
      const curGoalX = st.basePos[0] + distToTarget * Math.cos(rawHdg);
      const curGoalY = st.basePos[1] + distToTarget * Math.sin(rawHdg);
      const nearFinalDirect = distToTarget < 0.32 && frontCenterPeak <= 0.125 && centerFwdDist > 0.25;
      const holeAhead =
        frontCenterPeak <= 0.125 &&
        centerFwdDist > 0.34 &&
        (Math.abs(effectiveDeltaYaw) < 0.65 || tof.clearCeil < 0.24 || (tof.clearLeft < 0.25 && tof.clearRight < 0.25));
      const descentCap = this.bamV2TestMode && !!this.descentBamV2Artifact ? -0.185 : -0.145;
      // Gövde zaten iniş eğimindeyken (pitch50 > 0.15) eğim projeksiyonu 9.5 cm basamağı -16 cm gibi gösterir;
      // descentLatchSec aktifken veya pitch50 ile inişteyken CLIFF AVOID geri vitesini tetikleme.
      const sheerDropThreshold = pitch50 > 0.12 ? Math.min(descentCap, -0.195) : descentCap;
      const isSheerCliff =
        (frontCliffLow < sheerDropThreshold || nearCliffLow < sheerDropThreshold) &&
        !isCrossableGap &&
        this.descentLatchSec <= 0.0 &&
        this.renderer.currentPresetId !== 'rubble_slope_descent';
      const rawBlockedDirect =
        (this.navMazeMapper.hasObstacleOnSegment(st.basePos[0], st.basePos[1], curGoalX, curGoalY, 2.0) ||
          (frontWallPeak > 0.135 && !holeAhead) ||
          isSheerCliff ||
          this.navStallEma > 0.40 ||
          this.navEscapePhase > 0.15) &&
        !nearFinalDirect;
      const highCostDirect =
        !isMazePreset &&
        !nearFinalDirect &&
        !onClimbableStep &&
        this.navMazeMapper.hasHighCostOnSegment(st.basePos[0], st.basePos[1], curGoalX, curGoalY, 1.15);
      const blockedDirect =
        (rawBlockedDirect &&
          !onClimbableStep &&
          !(!isMazePreset && centerFwdDist > 0.34 && frontCenterPeak <= 0.125 && !isSheerCliff)) ||
        highCostDirect;
      let planDeltaYaw = effectiveDeltaYaw;
      let planDist = distToTarget;
      this.navMazeSealed = false;
      if (blockedDirect || isMazePreset) {
        const sub = this.navMazeMapper.planSubgoal(st.basePos[0], st.basePos[1], curGoalX, curGoalY);
        this.navMazeSealed = sub.sealed;
        if (sub.sealed || blockedDirect) {
          const subHdg = Math.atan2(sub.subY - st.basePos[1], sub.subX - st.basePos[0]);
          const dYaw = Math.atan2(Math.sin(subHdg - ryaw), Math.cos(subHdg - ryaw));
          planDeltaYaw = dYaw;
          planDist = Math.hypot(sub.subX - st.basePos[0], sub.subY - st.basePos[1]);
        }
      } else {
        this.navMazeMapper.clearLastPath();
      }

      // 6 ayak gerçek fiziksel temasından (st.feetContact 50 Hz EMA) zemin desteği [L1, R1, L2, R2, L3, R3]
      // Sıfır oracle (getTerrainHeight yok): tripod salınımı (~0.5 duty) 1.8x ile normalize edilir.
      const sup = (i: number): number => Math.min(1.0, this.navFootContactEma[i] * 1.8);
      const leftContactFrac = (sup(0) + sup(2) + sup(4)) / 3.0;
      const rightContactFrac = (sup(1) + sup(3) + sup(5)) / 3.0;
      const frontContactFrac = (sup(0) + sup(1)) / 2.0;
      const rearContactFrac = (sup(4) + sup(5)) / 2.0;

      // 4-Kare Zamansal Bellek Güncellemesi (10 Hz kayan pencere)
      for (let i = 3; i > 0; i--) {
        this.navHistVx[i] = this.navHistVx[i - 1];
        this.navHistWz[i] = this.navHistWz[i - 1];
        this.navHistFrontZ[i] = this.navHistFrontZ[i - 1];
      }
      this.navHistVx[0] = vx_b;
      this.navHistWz[0] = wz_b;
      this.navHistFrontZ[0] = frontWallPeak;

      this.navPosHist.push({ x: st.basePos[0], y: st.basePos[1] });
      if (this.navPosHist.length > 25) {
        this.navPosHist.shift();
      }
      const netProg =
        this.navPosHist.length >= 25
          ? Math.hypot(st.basePos[0] - this.navPosHist[0].x, st.basePos[1] - this.navPosHist[0].y)
          : 1.0;
      const onClimbOrMantle =
        onClimbableStep ||
        isCrossableGap ||
        this.gapExitHoldSec > 0.0 ||
        (this.parkourTestMode && this.wallMantleLatchSec > 0.0) ||
        (this.bamV2TestMode && this.descentLatchSec > 0.0);
      const actualFootContacts = st.feetContact.reduce((acc, c) => acc + (c ? 1 : 0), 0);
      const highCenteredStall =
        this.simTime > 0.6 &&
        this.cmdVelX > 0.15 &&
        actualFootContacts <= 2 &&
        Math.abs(vx_b) < 0.06;
      const severeClimbStall =
        onClimbOrMantle &&
        this.simTime > 0.6 &&
        this.cmdVelX > 0.15 &&
        ((distToTarget > 0.30 && netProg < 0.08) || highCenteredStall);
      const stalledNow =
        ((!onClimbOrMantle &&
          this.simTime > 0.6 &&
          this.cmdVelX > 0.18 &&
          (Math.abs(vx_b) < 0.045 || (distToTarget > 0.30 && netProg < 0.08))) ||
          severeClimbStall)
          ? 1.0
          : 0.0;
      const deadEndNow = !onClimbOrMantle && frontCenterPeak > 0.135 && tof.clearLeft < 0.34 && tof.clearRight < 0.34;
      if (onClimbOrMantle && !severeClimbStall) {
        this.navStallEma = Math.max(0.0, this.navStallEma - 0.05);
        this.navEscapePhase = Math.max(0.0, this.navEscapePhase - 0.12);
      } else {
        this.navStallEma = 0.88 * this.navStallEma + 0.12 * stalledNow;
        // Only jump stall EMA on sustained 2.5s zero-progress (not single-tick contact dip)
        if (stalledNow > 0.5 && distToTarget > 0.30 && netProg < 0.08) {
          this.navStallEma = Math.max(this.navStallEma, 0.65);
          this.navPosHist.length = 0;
        }
        this.navEscapePhase = (this.navStallEma > 0.52 || deadEndNow)
          ? 1.0
          : Math.max(0.0, this.navEscapePhase - 0.12);
      }

      // 96D Gözlem Vektörü (train_upper_nav_rl.py ile 1-1 eşdeğer; obs[69] ToF tabanlıdır)
      const tofFrontClear = Math.min(
        Math.max(0.0, Math.min(1.0, 1.0 - Math.max(0.0, frontWallPeak - 0.11) * 3.5)),
        Math.max(0.0, Math.min(1.0, 1.0 - Math.max(0.0, -0.11 - frontCliffLow) * 3.5))
      );
      this.navObsBuf.set(this.navElevGridBuf, 0);
      this.navObsBuf[63] = Math.min(1.0, Math.max(0.02, tof.clearLeft));
      this.navObsBuf[64] = Math.min(1.0, Math.max(0.02, tof.clearRight));
      this.navObsBuf[65] = Math.min(1.0, Math.max(0.02, effectiveCeil));
      const minNavDist = blockedDirect && distToTarget > 0.45 ? 0.3 : 0.0;
      this.navObsBuf[66] = Math.min(1.0, Math.max(minNavDist, planDist) / 3.0);
      this.navObsBuf[67] = Math.sin(planDeltaYaw);
      this.navObsBuf[68] = Math.cos(planDeltaYaw);
      this.navObsBuf[69] = tofFrontClear;
      this.navObsBuf[70] = rollRad;
      this.navObsBuf[71] = pitchRad;
      this.navObsBuf[72] = leftContactFrac;
      this.navObsBuf[73] = rightContactFrac;
      this.navObsBuf[74] = frontContactFrac;
      this.navObsBuf[75] = rearContactFrac;
      this.navObsBuf[76] = vx_b;
      this.navObsBuf[77] = vy_b;
      this.navObsBuf[78] = wz_b;
      this.navObsBuf[79] = this.cmdVelX;
      this.navObsBuf[80] = this.cmdVelY;
      this.navObsBuf[81] = this.cmdYaw;
      this.navObsBuf.set(this.navHistVx, 82);
      this.navObsBuf.set(this.navHistWz, 86);
      this.navObsBuf.set(this.navHistFrontZ, 90);
      this.navObsBuf[94] = this.navStallEma;
      this.navObsBuf[95] = this.navEscapePhase;

      // Sensor-grounded 90D GRU Upper Brain (opt-in via 'U' key; real st.feetContact, ZERO if/else override shield)
      if (this.navGruTestMode && this.isNavGruValid) {
        this.navGruVxErrEma = 0.75 * this.navGruVxErrEma + 0.25 * Math.abs(this.cmdVelX - vx_b);
        this.navGruObsBuf.set(this.navElevGridBuf, 0);
        this.navGruObsBuf[63] = Math.min(1.0, Math.max(0.02, tof.clearLeft));
        this.navGruObsBuf[64] = Math.min(1.0, Math.max(0.02, tof.clearRight));
        this.navGruObsBuf[65] = Math.min(1.0, Math.max(0.02, effectiveCeil));
        this.navGruObsBuf[66] = Math.min(1.0, Math.max(0.0, planDist) / 3.0);
        this.navGruObsBuf[67] = Math.sin(planDeltaYaw);
        this.navGruObsBuf[68] = Math.cos(planDeltaYaw);
        for (let fi = 0; fi < 6; fi++) {
          this.navGruObsBuf[69 + fi] = st.feetContact[fi] ? 1.0 : 0.0;
        }
        this.navGruObsBuf[75] = rollRad;
        this.navGruObsBuf[76] = pitchRad;
        this.navGruObsBuf[77] = st.baseAngVel[0] * 0.25;
        this.navGruObsBuf[78] = st.baseAngVel[1] * 0.25;
        this.navGruObsBuf[79] = st.baseAngVel[2] * 0.25;
        this.navGruObsBuf[80] = st.baseLinVel[2];
        this.navGruObsBuf[81] = vx_b;
        this.navGruObsBuf[82] = vy_b;
        this.navGruObsBuf[83] = wz_b;
        this.navGruObsBuf[84] = this.cmdVelX;
        this.navGruObsBuf[85] = this.cmdVelY;
        this.navGruObsBuf[86] = this.cmdYaw;
        this.navGruObsBuf[87] = this.navGruVxErrEma;
        this.navGruObsBuf[88] = Math.min(1.5, Math.max(0.0, netProg));
        this.navGruObsBuf[89] = actualFootContacts / 6.0;

        const { action: gAct } = this.navGruPolicy.act(this.navGruObsBuf);
        const clip1 = (v: number) => Math.max(-1.0, Math.min(1.0, v));
        if (distToTarget <= 0.14) {
          this.navTargetVx = 0.0;
          this.navTargetVy = 0.0;
          this.navTargetWz = 0.0;
          this.navTargetBodyH = 0.0;
          this.navTargetAlphaL = 0.0;
          this.navTargetAlphaR = 0.0;
          this.navModeLabel = 'GRU-NAV: GOAL REACHED';
        } else {
          this.navTargetVx = 0.10 + 0.35 * clip1(gAct[0]);
          this.navTargetVy = 0.25 * clip1(gAct[1]);
          this.navTargetWz = 0.90 * clip1(gAct[2]);
          this.navTargetBodyH = -0.020 * (clip1(gAct[3]) + 1.0);
          this.navTargetAlphaL = 0.50 * (clip1(gAct[4]) + 1.0);
          this.navTargetAlphaR = 0.50 * (clip1(gAct[5]) + 1.0);
          this.navModeLabel = blockedDirect ? 'GRU-NAV: A* + BELIEF' : 'GRU-NAV: DIRECT BELIEF';
        }
        if (this.visionNavBadge) {
          this.visionNavBadge.innerText = this.navModeLabel;
          this.visionNavBadge.style.color = '#34d399';
        }
      } else {

      const activeNavRunner = (this.parkourTestMode && this.isNavTestPolicyValid) ? this.navTestPolicy : this.navPolicy;
      const { action } = activeNavRunner.act(this.navObsBuf);
      let tVx = Math.max(-0.25, Math.min(0.40, 0.12 + 0.28 * Math.max(-1.0, Math.min(1.0, action[0]))));
      let tVy = 0.22 * Math.max(-1.0, Math.min(1.0, action[1]));
      let tWz = 0.85 * Math.max(-1.0, Math.min(1.0, action[2]));
      let tBodyH = -0.020 * (Math.max(-1.0, Math.min(1.0, action[3])) + 1.0);
      let tAlphaL = 0.50 * (Math.max(-1.0, Math.min(1.0, action[4])) + 1.0);
      let tAlphaR = 0.50 * (Math.max(-1.0, Math.min(1.0, action[5])) + 1.0);

      const nnBodyH = tBodyH;
      const nnAlphaL = tAlphaL;
      const nnAlphaR = tAlphaR;

      // Deterministik Güvenlik Kalkanı (Son Çare Sınırları & Mod Etiketi)
      let label = this.navMazeSealed
        ? 'RL-NAV: NO EXIT // PATROL'
        : visualNav.thermalDetected
          ? 'RL-NAV: IR LOCK'
          : blockedDirect
            ? 'RL-NAV: A* ESCAPE'
            : 'RL-NAV: CRUISE';
      const inCorridor = tof.clearLeft < 0.25 && tof.clearRight < 0.25;
      const underLowCeil = this.parkourTestMode ? effectiveCeil < 0.19 : effectiveCeil < 0.21;
      const betweenWalls = inCorridor || (tof.clearLeft + tof.clearRight) < 0.55;
      const openSides = tof.clearLeft > 0.30 && tof.clearRight > 0.30;
      if (underLowCeil) {
        this.ceilExitLatchSec = 1.15;
      } else {
        this.ceilExitLatchSec = Math.max(0.0, this.ceilExitLatchSec - (betweenWalls ? 0.10 : 0.25));
      }
      const narrowSideTrigger = this.parkourTestMode
        ? ((tof.clearLeft + tof.clearRight < 0.35) && effectiveCeil >= 0.21)
        : (inCorridor || (tof.clearLeft < 0.26 && tof.clearRight < 0.26));
      if (narrowSideTrigger) {
        this.corridorExitLatchSec = 0.90;
      } else {
        this.corridorExitLatchSec = Math.max(0.0, this.corridorExitLatchSec - (openSides ? 0.25 : 0.10));
      }
      const ceilLatched = this.ceilExitLatchSec > 0.0;
      const corridorLatched = this.corridorExitLatchSec > 0.0;
      const wallMantleMinZ = this.bamV2TestMode ? 0.068 : 0.050;
      const allowWallMantlePreset = !this.bamV2TestMode || this.renderer.currentPresetId !== 'mini_spider_gauntlet';
      const parkourWallMantle =
        this.parkourTestMode &&
        allowWallMantlePreset &&
        !isMazePreset &&
        !isCrossableGap &&
        hasClimbHeadroom &&
        tof.clearLeft > 0.22 &&
        tof.clearRight > 0.22 &&
        !corridorLatched &&
        !ceilLatched &&
        this.lastTacticalPerception.frontStepMaxZ >= wallMantleMinZ &&
        this.lastTacticalPerception.frontStepMaxZ <= 0.125;
      if (parkourWallMantle) {
        this.wallMantleLatchSec = this.bamV2TestMode ? 1.2 : 2.0;
      } else if (isCrossableGap && this.bamV2TestMode) {
        this.wallMantleLatchSec = 0.0;
      } else {
        this.wallMantleLatchSec = Math.max(0.0, this.wallMantleLatchSec - (this.bamV2TestMode ? 0.20 : 0.10));
      }
      const wantWallMode = this.parkourTestMode && (parkourWallMantle || this.wallMantleLatchSec > 0.0) && hasClimbHeadroom;
      const parkourDescent =
        this.bamV2TestMode &&
        !!this.descentBamV2Artifact &&
        !isMazePreset &&
        !wantWallMode &&
        !corridorLatched &&
        !ceilLatched &&
        !isCrossableGap &&
        !isSheerCliff &&
        this.gapExitHoldSec <= 0.0 &&
        st.basePos[2] > 0.088 &&
        ((frontCliffLow < -0.035 && frontWallPeak <= 0.125) ||
          nearCliffLow < -0.030 ||
          this.renderer.currentPresetId === 'rubble_slope_descent');
      if (isSheerCliff) {
        this.descentLatchSec = 0.0;
      } else if (parkourDescent) {
        this.descentLatchSec = 1.8;
      } else {
        this.descentLatchSec = Math.max(0.0, this.descentLatchSec - 0.10);
      }
      const wantDescentMode =
        this.bamV2TestMode &&
        !!this.descentBamV2Artifact &&
        !wantWallMode &&
        !corridorLatched &&
        !ceilLatched &&
        !isSheerCliff &&
        (parkourDescent || this.descentLatchSec > 0.0);
      const isClimbStep =
        (hasClimbHeadroom && effFrontCenterPeak >= 0.030 && effFrontCenterPeak <= 0.125) || parkourWallMantle;
      const isTallWall =
        !parkourWallMantle &&
        (effFrontCenterPeak > 0.135 ||
          (effFrontWallPeak > 0.135 && !holeAhead && !inCorridor && !corridorLatched && !ceilLatched && effectiveCeil >= 0.24));
      const isDeepCliff = isSheerCliff;
      const rightOverhang = rightEdgeMean < -0.045 || rightContactFrac < 0.55;
      const leftOverhang = leftEdgeMean < -0.045 || leftContactFrac < 0.55;
      const narrowMouth =
        centerFwdDist > 0.36 &&
        frontCenterPeak < 0.022 &&
        !onClimbableStep &&
        ((flRay < 0.62 && frRay < 0.62) ||
          ((frontLeftEdgePeak > 0.065 || frontRightEdgePeak > 0.065) && flOuter < 0.72 && frOuter < 0.72) ||
          (frontLeftEdgePeak > 0.065 && frontRightEdgePeak > 0.065) ||
          (tof.clearLeft < 0.32 && tof.clearRight < 0.32));
      const isHolePass =
        effectiveCeil < 0.24 ||
        inCorridor ||
        ceilLatched ||
        corridorLatched ||
        (holeAhead && narrowMouth);

      if (inCorridor || effectiveCeil < 0.24 || ceilLatched || corridorLatched) {
        label = 'RL-NAV: SQUEEZE';
      } else if (wantDescentMode) {
        const absErrD = Math.abs(planDeltaYaw);
        tVx = absErrD > 0.42 ? 0.14 : 0.28;
        tVy = 0.0;
        tWz = Math.max(-1.00, Math.min(1.00, 2.40 * planDeltaYaw));
        label = 'BAM v2: SLOPE DESCENT';
      } else if (isCrossableGap) {
        tVx = Math.max(tVx, 0.36);
        label = 'RL-NAV: GAP CROSS';
      } else if ((leftOverhang !== rightOverhang) && frontWallPeak <= 0.125 && st.basePos[2] > 0.095) {
        if (rightOverhang && tVy < 0.10) tVy = 0.16;
        if (leftOverhang && tVy > -0.10) tVy = -0.16;
        label = 'RL-NAV: EDGE REC';
      } else if (wantWallMode) {
        const absErrW = Math.abs(planDeltaYaw);
        const wallSquareWz = Math.max(-0.45, Math.min(0.45, (frontLeftEdgePeak - frontRightEdgePeak) * 4.0));
        tVx = absErrW > 0.35 ? 0.14 : 0.31;
        tVy = 0.0;
        tWz = Math.max(-0.90, Math.min(0.90, 1.85 * planDeltaYaw + wallSquareWz));
        label = 'PARKOUR: WALL MANTLE';
      } else if (isClimbStep) {
        if (tVx < 0.34 && Math.abs(planDeltaYaw) < 0.7) tVx = Math.max(tVx, 0.38);
        label = 'RL-NAV: STEP CLIMB';
      }

      const pickTurnSide = (fallbackLeftBias: boolean): number => {
        if (Math.abs(planDeltaYaw) > 0.35 && Math.abs(planDeltaYaw) < 2.2) {
          return planDeltaYaw > 0.0 ? 1.0 : -1.0;
        }
        if (Math.abs(tof.clearLeft - tof.clearRight) > 0.06) {
          return tof.clearLeft > tof.clearRight ? 1.0 : -1.0;
        }
        if (fallbackLeftBias) {
          return frontLeftPeak + 0.03 < frontRightPeak ? 1.0 : -1.0;
        }
        return planDeltaYaw >= 0.0 ? 1.0 : -1.0;
      };

      const hardStallEscape = this.navStallEma > 0.62 || this.navEscapePhase > 0.45;
      if ((wantWallMode || wantDescentMode || isCrossableGap) && !hardStallEscape) {
        // Preserve clean wall-mantle / steep slope descent / gap-cross alignment & forward push; do not let generic detour/edge-strafe overwrite it
      } else if (deadEndNow || this.navStallEma > 0.58 || this.navEscapePhase > 0.28) {
        if (hardStallEscape) {
          this.wallMantleLatchSec = 0.0;
        }
        if (this.navLatchedTurn === 0.0) {
          if (frontRightEdgePeak > frontLeftEdgePeak + 0.02 || frOuter + 0.08 < flOuter) {
            this.navLatchedTurn = 1.0;
          } else if (frontLeftEdgePeak > frontRightEdgePeak + 0.02 || flOuter + 0.08 < frOuter) {
            this.navLatchedTurn = -1.0;
          } else {
            this.navLatchedTurn = pickTurnSide(false);
          }
        }
        let unjamVy = 0.0;
        if (!inCorridor && !(tof.clearLeft < 0.32 && tof.clearRight < 0.32)) {
          if (frontRightEdgePeak > frontLeftEdgePeak + 0.02 || frOuter + 0.08 < flOuter) {
            unjamVy = 0.20;
          } else if (frontLeftEdgePeak > frontRightEdgePeak + 0.02 || flOuter + 0.08 < frOuter) {
            unjamVy = -0.20;
          } else {
            // Crab-walk toward the clearer side when high-centered or snagged
            unjamVy = tof.clearLeft >= tof.clearRight ? 0.20 : -0.20;
          }
        }
        tVx = -0.30;
        tVy = unjamVy;
        tWz = 1.45 * this.navLatchedTurn;
        label = 'RL-NAV: CRAB UNJAM';
      } else if (isDeepCliff) {
        const cliffTurn =
          Math.abs(planDeltaYaw) > 0.35 && Math.abs(planDeltaYaw) <= 2.35
            ? (planDeltaYaw >= 0.0 ? 1.35 : -1.35)
            : (tof.clearLeft >= tof.clearRight ? 1.35 : -1.35);
        tVx = nearCliffLow < -0.145 ? -0.22 : -0.14;
        tVy = 0.0;
        tWz = cliffTurn;
        label = 'RL-NAV: CLIFF AVOID';
      } else if (isTallWall) {
        if (Math.abs(planDeltaYaw) > 0.38 && Math.abs(planDeltaYaw) <= 2.05) {
          let wallTurn = planDeltaYaw >= 0.0 ? 1.0 : -1.0;
          if (wallTurn > 0 && tof.clearLeft < 0.16 && tof.clearRight > tof.clearLeft + 0.08) {
            wallTurn = -1.0;
          } else if (wallTurn < 0 && tof.clearRight < 0.16 && tof.clearLeft > tof.clearRight + 0.08) {
            wallTurn = 1.0;
          }
          this.navLatchedTurn = wallTurn;
        } else if (this.navLatchedTurn === 0.0) {
          this.navLatchedTurn = pickTurnSide(true);
        }
        tVx = nearWallPeak > 0.135 ? -0.30 : -0.15;
        tVy = 0.0;
        tWz = 1.45 * this.navLatchedTurn;
        label = 'RL-NAV: WALL DETOUR';
      } else {
        const absErr = Math.abs(planDeltaYaw);
        if (absErr <= 2.05) {
          this.navLatchedTurn = 0.0;
        }
        const canCrispPivot = !inCorridor && tof.clearCeil >= 0.24 && !(isClimbStep && absErr < 0.50);
        if (isHolePass) {
          label = 'RL-NAV: SQUEEZE';
          this.navLatchedTurn = 0.0;
          tVy = 0.0;
          if (tof.clearLeft < 0.32 && tof.clearRight < 0.32) {
            tVy = Math.max(-0.14, Math.min(0.14, (tof.clearLeft - tof.clearRight) * 1.10));
          } else if (
            absErr < 0.35 &&
            (frontLeftEdgePeak > 0.065 || frontRightEdgePeak > 0.065) &&
            !(frontLeftEdgePeak > 0.065 && frontRightEdgePeak > 0.065)
          ) {
            tVy = frontLeftEdgePeak > 0.065 ? -0.14 : 0.14;
          } else if (absErr < 0.35 && Math.min(flOuter, frOuter) < 0.46 && Math.abs(flOuter - frOuter) > 0.14) {
            tVy = Math.max(-0.14, Math.min(0.14, (flOuter - frOuter) * 0.45));
          } else if (absErr < 0.35 && narrowMouth && (flRay < 0.70 || frRay < 0.70)) {
            tVy = Math.max(-0.12, Math.min(0.12, (flRay - frRay) * 0.40));
          } else if (tof.clearLeft < 0.16) {
            tVy = -0.10;
          } else if (tof.clearRight < 0.16) {
            tVy = 0.10;
          }
          let sideSteer = 0.0;
          if (tof.clearLeft < 0.32 && tof.clearRight < 0.32) {
            sideSteer += Math.max(-0.45, Math.min(0.45, (tof.clearLeft - tof.clearRight) * 2.2));
          } else if (absErr < 0.35 && Math.min(flOuter, frOuter) < 0.46 && Math.abs(flOuter - frOuter) > 0.14) {
            sideSteer += Math.max(-0.32, Math.min(0.32, (flOuter - frOuter) * 0.60));
          }
          if (absErr > 0.65 && !inCorridor) {
            tVx = 0.0;
            tVy = 0.0;
            tWz = 1.45 * (planDeltaYaw >= 0.0 ? 1.0 : -1.0);
          } else {
            tWz = Math.max(-1.35, Math.min(1.35, 3.60 * planDeltaYaw + sideSteer));
            tVx = Math.max(0.24, Math.min(0.36, distToTarget > 0.35 ? tVx : Math.max(0.16, distToTarget * 0.72)));
          }
          if (
            tof.clearLeft < 0.32 ||
            tof.clearRight < 0.32 ||
            frontLeftEdgePeak > 0.09 ||
            frontRightEdgePeak > 0.09 ||
            (flRay < 0.55 && frRay < 0.55) ||
            tof.clearCeil < 0.24
          ) {
            tAlphaL = 1.0;
            tAlphaR = 1.0;
          }
        } else if (distToTarget < 0.65 && !blockedDirect) {
          label = 'RL-NAV: EXACT DOCK';
          if (absErr > 0.55) {
            tVx = 0.0;
            tWz = 1.45 * (planDeltaYaw >= 0.0 ? 1.0 : -1.0);
          } else {
            tWz = Math.max(-1.45, Math.min(1.45, 2.60 * planDeltaYaw));
            const speedCap =
              Math.min(0.46, Math.max(0.16, distToTarget * 0.85)) * Math.max(0.18, Math.cos(absErr * 1.4));
            tVx = Math.max(Math.min(tVx, speedCap), frontCenterPeak <= 0.125 ? speedCap * 0.85 : 0.0);
          }
        } else if (absErr > 0.85 && !inCorridor) {
          if (this.navLatchedTurn === 0.0) {
            if (absErr > 2.25 && Math.abs(tof.clearLeft - tof.clearRight) > 0.06) {
              this.navLatchedTurn = tof.clearLeft > tof.clearRight ? 1.0 : -1.0;
            } else {
              this.navLatchedTurn = planDeltaYaw >= 0.0 ? 1.0 : -1.0;
            }
          }
          let turnDir = absErr > 2.1
            ? this.navLatchedTurn
            : (planDeltaYaw >= 0.0 ? 1.0 : -1.0);
          if (turnDir > 0 && tof.clearLeft < 0.17 && tof.clearRight > tof.clearLeft + 0.08) {
            turnDir = -1.0;
          } else if (turnDir < 0 && tof.clearRight < 0.17 && tof.clearLeft > tof.clearRight + 0.08) {
            turnDir = 1.0;
          }
          tVx = 0.0;
          tVy = tof.clearLeft < 0.18 ? -0.15 : (tof.clearRight < 0.18 ? 0.15 : 0.0);
          tWz = 1.55 * turnDir;
        } else if (canCrispPivot && (absErr > 0.16 || (absErr > 0.07 && tWz * planDeltaYaw < 0.0))) {
          const desiredWz = Math.sign(planDeltaYaw) * Math.min(1.35, 2.00 * absErr);
          tVx = Math.min(tVx, 0.38 * Math.max(0.08, Math.cos(absErr * 1.25)));
          if (planDeltaYaw >= 0.0) {
            tWz = Math.max(tWz, desiredWz);
          } else {
            tWz = Math.min(tWz, desiredWz);
          }
        } else if (blockedDirect && absErr > 0.38) {
          tVx = Math.min(tVx, 0.24);
          tWz = Math.sign(planDeltaYaw) * Math.max(Math.abs(tWz), 1.10);
        } else if (blockedDirect && tof.clearLeft < 0.20 && tof.clearRight > 0.28) {
          tVy = -0.15;
        } else if (blockedDirect && tof.clearRight < 0.20 && tof.clearLeft > 0.28) {
          tVy = 0.15;
        }
        if (absErr < 0.50 && !onClimbableStep && !isCrossableGap && !isHolePass && !(tof.clearLeft < 0.32 && tof.clearRight < 0.32)) {
          const minFrontCone = Math.min(flRay, centerFwdDist, frRay);
          if (minFrontCone < 0.42 && !isClimbStep) {
            // Proaktif ToF frenleme & yön değiştirme (duvara çarpmadan önce yavaşla ve açığa dön)
            const brakeScale = Math.max(0.28, (minFrontCone - 0.14) / 0.28);
            tVx = Math.min(tVx, 0.36 * brakeScale);
            const leftOpen = flRay + flOuter * 0.5 + tof.clearLeft * 0.3;
            const rightOpen = frRay + frOuter * 0.5 + tof.clearRight * 0.3;
            const avoidDir = Math.abs(leftOpen - rightOpen) > 0.08
              ? (leftOpen > rightOpen ? 1.0 : -1.0)
              : (planDeltaYaw >= 0.0 ? 1.0 : -1.0);
            tWz += avoidDir * Math.min(0.85, (0.42 - minFrontCone) * 2.6);
            tVy = Math.max(-0.18, Math.min(0.18, tVy + avoidDir * 0.10));
          }
          if ((frontRightEdgePeak > 0.065 && frontLeftEdgePeak <= 0.04) || (frOuter < 0.38 && flOuter > 0.55)) {
            tVy = Math.max(tVy, 0.16);
            tWz = Math.max(tWz, 0.20);
          } else if ((frontLeftEdgePeak > 0.065 && frontRightEdgePeak <= 0.04) || (flOuter < 0.38 && frOuter > 0.55)) {
            tVy = Math.min(tVy, -0.16);
            tWz = Math.min(tWz, -0.20);
          }
        }
      }

      const ceilSq = Math.max(ceilLatched ? 0.85 : 0.0, Math.min(1.0, (0.185 - effectiveCeil) / 0.065));
      const leftWallDist = Math.min(tof.clearLeft, flOuter < 0.38 ? flOuter * 0.65 : 1.0);
      const rightWallDist = Math.min(tof.clearRight, frOuter < 0.38 ? frOuter * 0.65 : 1.0);
      const leftSq = Math.max(corridorLatched ? 0.85 : 0.0, Math.min(1.0, (0.25 - leftWallDist) / 0.10));
      const rightSq = Math.max(corridorLatched ? 0.85 : 0.0, Math.min(1.0, (0.25 - rightWallDist) / 0.10));
      if (this.parkourTestMode) {
        const tightSlitByWidth =
          (tof.clearLeft + tof.clearRight) < 0.35 ||
          corridorLatched ||
          (isHolePass &&
            effectiveCeil >= 0.21 &&
            flRay < 0.50 &&
            frRay < 0.50 &&
            (tof.clearLeft + tof.clearRight) < 0.44 &&
            Math.min(flOuter, frOuter) < 0.24);
        const wantNarrowSlit = tightSlitByWidth && !ceilLatched;
        const wantLowWide =
          (effectiveCeil < 0.175 || (ceilLatched && this.parkourActiveMode === 'LOW_WIDE_CRAWL')) &&
          (tof.clearLeft + tof.clearRight) >= 0.44;

        if (wantWallMode) {
          this.parkourActiveMode = 'WALL_MANTLE';
          tAlphaL = 0.0;
          tAlphaR = 0.0;
          tBodyH = 0.06;
        } else if (wantDescentMode) {
          this.parkourActiveMode = 'DESCENT_DROP';
          tAlphaL = 0.0;
          tAlphaR = 0.0;
          tBodyH = 0.0;
        } else if (wantNarrowSlit) {
          this.parkourActiveMode = 'NARROW_SLIT';
          tAlphaL = 1.0;
          tAlphaR = 1.0;
          tBodyH = 0.0;
        } else if (wantLowWide) {
          this.parkourActiveMode = 'LOW_WIDE_CRAWL';
          tAlphaL = 0.0;
          tAlphaR = 0.0;
          const netCeil = Math.max(0.0, effectiveCeil - 0.097);
          tBodyH = netCeil < 0.025 ? -0.040 : -0.022;
        } else {
          this.parkourActiveMode = 'NORMAL';
          if (onClimbableStep && !ceilLatched && !corridorLatched && tof.clearLeft > 0.23 && tof.clearRight > 0.23 && tof.clearCeil > 0.19) {
            tAlphaL = 0.0;
            tAlphaR = 0.0;
            tBodyH = 0.05;
          } else {
            tAlphaL = Math.max(leftSq, ceilSq * 0.65, inCorridor || corridorLatched ? 0.85 : 0.0, this.wspLabMode !== 'off' ? nnAlphaL : 0.0);
            tAlphaR = Math.max(rightSq, ceilSq * 0.65, inCorridor || corridorLatched ? 0.85 : 0.0, this.wspLabMode !== 'off' ? nnAlphaR : 0.0);
            const heurBodyH = Math.max(-0.040, -0.026 * ceilSq - 0.010 * Math.max(tAlphaL, tAlphaR));
            tBodyH = this.wspLabMode !== 'off' ? Math.min(heurBodyH, nnBodyH) : heurBodyH;
          }
        }
      } else if (onClimbableStep && !ceilLatched && !corridorLatched && tof.clearLeft > 0.23 && tof.clearRight > 0.23 && tof.clearCeil > 0.19) {
        this.parkourActiveMode = 'NORMAL';
        tAlphaL = 0.0;
        tAlphaR = 0.0;
        tBodyH = 0.05;
      } else {
        this.parkourActiveMode = 'NORMAL';
        tAlphaL = Math.max(leftSq, ceilSq * 0.70, inCorridor || corridorLatched ? 0.85 : 0.0);
        tAlphaR = Math.max(rightSq, ceilSq * 0.70, inCorridor || corridorLatched ? 0.85 : 0.0);
        tBodyH = -0.022 * ceilSq - 0.010 * Math.max(tAlphaL, tAlphaR);
      }

      this.navTargetVx = tVx;
      this.navTargetVy = tVy;
      this.navTargetWz = tWz;
      this.navTargetBodyH = tBodyH;
      this.navTargetAlphaL = tAlphaL;
      this.navTargetAlphaR = tAlphaR;
      this.navModeLabel = label;

      if (this.visionNavBadge) {
        if (
          label === 'RL-NAV: WALL DETOUR' ||
          label === 'RL-NAV: CLIFF AVOID' ||
          label === 'RL-NAV: UNJAM REV' ||
          label === 'RL-NAV: NO EXIT // PATROL'
        ) {
          this.visionNavBadge.innerText = label;
          this.visionNavBadge.style.color = '#fbbf24';
        } else if (
          label === 'PARKOUR: WALL MANTLE' ||
          label === 'RL-NAV: EDGE REC' ||
          label === 'RL-NAV: STEP CLIMB' ||
          label === 'RL-NAV: GAP CROSS' ||
          label === 'RL-NAV: SQUEEZE' ||
          label === 'RL-NAV: A* ESCAPE'
        ) {
          this.visionNavBadge.innerText = label;
          this.visionNavBadge.style.color = '#34d399';
        } else if (visualNav.thermalDetected) {
          this.visionNavBadge.innerText = `IR LOCK ${visualNav.thermalDistM.toFixed(1)}m`;
          this.visionNavBadge.style.color = '#fb7185';
        } else {
          this.visionNavBadge.innerText = label;
          this.visionNavBadge.style.color = '#38bdf8';
        }
      }
      }
    }

    // 50 Hz Pürüzsüz Komut Harmanlama (yatay dönüş çevikliği korunurken postür geçişi yumuşatılır)
    const k = 0.28;
    const kYaw = 0.62;
    const kPosture = 0.09;
    this.cmdVelX += k * (this.navTargetVx - this.cmdVelX);
    this.cmdVelY += k * (this.navTargetVy - this.cmdVelY);
    this.cmdYaw += kYaw * (this.navTargetWz - this.cmdYaw);
    this.cmdBodyH += kPosture * (this.navTargetBodyH - this.cmdBodyH);
    this.cmdAlphaL += kPosture * (this.navTargetAlphaL - this.cmdAlphaL);
    this.cmdAlphaR += kPosture * (this.navTargetAlphaR - this.cmdAlphaR);
  }

  /**
   * [TEST: PARKOUR] modu aktifken 50 Hz Alt Beyin uzman ağlarını seçer;
   * kapalıyken 100% orijinal üretim politikalarını döndürür.
   */
  private resolveActiveLowerPolicy(): {
    runner: JsonMlpPolicyRunner;
    artifact: PolicyArtifact | undefined;
    slot: string;
  } {
    const baseArtifact = this.skillPolicies.get(this.currentSkill);
    if (this.benchmarkActive) {
      this.physics.bamV2Mode = false;
      return { runner: this.policy, artifact: baseArtifact, slot: this.currentSkill };
    }
    this.physics.bamV2Mode = this.bamV2TestMode;
    if (this.useUnifiedBamV3 && this.bamV2TestMode && this.unifiedBamV3Artifact) {
      if ((this.currentSkill === 'righting' || this.lastTacticalPerception.isInverted) && this.rightingBamV2Artifact) {
        return { runner: this.rightingBamV2Policy, artifact: this.rightingBamV2Artifact, slot: 'righting' };
      }
      return { runner: this.unifiedBamV3Policy, artifact: this.unifiedBamV3Artifact, slot: 'unified_bamv3' };
    }
    if (this.parkourTestMode && this.currentSkill === 'walk') {
      if (this.parkourActiveMode === 'DESCENT_DROP' && this.bamV2TestMode && this.descentBamV2Artifact) {
        return { runner: this.descentBamV2Policy, artifact: this.descentBamV2Artifact, slot: 'descent_test' };
      }
      if (this.parkourActiveMode === 'WALL_MANTLE') {
        if (this.bamV2TestMode && this.wallclimbBamV2Artifact) {
          return { runner: this.wallclimbBamV2Policy, artifact: this.wallclimbBamV2Artifact, slot: 'wallclimb_test' };
        }
        if (this.wallclimbTestArtifact) {
          return { runner: this.wallclimbTestPolicy, artifact: this.wallclimbTestArtifact, slot: 'wallclimb_test' };
        }
      }
      if (this.parkourActiveMode === 'NARROW_SLIT' || this.parkourActiveMode === 'LOW_WIDE_CRAWL') {
        if (this.bamV2TestMode && this.squeezeBamV2Artifact) {
          return { runner: this.squeezeBamV2Policy, artifact: this.squeezeBamV2Artifact, slot: 'squeeze_test' };
        }
        if (this.squeezeTestArtifact) {
          return { runner: this.squeezeTestPolicy, artifact: this.squeezeTestArtifact, slot: 'squeeze_test' };
        }
      }
    }
    if (this.bamV2TestMode && this.currentSkill === 'righting' && this.rightingBamV2Artifact) {
      return { runner: this.rightingBamV2Policy, artifact: this.rightingBamV2Artifact, slot: 'righting' };
    }
    if (this.bamV2TestMode && this.walkBamV2Artifact && this.currentSkill !== 'righting') {
      return { runner: this.walkBamV2Policy, artifact: this.walkBamV2Artifact, slot: this.currentSkill };
    }
    return { runner: this.policy, artifact: baseArtifact, slot: this.currentSkill };
  }

  /**
   * Sözleşme-Öncelikli Dinamik Gözlem Vektörü (Microduck & Python ObsBuilder Standardı)
   * Doğrudan aktif politikanın obs_spec manifestine göre dinamik olarak üretilir.
   */
  private buildObservation(
    st: RobotPhysicsState,
    resolved?: { runner: JsonMlpPolicyRunner; artifact: PolicyArtifact | undefined; slot: string }
  ): Float32Array {
    const activeArtifact = resolved?.artifact ?? this.skillPolicies.get(this.currentSkill);
    const activeSlot = resolved?.slot ?? this.currentSkill;
    const numDof = this.physics.numDof;

    if (!activeArtifact || !activeArtifact.manifest.obs_spec) {
      const dim = 13 + 3 * numDof + 2;
      if (!this.policyObsBuf || this.policyObsBuf.length !== dim) {
        this.policyObsBuf = new Float32Array(dim);
      } else {
        this.policyObsBuf.fill(0);
      }
      return this.policyObsBuf;
    }

    const isUnifiedBamV3 =
      activeSlot === 'unified_bamv3' ||
      activeArtifact.manifest.obs_spec.some((t) => t.term === 'tof_clearances');
    const isRighting = this.currentSkill === 'righting';
    const isWalk = this.currentSkill === 'walk';
    const isWallTest = activeSlot === 'wallclimb_test';
    const isSqueezeTest = activeSlot === 'squeeze_test';
    const isDescentTest = activeSlot === 'descent_test';
    const autoStepClimb =
      !isUnifiedBamV3 &&
      isWalk &&
      !isSqueezeTest &&
      !isDescentTest &&
      Math.min(this.lastTof.clearCeil, this.lastTof.clearCeilAhead ?? this.lastTof.clearCeil) >= this.lastTacticalPerception.frontStepMaxZ + 0.145 &&
      this.lastTacticalPerception.frontStepMaxZ >= 0.018 &&
      this.lastTacticalPerception.frontStepMaxZ <= 0.125;
    const isClimb = !isUnifiedBamV3 && (this.currentSkill === 'climb' || autoStepClimb || isWallTest);

    // 2.5D ToF Algı Izgarası (Gerçek -15° Ön Konik Işın + Odometri Hafızası)
    const yaw = this.getYawFromQuat(st.baseQuat);
    const qwB = st.baseQuat[0], qxB = st.baseQuat[1], qyB = st.baseQuat[2], qzB = st.baseQuat[3];
    const rollB = Math.atan2(2 * (qwB * qxB + qyB * qzB), 1 - 2 * (qxB * qxB + qyB * qyB));
    const pitchB = Math.asin(Math.max(-1, Math.min(1, 2 * (qwB * qyB - qzB * qxB))));
    this.terrainCourse.updateFromFrontTofRays(
      st.basePos[0],
      st.basePos[1],
      st.basePos[2],
      yaw,
      pitchB,
      rollB,
      this.simTime,
      Math.max(0.0, this.terrainCourse.getTerrainHeight(st.basePos[0], st.basePos[1]))
    );
    const isBamV3Obs = activeArtifact.manifest.obs_spec.some(
      (t) => t.term === 'elevation_confidence' || t.term === 'joint_track_err_hist'
    );
    this.lastElevationGrid = this.terrainCourse.computeElevationGrid(
      st.basePos[0],
      st.basePos[1],
      st.basePos[2],
      yaw,
      this.lastElevationGrid,
      true,
      (isDescentTest || isBamV3Obs) ? -0.22 : -0.035,
      0.35,
      0.0,
      0.0,
      undefined,
      isBamV3Obs
    );

    const effectiveCeilObs = Math.min(this.lastTof.clearCeil, this.lastTof.clearCeilAhead ?? this.lastTof.clearCeil);
    this.tofClearancesBuf[0] = this.lastTof.clearLeft;
    this.tofClearancesBuf[1] = this.lastTof.clearRight;
    this.tofClearancesBuf[2] = effectiveCeilObs;

    const { alphaL: tofAlphaL, alphaR: tofAlphaR } =
      !isUnifiedBamV3 && isWalk && !autoStepClimb && !isWallTest && !isSqueezeTest && !isDescentTest
        ? ScriptedKinematicExpert.computeSqueezeAlphas(this.lastTacticalPerception)
        : { alphaL: 0.0, alphaR: 0.0 };
    const useUpperRl = !isUnifiedBamV3 && isWalk && this.isNavPolicyValid && !this.benchmarkActive && this.physics.numDof === 18;
    // Squeeze test uzmanı eğitim dağılımına tam kilitlenir (kararsız 0.35..0.65 ara katlama engellenir)
    const isLowWideMode = !isUnifiedBamV3 && isSqueezeTest && this.parkourActiveMode === 'LOW_WIDE_CRAWL';
    const alphaL = isUnifiedBamV3
      ? 0.0
      : (autoStepClimb || isWallTest || isLowWideMode || isDescentTest)
        ? 0.0
        : isSqueezeTest
          ? 1.0
          : (useUpperRl ? Math.max(tofAlphaL, this.cmdAlphaL) : tofAlphaL);
    const alphaR = isUnifiedBamV3
      ? 0.0
      : (autoStepClimb || isWallTest || isLowWideMode || isDescentTest)
        ? 0.0
        : isSqueezeTest
          ? 1.0
          : (useUpperRl ? Math.max(tofAlphaR, this.cmdAlphaR) : tofAlphaR);
    const bodyHeight = isUnifiedBamV3
      ? (this.currentSkill === 'prowl' ? -0.025 : this.currentSkill === 'threat' ? 0.025 : 0.0)
      : isWallTest || this.currentSkill === 'climb'
        ? 0.06
        : autoStepClimb
          ? (this.bamV2TestMode ? 0.015 : 0.06)
          : isDescentTest
            ? 0.0
            : isSqueezeTest
              ? (isLowWideMode ? -0.040 : 0.0)
              : isWalk
                ? (useUpperRl
                  ? Math.min(this.cmdBodyH, -0.04 * Math.max(alphaL, alphaR))
                  : -0.04 * Math.max(alphaL, alphaR))
                : 0.0;

    const squeezeLowRoof = isLowWideMode;

    const isAdaptivePhasePolicy =
      ((activeArtifact.manifest.action_spec?.dim ?? numDof) > numDof) ||
      activeArtifact.manifest.obs_spec.some(
        (t) => t.term === 'gait_phase' && t.real_sensor?.type === 'adaptive_phase_clock'
      );

    const ctx: WebObservationContext = {
      state: {
        baseAngVel: st.baseAngVel,
        baseQuat: st.baseQuat,
        jointPos: st.jointPos,
        jointVel: st.jointVel,
      },
      command: {
        linVelX: isRighting ? 0.05 : this.cmdVelX,
        linVelY: isRighting ? 0.0 : this.cmdVelY,
        angVelYaw: isRighting ? 0.0 : this.cmdYaw,
        bodyHeight,
        bodyPitch: isWalk ? alphaL : 0.0,
        bodyRoll: isWalk ? alphaR : 0.0,
        postureMode:
          this.currentSkill === 'prowl' || squeezeLowRoof
            ? 1.0
            : this.currentSkill === 'threat'
              ? 2.0
              : isRighting
                ? 3.0
                : isClimb
                  ? 4.0
                  : 0.0,
      },
      defaultPose: this.getActiveDefaultPose(),
      lastAction: this.lastAction,
      simTime: this.simTime,
      numDof: numDof,
      gaitPhaseRad: isAdaptivePhasePolicy ? this.gaitPhaseRad : undefined,
      lastPhaseWarp: isAdaptivePhasePolicy ? this.lastPhaseWarp : 0.0,
      jointTrackErrHist: this.jointTrackErrHist,
      tofClearances: this.tofClearancesBuf,
      elevationGrid: (() => {
        if (!isUnifiedBamV3 && (isSqueezeTest || isWallTest || isDescentTest || activeSlot === 'righting' || (!isWalk && activeArtifact !== this.walkBamV2Artifact))) return this.lastElevationGrid;
        // Tırmanılamaz dik koridor duvarlarını izole et; Unified BAM v3'te <=110 mm tırmanış duvarları 0.165 m eşiğiyle %100 korunur
        const wallMaskThr = isUnifiedBamV3 ? 0.165 : 0.14;
        for (let i = 0; i < 63; i++) {
          const v = this.lastElevationGrid[i];
          this.walkElevGridBuf[i] = v > wallMaskThr ? 0.0 : v;
        }
        return this.walkElevGridBuf;
      })(),
      elevationConfidence: (() => {
        if (!isUnifiedBamV3 && (isSqueezeTest || isWallTest || isDescentTest || activeSlot === 'righting' || (!isWalk && activeArtifact !== this.walkBamV2Artifact))) return this.terrainCourse.gridConfidence;
        const wallMaskThr = isUnifiedBamV3 ? 0.165 : 0.14;
        for (let i = 0; i < 63; i++) {
          const v = this.lastElevationGrid[i];
          this.walkElevConfBuf[i] = v > wallMaskThr ? 0.0 : this.terrainCourse.gridConfidence[i];
        }
        return this.walkElevConfBuf;
      })(),
    };

    this.policyObsBuf = buildObservationVector(
      activeArtifact.manifest.obs_spec,
      ctx,
      undefined,
      this.policyObsBuf ?? undefined
    );
    return this.policyObsBuf;
  }

  private getYawFromQuat(quat: Float64Array | number[]): number {
    const w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  }

  private getRollPitchFromQuat(quat: Float64Array | number[]): { rollDeg: number; pitchDeg: number } {
    const w = quat[0], x = quat[1], y = quat[2], z = quat[3];
    const sinr_cosp = 2 * (w * x + y * z);
    const cosr_cosp = 1 - 2 * (x * x + y * y);
    const roll = Math.atan2(sinr_cosp, cosr_cosp);

    const sinp = 2 * (w * y - z * x);
    const pitch = Math.abs(sinp) >= 1 ? Math.sign(sinp) * (Math.PI / 2) : Math.asin(sinp);

    return {
      rollDeg: (roll * 180) / Math.PI,
      pitchDeg: (pitch * 180) / Math.PI,
    };
  }

  /**
   * Staging Benchmark Test Parkuru Yönetimi
   */
  private startBenchmark(): void {
    this.benchmarkActive = true;
    this.benchmarkPhase = 1;
    this.benchmarkTimer = 0;
    this.benchmarkStageElapsed = 0;
    this.benchmarkResults = [false, false, false, false, false];
    if (this.btnBenchmarkStart) this.btnBenchmarkStart.style.display = 'none';
    if (this.btnBenchmarkStop) this.btnBenchmarkStop.style.display = 'block';

    for (let i = 0; i < 5; i++) {
      if (this.benchBadges[i]) {
        this.benchBadges[i].innerText = 'BEKLİYOR';
        this.benchBadges[i].style.color = '#94a3b8';
      }
      if (this.benchVals[i]) this.benchVals[i].innerText = '--';
      if (this.benchRows[i]) this.benchRows[i].style.borderLeftColor = '#64748b';
    }

    if (this.benchVerdictBox) {
      this.benchVerdictBox.innerText = 'Test Başlatıldı... Faz 1 Çalışıyor';
      this.benchVerdictBox.style.background = 'rgba(56, 189, 248, 0.1)';
      this.benchVerdictBox.style.borderColor = '#38bdf8';
      this.benchVerdictBox.style.color = '#38bdf8';
    }

    this.setupBenchmarkStage(1);
  }

  private stopBenchmark(): void {
    this.benchmarkActive = false;
    this.benchmarkPhase = 0;
    if (this.btnBenchmarkStart) this.btnBenchmarkStart.style.display = 'block';
    if (this.btnBenchmarkStop) this.btnBenchmarkStop.style.display = 'none';
    if (this.benchmarkPhaseText) this.benchmarkPhaseText.innerText = 'Durum: Test İptal Edildi';
    if (this.benchVerdictBox) {
      this.benchVerdictBox.innerText = 'Test Manuel Olarak Durduruldu';
      this.benchVerdictBox.style.background = 'rgba(239, 68, 68, 0.1)';
      this.benchVerdictBox.style.borderColor = '#ef4444';
      this.benchVerdictBox.style.color = '#f87171';
    }
    this.resetSimulation();
  }

  private setupBenchmarkStage(stage: number): void {
    this.benchmarkPhase = stage;
    this.benchmarkStageElapsed = 0;
    this.benchmarkMetrics = {
      vxSum: 0,
      vxCount: 0,
      wzSum: 0,
      wzCount: 0,
      maxRollDeg: 0,
      minZ: 99.0,
      initialX: 0,
      deltaX: 0,
      pushApplied: false,
    };

    // Her faz geçişinde birikmiş tork artıklarını sıfırla
    this.lastAction.fill(0);
    this.blendedAction.fill(0);
    this.invertedDuration = 0;
    this.uprightDuration = 0;

    if (stage === 1) {
      if (this.benchmarkPhaseText) this.benchmarkPhaseText.innerText = 'Faz 1/5: Doğrusal Hız Takibi';
      if (this.benchBadges[0]) {
        this.benchBadges[0].innerText = 'ÖLÇÜLÜYOR...';
        this.benchBadges[0].style.color = '#38bdf8';
      }
      if (this.benchRows[0]) this.benchRows[0].style.borderLeftColor = '#38bdf8';

      this.physics.teleport(0.0, 0.0, 0.085);
      const st = this.physics.getState();
      this.benchmarkMetrics.initialX = st.basePos[0];
      this.setSkill('walk');
      this.cmdVelX = 0.55;
      this.cmdVelY = 0.0;
      this.cmdYaw = 0.0;
    } else if (stage === 2) {
      if (this.benchmarkPhaseText) this.benchmarkPhaseText.innerText = 'Faz 2/5: Yerinde Dönüş / Sıfır Yarıçap';
      if (this.benchBadges[1]) {
        this.benchBadges[1].innerText = 'ÖLÇÜLÜYOR...';
        this.benchBadges[1].style.color = '#38bdf8';
      }
      if (this.benchRows[1]) this.benchRows[1].style.borderLeftColor = '#38bdf8';

      this.physics.teleport(0.3, 0.0, 0.085);
      this.setSkill('walk');
      this.cmdVelX = 0.0;
      this.cmdVelY = 0.0;
      this.cmdYaw = 0.65;
    } else if (stage === 3) {
      if (this.benchmarkPhaseText) this.benchmarkPhaseText.innerText = 'Faz 3/5: Yanal Darbe & Düşme Kurtarma';
      if (this.benchBadges[2]) {
        this.benchBadges[2].innerText = 'ÖLÇÜLÜYOR...';
        this.benchBadges[2].style.color = '#38bdf8';
      }
      if (this.benchRows[2]) this.benchRows[2].style.borderLeftColor = '#38bdf8';

      this.physics.teleport(0.6, 0.0, 0.085);
      this.setSkill('walk');
      this.cmdVelX = 0.40;
      this.cmdVelY = 0.0;
      this.cmdYaw = 0.0;
    } else if (stage === 4) {
      if (this.benchmarkPhaseText) this.benchmarkPhaseText.innerText = 'Faz 4/5: Enkaz Tırmanış & Klirens';
      if (this.benchBadges[3]) {
        this.benchBadges[3].innerText = 'ÖLÇÜLÜYOR...';
        this.benchBadges[3].style.color = '#38bdf8';
      }
      if (this.benchRows[3]) this.benchRows[3].style.borderLeftColor = '#38bdf8';

      this.physics.teleport(3.00, 0.0, 0.085);
      const st = this.physics.getState();
      this.benchmarkMetrics.initialX = st.basePos[0];
      this.setSkill('climb');
      this.cmdVelX = 0.40;
      this.cmdVelY = 0.0;
      this.cmdYaw = 0.0;
    } else if (stage === 5) {
      if (this.benchmarkPhaseText) this.benchmarkPhaseText.innerText = 'Faz 5/5: Ters Düşme & Öz-Doğrulma (180°)';
      if (this.benchBadges[4]) {
        this.benchBadges[4].innerText = 'ÖLÇÜLÜYOR...';
        this.benchBadges[4].style.color = '#38bdf8';
      }
      if (this.benchRows[4]) this.benchRows[4].style.borderLeftColor = '#38bdf8';

      // Robotu enkaz/zemin üzerinde tam sırtüstü (180° Roll -> quat = [0, 1, 0, 0]) bırak!
      this.physics.teleport(0.20, 0.0, 0.07, [0.0, 1.0, 0.0, 0.0]);
      this.setSkill('righting');
      this.cmdVelX = 0.0;
      this.cmdVelY = 0.0;
      this.cmdYaw = 0.0;
    }
  }

  private updateBenchmark(dt: number, state: RobotPhysicsState): void {
    if (!this.benchmarkActive) return;

    this.benchmarkTimer += dt;
    this.benchmarkStageElapsed += dt;
    if (this.benchmarkTimerLabel) {
      this.benchmarkTimerLabel.innerText = `${this.benchmarkTimer.toFixed(1)}s`;
    }

    const { rollDeg, pitchDeg } = this.getRollPitchFromQuat(state.baseQuat);
    const ryaw = this.getYawFromQuat(state.baseQuat);
    const vForward = state.baseLinVel[0] * Math.cos(ryaw) + state.baseLinVel[1] * Math.sin(ryaw);

    if (this.benchmarkPhase === 1) {
      this.cmdVelX = 0.55;
      this.cmdVelY = 0.0;
      this.cmdYaw = 0.0;

      if (this.benchmarkStageElapsed > 0.4) {
        this.benchmarkMetrics.vxSum += vForward;
        this.benchmarkMetrics.vxCount++;
      }
      const currentAvgVx =
        this.benchmarkMetrics.vxCount > 0
          ? this.benchmarkMetrics.vxSum / this.benchmarkMetrics.vxCount
          : vForward;
      if (this.benchVals[0]) this.benchVals[0].innerText = `${Math.max(0, currentAvgVx).toFixed(2)} m/s`;

      if (this.benchmarkStageElapsed >= 3.0) {
        const pass = currentAvgVx >= 0.30 && state.basePos[2] >= 0.052;
        this.benchmarkResults[0] = pass;
        if (this.benchBadges[0]) {
          this.benchBadges[0].innerText = pass ? '✅ GEÇTİ' : '❌ KALDI';
          this.benchBadges[0].style.color = pass ? '#22c55e' : '#ef4444';
        }
        if (this.benchRows[0]) this.benchRows[0].style.borderLeftColor = pass ? '#22c55e' : '#ef4444';
        if (this.benchVals[0]) this.benchVals[0].innerText = `${Math.max(0, currentAvgVx).toFixed(2)} m/s`;
        this.setupBenchmarkStage(2);
      }
    } else if (this.benchmarkPhase === 2) {
      this.cmdVelX = 0.0;
      this.cmdVelY = 0.0;
      this.cmdYaw = 0.65;

      if (this.benchmarkStageElapsed > 0.4) {
        this.benchmarkMetrics.wzSum += Math.abs(state.baseAngVel[2]);
        this.benchmarkMetrics.wzCount++;
      }
      const currentAvgWz =
        this.benchmarkMetrics.wzCount > 0
          ? this.benchmarkMetrics.wzSum / this.benchmarkMetrics.wzCount
          : Math.abs(state.baseAngVel[2]);
      if (this.benchVals[1]) this.benchVals[1].innerText = `${currentAvgWz.toFixed(2)} rad/s`;

      if (this.benchmarkStageElapsed >= 2.5) {
        const pass = currentAvgWz >= 0.20 && Math.abs(rollDeg) < 25 && Math.abs(pitchDeg) < 25;
        this.benchmarkResults[1] = pass;
        if (this.benchBadges[1]) {
          this.benchBadges[1].innerText = pass ? '✅ GEÇTİ' : '❌ KALDI';
          this.benchBadges[1].style.color = pass ? '#22c55e' : '#ef4444';
        }
        if (this.benchRows[1]) this.benchRows[1].style.borderLeftColor = pass ? '#22c55e' : '#ef4444';
        if (this.benchVals[1]) this.benchVals[1].innerText = `${currentAvgWz.toFixed(2)} rad/s`;
        this.setupBenchmarkStage(3);
      }
    } else if (this.benchmarkPhase === 3) {
      this.cmdVelX = 0.40;
      this.cmdVelY = 0.0;
      this.cmdYaw = 0.0;

      if (this.benchmarkStageElapsed >= 0.5 && !this.benchmarkMetrics.pushApplied) {
        this.benchmarkMetrics.pushApplied = true;
        this.physics.applyTorsoImpulse(0.0, 1.35, 0.12);
      }

      this.benchmarkMetrics.maxRollDeg = Math.max(this.benchmarkMetrics.maxRollDeg, Math.abs(rollDeg));
      if (this.benchVals[2]) {
        this.benchVals[2].innerText = `${this.benchmarkMetrics.maxRollDeg.toFixed(1)}°`;
      }

      if (this.benchmarkStageElapsed >= 2.5) {
        const pass = this.benchmarkMetrics.maxRollDeg < 28.0 && state.basePos[2] >= 0.052;
        this.benchmarkResults[2] = pass;
        if (this.benchBadges[2]) {
          this.benchBadges[2].innerText = pass ? '✅ GEÇTİ' : '❌ KALDI';
          this.benchBadges[2].style.color = pass ? '#22c55e' : '#ef4444';
        }
        if (this.benchRows[2]) this.benchRows[2].style.borderLeftColor = pass ? '#22c55e' : '#ef4444';
        if (this.benchVals[2]) this.benchVals[2].innerText = `Max: ${this.benchmarkMetrics.maxRollDeg.toFixed(1)}°`;
        this.setupBenchmarkStage(4);
      }
    } else if (this.benchmarkPhase === 4) {
      this.cmdVelX = 0.40;
      this.cmdVelY = 0.0;
      this.cmdYaw = 0.0;

      this.benchmarkMetrics.minZ = Math.min(this.benchmarkMetrics.minZ, state.basePos[2]);
      const dx = state.basePos[0] - this.benchmarkMetrics.initialX;
      this.benchmarkMetrics.deltaX = dx;
      if (this.benchVals[3]) {
        this.benchVals[3].innerText = `Z: ${state.basePos[2].toFixed(2)}m (ΔX: ${dx.toFixed(2)}m)`;
      }

      if (this.benchmarkStageElapsed >= 4.0) {
        const pass = this.benchmarkMetrics.minZ >= 0.052 && dx >= 0.35;
        this.benchmarkResults[3] = pass;
        if (this.benchBadges[3]) {
          this.benchBadges[3].innerText = pass ? '✅ GEÇTİ' : '❌ KALDI';
          this.benchBadges[3].style.color = pass ? '#22c55e' : '#ef4444';
        }
        if (this.benchRows[3]) this.benchRows[3].style.borderLeftColor = pass ? '#22c55e' : '#ef4444';
        if (this.benchVals[3]) {
          this.benchVals[3].innerText = `Z_min: ${this.benchmarkMetrics.minZ.toFixed(2)}m (ΔX: ${dx.toFixed(2)}m)`;
        }

        this.setupBenchmarkStage(5);
      }
    } else if (this.benchmarkPhase === 5) {
      // Faz 5: Ters Düşme & Öz-Doğrulma (3.0 sn)
      // Gövde dik pozisyona ulaşıp 80ms kaldığında Faz 5 başarılı şekilde bitirilir
      const tiltDeg = Math.hypot(rollDeg, pitchDeg);
      if (this.benchVals[4]) {
        this.benchVals[4].innerText = `Eğim: ${tiltDeg.toFixed(1)}° (Z: ${state.basePos[2].toFixed(2)}m)`;
      }

      const isUpright = Math.abs(rollDeg) < 25.0 && Math.abs(pitchDeg) < 25.0 && state.basePos[2] >= 0.052;
      if (isUpright) {
        this.uprightDuration += dt;
      } else {
        this.uprightDuration = 0.0;
      }

      if ((this.uprightDuration >= 0.08 && this.benchmarkStageElapsed >= 1.0) || this.benchmarkStageElapsed >= 3.0) {
        const pass = isUpright || this.uprightDuration >= 0.08;
        this.benchmarkResults[4] = pass;
        if (this.benchBadges[4]) {
          this.benchBadges[4].innerText = pass ? '✅ GEÇTİ' : '❌ KALDI';
          this.benchBadges[4].style.color = pass ? '#22c55e' : '#ef4444';
        }
        if (this.benchRows[4]) this.benchRows[4].style.borderLeftColor = pass ? '#22c55e' : '#ef4444';
        if (this.benchVals[4]) {
          this.benchVals[4].innerText = `Eğim: ${tiltDeg.toFixed(1)}° (Z: ${state.basePos[2].toFixed(2)}m)`;
        }
        this.finishBenchmark();
      }
    }
  }

  private finishBenchmark(): void {
    this.benchmarkActive = false;
    if (this.btnBenchmarkStart) this.btnBenchmarkStart.style.display = 'block';
    if (this.btnBenchmarkStop) this.btnBenchmarkStop.style.display = 'none';

    const passCount = this.benchmarkResults.filter(Boolean).length;
    const allPassed = passCount === 5;

    if (allPassed) {
      if (this.benchmarkPhaseText) this.benchmarkPhaseText.innerText = 'Durum: TÜM TESTLER TAMAMLANDI';
      if (this.benchVerdictBox) {
        this.benchVerdictBox.innerText = '🛡️ STAGING ONAYLANDI: 5/5 GEÇTİ (ÜRETİME HAZIR)';
        this.benchVerdictBox.style.background = 'rgba(34, 197, 94, 0.2)';
        this.benchVerdictBox.style.borderColor = '#22c55e';
        this.benchVerdictBox.style.color = '#4ade80';
      }
    } else {
      if (this.benchmarkPhaseText) this.benchmarkPhaseText.innerText = `Durum: BAŞARISIZ (${passCount}/5 Geçti)`;
      if (this.benchVerdictBox) {
        this.benchVerdictBox.innerText = `❌ STAGING REDDEDİLDİ: ${5 - passCount} TEST BAŞARISIZ`;
        this.benchVerdictBox.style.background = 'rgba(239, 68, 68, 0.2)';
        this.benchVerdictBox.style.borderColor = '#ef4444';
        this.benchVerdictBox.style.color = '#f87171';
      }
    }

    // Normal serbest moda geri dön
    this.setSkill('walk');
    this.cmdVelX = this.defaultCruiseVx;
    this.cmdVelY = 0.0;
    this.cmdYaw = 0.0;
  }

  private loop(currentTime: number): void {
    requestAnimationFrame((t) => this.loop(t));

    const frameTime = Math.min((currentTime - this.lastTime) / 1000, 0.1);
    this.lastTime = currentTime;

    if (!this.isPaused) {
      this.accumulator += frameTime;

      // Akümülatör patlamasını (spiral of death freeze) önle:
      // Sekme arka plana geçerse veya gecikme olursa akümülatörü sıkı sınırla (max 2 adım)
      if (this.accumulator > this.dtPolicy * 1.5) {
        this.accumulator = this.dtPolicy;
      }

      // Microduck Episodic Skill Auto-Unwind:
      const currentArtifact = this.skillPolicies.get(this.currentSkill);
      if (currentArtifact?.manifest?.kind === 'episodic' && currentArtifact.manifest.duration_s) {
        if (this.simTime - this.skillStartTime >= currentArtifact.manifest.duration_s) {
          this.setSkill('walk');
        }
      }

      let substeps = 0;
      const maxSubsteps = frameTime > 0.028 ? 1 : 2;
      while (this.accumulator >= this.dtPolicy && substeps < maxSubsteps) {
        const state = this.physics.getState();
        this.stepBasePoseBlend();

        // Microduck Otonom Düşme / Ters Dönme Algılayıcısı (Proprioceptive IMU Fall Detector):
        // Yalnızca gövde IMU yerçekimi vektörüne (gz) bakar; >75° yatışta otomatik 'righting' (4. Recover) devreye girer!
        const [qw, qx, qy, qz] = state.baseQuat;
        const gz = -(qw * qw - qx * qx - qy * qy + qz * qz);
        if (!this.physics.grabActive) {
          if (gz > -0.25) {
            this.invertedDuration += this.dtPolicy;
            this.uprightDuration = 0.0;
            if (this.invertedDuration >= 0.20 && this.currentSkill !== 'righting') {
              this.skillBeforeFall = this.currentSkill;
              this.setSkill('righting');
            }
          } else if (gz < -0.80 && state.basePos[2] >= 0.052) {
            this.uprightDuration += this.dtPolicy;
            this.invertedDuration = 0.0;
            // 80ms dik durduktan sonra güvenle normal yürüyüş/duruş moduna dönerek gereksiz sekmeyi önler
            if (this.currentSkill === 'righting' && this.uprightDuration >= 0.08 && !this.benchmarkActive) {
              this.setSkill(this.skillBeforeFall === 'righting' ? 'walk' : this.skillBeforeFall);
            }
          } else {
            this.invertedDuration = Math.max(0.0, this.invertedDuration - this.dtPolicy * 0.5);
          }
        }

        // Otonom RGB + Termal & ToF Üst-Beyin Navigasyonu veya Manuel Sürüş (Benchmark aktifken kilitlenir)
        let supportRearMidZ = Math.max(0.0, this.terrainCourse.getTerrainHeight(state.basePos[0], state.basePos[1]));
        if (!this.benchmarkActive) {
          const manualSteerActive =
            this.activeKeys.has('a') ||
            this.activeKeys.has('d') ||
            this.activeKeys.has('arrowleft') ||
            this.activeKeys.has('arrowright');
          const manualThrottleActive =
            this.activeKeys.has('w') ||
            this.activeKeys.has('s') ||
            this.activeKeys.has('arrowup') ||
            this.activeKeys.has('arrowdown');

          const ryaw = this.getYawFromQuat(state.baseQuat);

          // 1. Birleşik 8x8 ToF & Görsel Algı (10 Hz ışın taraması)
          const curSimTick = Math.round(this.simTime / this.dtPolicy);
          const runPerceptionTick = curSimTick % 5 === 0;
          const rawSupportZ = Math.max(0.0, this.terrainCourse.getTerrainHeight(state.basePos[0], state.basePos[1]));
          this.lastSupportGroundZ = rawSupportZ;
          const tof = runPerceptionTick
            ? this.tofFilter.filter(
              this.renderer.getSideAndCeilingToF(state.basePos, ryaw, rawSupportZ),
              state.jointPos
            )
            : this.lastTof;
          const qwP = state.baseQuat[0], qxP = state.baseQuat[1], qyP = state.baseQuat[2], qzP = state.baseQuat[3];
          const rollP = Math.atan2(2 * (qwP * qxP + qyP * qzP), 1 - 2 * (qxP * qxP + qyP * qyP));
          const pitchP = Math.asin(Math.max(-1, Math.min(1, 2 * (qwP * qyP - qzP * qxP))));
          this.terrainCourse.updateFromFrontTofRays(
            state.basePos[0],
            state.basePos[1],
            state.basePos[2],
            ryaw,
            pitchP,
            rollP,
            this.simTime,
            rawSupportZ
          );
          this.lastElevationGrid = this.terrainCourse.computeElevationGrid(
            state.basePos[0],
            state.basePos[1],
            state.basePos[2],
            ryaw,
            this.lastElevationGrid
          );
          let forwardElevationMax = 0.0;
          if (tof.clearCeil >= 0.16) {
            const cy = Math.cos(ryaw);
            const sy = Math.sin(ryaw);
            // Arka/orta destek zeminini MIN al (ön gövde basamağa çıkınca arka bacaklar henüz alttayken merdiven algısı sıfırlanmasın)
            let minRearMidZ = Infinity;
            for (let i = 0; i < 63; i++) {
              const lx = this.terrainCourse.gridLocalX[i];
              const ly = this.terrainCourse.gridLocalY[i];
              if (lx <= 0.0 && Math.abs(ly) <= 0.12) {
                const wx = state.basePos[0] + cy * lx - sy * ly;
                const wy = state.basePos[1] + sy * lx + cy * ly;
                const ptGroundZ = this.terrainCourse.getTerrainHeight(wx, wy);
                if (ptGroundZ >= -0.02 && ptGroundZ < minRearMidZ) minRearMidZ = ptGroundZ;
              }
            }
            if (Number.isFinite(minRearMidZ)) {
              supportRearMidZ = minRearMidZ;
            }
            let hasTallWallInFront = false;
            for (let i = 0; i < 63; i++) {
              const lx = this.terrainCourse.gridLocalX[i];
              const ly = this.terrainCourse.gridLocalY[i];
              if (lx >= -0.02 && lx <= 0.36 && Math.abs(ly) <= 0.14) {
                const wx = state.basePos[0] + cy * lx - sy * ly;
                const wy = state.basePos[1] + sy * lx + cy * ly;
                const ptHeight = this.terrainCourse.getTerrainHeight(wx, wy) - supportRearMidZ;
                if (ptHeight > 0.135) {
                  hasTallWallInFront = true;
                } else if (
                  ptHeight > 0.015 &&
                  ptHeight <= 0.125 &&
                  tof.clearCeil >= ptHeight + 0.145 &&
                  ptHeight > forwardElevationMax
                ) {
                  forwardElevationMax = ptHeight;
                }
              }
            }
            if (hasTallWallInFront) {
              forwardElevationMax = 0.0;
            }
          }

          this.lastTof = tof;
          const visualNav = runPerceptionTick
            ? this.renderer.updateThermalAndVisualNav(state.basePos, ryaw, tof)
            : this.lastVisualNav;
          this.lastVisualNav = visualNav;

          if (this.visionNavBadge && !(this.isNavPolicyValid && this.physics.numDof === 18)) {
            if (visualNav.thermalDetected) {
              this.visionNavBadge.innerText = `IR LOCK ${visualNav.thermalDistM.toFixed(1)}m`;
              this.visionNavBadge.style.color = '#fb7185';
            } else if (Math.abs(visualNav.visualAvoidSteer) > 0.06) {
              this.visionNavBadge.innerText =
                visualNav.visualAvoidSteer > 0 ? 'AVOID: LEFT' : 'AVOID: RIGHT';
              this.visionNavBadge.style.color = '#fbbf24';
            } else {
              this.visionNavBadge.innerText = 'NAV: SCAN';
              this.visionNavBadge.style.color = '#38bdf8';
            }
          }

          this.lastTacticalPerception = {
            clearLeft: tof.clearLeft,
            clearRight: tof.clearRight,
            clearCeil: tof.clearCeil,
            frontStepMaxZ: forwardElevationMax,
            feetContact: state.feetContact,
            legSnagTimers: this.physics.legSnagTimer,
            isInverted: gz > -0.25,
          };

          if (this.targetSimPos && !manualSteerActive && !manualThrottleActive) {
            // Sıralı Kapı İlerlemesi (Staged Gate Navigation)
            let currentNavTarget = this.targetSimPos;
            const activeGates =
              this.renderer.currentPresetId === 'parkour_showcase'
                ? this.parkourShowcaseGates
                : this.renderer.currentPresetId === 'mini_spider_gauntlet'
                  ? this.miniCourseGates
                  : null;
            const hasMoreGates =
              activeGates !== null &&
              !this.userOverrodeWaypoint &&
              activeGates.some((g) => g.x > state.basePos[0] + 0.35);
            if (activeGates !== null && !this.userOverrodeWaypoint) {
              const nextGate = activeGates.find((g) => g.x > state.basePos[0] + 0.35)
                ?? activeGates[activeGates.length - 1];
              currentNavTarget = { x: nextGate.x, y: nextGate.y };
            }

            const dx_world = currentNavTarget.x - state.basePos[0];
            const dy_world = currentNavTarget.y - state.basePos[1];
            const distToTarget = Math.hypot(dx_world, dy_world);

            // Hedefe olan açı hatası [-PI, +PI]
            const targetHeading = Math.atan2(dy_world, dx_world);
            const deltaYaw = Math.atan2(Math.sin(targetHeading - ryaw), Math.cos(targetHeading - ryaw));

            // 4. Hedefe Ulaşma / Takip Kontrolcüsü (10Hz Üst Beyin RL + RGB/Termal)
            if (distToTarget <= 0.095 && !hasMoreGates) {
              // Final hedefe tam varıldı: Titreşimi önle, sabit dur
              this.cmdVelX = 0.0;
              this.cmdVelY = 0.0;
              this.cmdYaw = 0.0;
              this.navModeLabel = 'RL-NAV: GOAL REACHED';
            } else {
              // Termal kurtarma hedefi görüşteyse (ve kullanıcı manuel waypoint seçmediyse) doğrultuyu harmanla
              let effectiveDeltaYaw = deltaYaw;
              if (visualNav.thermalDetected && !this.userOverrodeWaypoint && !hasMoreGates) {
                effectiveDeltaYaw = 0.65 * visualNav.thermalBearingRad + 0.35 * deltaYaw;
              }
              if (this.isNavPolicyValid && this.physics.numDof === 18) {
                this.stepUpperNavPolicy(
                  state,
                  ryaw,
                  tof,
                  visualNav,
                  distToTarget,
                  effectiveDeltaYaw
                );
              } else {
                const maxYawRate = 1.55;
                const headingSteer = Math.max(
                  -maxYawRate,
                  Math.min(maxYawRate, effectiveDeltaYaw * 1.90 + visualNav.visualAvoidSteer)
                );
                const absYaw = Math.abs(effectiveDeltaYaw);
                let forwardWeight = Math.max(0.15, Math.cos(effectiveDeltaYaw * 1.25));
                if (absYaw > 0.85) {
                  forwardWeight = 0.0;
                }
                const maxVx = 0.52;
                const baseVx = hasMoreGates ? maxVx : Math.min(maxVx, Math.max(0.30, distToTarget * 0.85));
                const targetVx = baseVx * forwardWeight;
                const onStairZone = state.basePos[0] >= 2.65 && state.basePos[0] <= 4.70 && Math.abs(dy_world) > 0.16;
                const targetVy = onStairZone ? Math.max(-0.25, Math.min(0.25, dy_world * 0.80)) : 0.0;

                this.cmdVelX = targetVx;
                this.cmdVelY = targetVy;
                this.cmdYaw = headingSteer;
              }
            }
          }

          // IK, manuel sürüş veya hedefe varış anlarında da 2D ToF haritasını canlı besle (10 Hz)
          if (runPerceptionTick && (this.lastMazeMapTick < 0 || curSimTick - this.lastMazeMapTick >= 5)) {
            const fwdRays = tof.clearCeil < 0.21 ? [] : this.renderer.getForwardToFFan(state.basePos, ryaw);
            this.navMazeMapper.updateFromToF(
              state.basePos[0],
              state.basePos[1],
              ryaw,
              this.terrainCourse.gridLocalX,
              this.terrainCourse.gridLocalY,
              this.lastElevationGrid,
              tof.clearLeft,
              tof.clearRight,
              fwdRays,
              this.renderer.currentPresetId !== 'rubble_slope_descent' && this.gapExitHoldSec <= 0.0
            );
            this.lastMazeMapTick = curSimTick;
          }
        }

        const numDof = this.physics.numDof;
        if (this.pdTargetsBuf.length !== numDof) {
          this.pdTargetsBuf = new Float32Array(numDof);
        }
        const pdTargets = this.pdTargetsBuf;

        // Havada elle tutulurken (Microduck Pickup Pause) bacakların yerçekimiyle aşağı doğal sarkması
        const airborneHeld =
          this.physics.grabActive &&
          state.basePos[2] > 0.16 &&
          !state.feetContact.some(Boolean);

        // Proprioceptive Snag Reflex: 3-kare eklem takip hatası geçmişi (q_target_prev - q_actual)
        if (airborneHeld || !this.hasPrevCmdPdTarget || numDof !== 18) {
          this.jointTrackErrHist.fill(0);
        } else {
          // Shift [0..18] -> [18..36], [18..36] -> [36..54]
          this.jointTrackErrHist.copyWithin(18, 0, 36);
          for (let i = 0; i < 18; i++) {
            const diff = this.prevCmdPdTargetBuf[i] - state.jointPos[i];
            this.jointTrackErrHist[i] = Number.isFinite(diff) ? Math.max(-1.5, Math.min(1.5, diff)) : 0.0;
          }
        }

        const useCadController =
          this.cadController &&
          numDof === 18 &&
          (this.controlSource === 'SCRIPTED' ||
            this.jointLabMode === 'auto_sweep' ||
            this.jointLabMode === 'manual');

        if (useCadController && this.cadController) {
          const skillSafe =
            this.currentSkill === 'prowl' ||
              this.currentSkill === 'climb' ||
              this.currentSkill === 'threat' ||
              this.currentSkill === 'righting'
              ? this.currentSkill
              : 'walk';
          const cadTarget = this.cadController.step(
            state,
            {
              cmdVelX: this.cmdVelX,
              cmdVelY: this.cmdVelY,
              cmdYaw: this.cmdYaw,
              skill: skillSafe,
              tofMinFront: this.lastTacticalPerception.frontStepMaxZ > 0.025 ? 0.16 : 1.0,
              tofSideMin: Math.min(this.lastTof.clearLeft, this.lastTof.clearRight),
              airborneHeld,
              alphaL: this.cmdAlphaL,
              alphaR: this.cmdAlphaR,
              clearCeil: this.lastTof.clearCeil,
              supportZ: supportRearMidZ,
              frontStepMaxZ: this.lastTacticalPerception.frontStepMaxZ,
              getTerrainHeight: (wx: number, wy: number) => this.terrainCourse.getTerrainHeight(wx, wy),
            },
            this.dtPolicy
          );
          pdTargets.set(cadTarget.subarray(0, 18));
        } else if (this.jointLabMode === 'manual' && numDof === 18) {
          for (let i = 0; i < 18; i++) {
            const diff = this.rlManualTargets[i] - state.jointPos[i];
            const slew = Math.abs(diff) <= 0.18 ? diff : Math.sign(diff) * 0.18;
            pdTargets[i] = state.jointPos[i] + slew;
          }
        } else if (this.controlSource === 'POLICY' && this.isPolicyValid) {
          try {
            // 0. Aktif Alt Beyin uzmanı ve aksiyon ölçeği çözümlenir (Bumpless transfer)
            const resolved = this.resolveActiveLowerPolicy();
            const actionScale =
              this.oracleGruTestMode && this.isOracleGruValid && this.currentSkill !== 'righting'
                ? 1.85
                : ((resolved.artifact?.manifest as any)?.action_spec?.scale ??
                  (this.currentSkill === 'righting' ? 2.40 : 1.00));
            if (Math.abs(actionScale - this.lastLowerActionScale) > 1e-4) {
              const scaleRatio = this.lastLowerActionScale / actionScale;
              for (let i = 0; i < numDof; i++) {
                this.lastAction[i] = Math.max(-1.0, Math.min(1.0, this.lastAction[i] * scaleRatio));
              }
              this.lastLowerActionScale = actionScale;
            }

            // 1. Akıllı Sıkışma / Boşluk Kurtarma Refleksi (50 Hz)
            const ryawR = this.getYawFromQuat(state.baseQuat);
            const vxBodyR = Math.cos(ryawR) * state.baseLinVel[0] + Math.sin(ryawR) * state.baseLinVel[1];
            const snagOut = this.snagReflex.step({
              dt: this.dtPolicy,
              cmdVelX: this.cmdVelX,
              vxBody: vxBodyR,
              feetContact: state.feetContact,
              jointTrackErr: this.jointTrackErrHist,
              disabled:
                airborneHeld ||
                this.benchmarkActive ||
                this.currentSkill === 'righting' ||
                this.lastTacticalPerception.isInverted ||
                numDof !== 18,
            });
            const savedCmdVx = this.cmdVelX;
            const savedCmdWz = this.cmdYaw;
            if (
              !(this.oracleGruTestMode && this.isOracleGruValid) &&
              snagOut.mode === 'MICRO_STEP_BACK' &&
              snagOut.overrideVx !== null
            ) {
              this.cmdVelX = snagOut.overrideVx;
              if (snagOut.overrideWz !== null) this.cmdYaw = snagOut.overrideWz;
            }

            // 2. Gözlem oluştur (Obs Vector)
            const obsTarget =
              this.oracleGruTestMode && this.isOracleGruValid && this.currentSkill !== 'righting' && this.unifiedBamV3Artifact
                ? { runner: resolved.runner, artifact: this.unifiedBamV3Artifact, slot: 'unified_bamv3' }
                : resolved;
            const obs = this.buildObservation(state, obsTarget);
            this.cmdVelX = savedCmdVx;
            this.cmdYaw = savedCmdWz;

            // 2. Doğrudan 1:1 Sim-to-Sim RL Politika Çıkarımı (eğitimle aynı 50 Hz sıfır-gecikmeli PD hedefi)
            let action: Float32Array;
            if (this.oracleGruTestMode && this.isOracleGruValid && this.currentSkill !== 'righting') {
              const gObs = this.oracleGruObsBuf;
              gObs.set(obs.subarray(0, Math.min(84, obs.length)), 0);
              for (let i = 0; i < 64; i++) {
                const v = obs.length >= 148 ? obs[84 + i] : 0.0;
                gObs[84 + i] = Number.isFinite(v) ? v : -1.0;
                gObs[148 + i] = Number.isFinite(v) ? 1.0 : 0.0;
              }
              if (obs.length >= 3) {
                gObs[212] = obs[obs.length - 3];
                gObs[213] = obs[obs.length - 2];
                gObs[214] = obs[obs.length - 1];
              }
              action = this.oracleGruPolicy.act(gObs).action;
            } else {
              action = resolved.runner.act(obs).action;
            }
            const rawAction = action.subarray(0, numDof);
            const activeBasePose = this.getActiveDefaultPose();

            this.lastAction.set(rawAction);

            // Faz-Uyarlamalı Yürüyüş Saati (Phase-Warp): 19. aksiyon varsa frekansı [0.50..1.50]x aralığında adapte et
            const gpSpec = resolved.artifact?.manifest?.obs_spec?.find((t) => t.term === 'gait_phase');
            const rawBaseFreq = gpSpec?.real_sensor?.frequency_hz;
            const basePhaseFreq =
              typeof rawBaseFreq === 'number' && Number.isFinite(rawBaseFreq) && rawBaseFreq > 0.0
                ? rawBaseFreq
                : 1.85;
            const isAdaptivePhase =
              action.length > numDof || gpSpec?.real_sensor?.type === 'adaptive_phase_clock';
            this.adaptivePhaseActive = isAdaptivePhase;
            const cmdActNow = Math.max(Math.abs(this.cmdVelX), Math.abs(this.cmdVelY), Math.abs(this.cmdYaw));
            if (isAdaptivePhase) {
              if (cmdActNow < 0.03 && this.currentSkill !== 'righting') {
                this.gaitPhaseRad = 0.0;
                this.lastPhaseWarp = 0.0;
              } else {
                const rawWarp =
                  action.length > numDof && Number.isFinite(action[numDof])
                    ? Math.max(-1.0, Math.min(1.0, action[numDof]))
                    : 0.0;
                this.lastPhaseWarp = rawWarp;
                const warpMinRaw = Number(gpSpec?.real_sensor?.phase_warp_min ?? 0.50);
                const warpMaxRaw = Number(gpSpec?.real_sensor?.phase_warp_max ?? 1.50);
                const warpMin = Number.isFinite(warpMinRaw) && warpMinRaw > 0.1 ? warpMinRaw : 0.50;
                const warpMax = Number.isFinite(warpMaxRaw) && warpMaxRaw >= warpMin ? warpMaxRaw : 1.50;
                const warpMid = 0.5 * (warpMin + warpMax);
                const warpHalf = 0.5 * (warpMax - warpMin);
                const freqMult = Math.max(warpMin, Math.min(warpMax, warpMid + warpHalf * rawWarp));
                const nextPhase = (this.gaitPhaseRad + 2.0 * Math.PI * basePhaseFreq * freqMult * this.dtPolicy) % (2.0 * Math.PI);
                this.gaitPhaseRad = nextPhase < 0.0 ? nextPhase + 2.0 * Math.PI : nextPhase;
              }
            } else {
              this.lastPhaseWarp = 0.0;
              const synced = (2.0 * Math.PI * basePhaseFreq * (this.simTime + this.dtPolicy)) % (2.0 * Math.PI);
              this.gaitPhaseRad = synced < 0.0 ? synced + 2.0 * Math.PI : synced;
            }

            for (let i = 0; i < numDof; i++) {
              if (airborneHeld) {
                // Her bacak için: [yaw, hip, knee] -> Ayakları aşağı sarkıt
                const jointInLeg = i % 3;
                let dangleTarget = 0.0;
                if (jointInLeg === 0) dangleTarget = 0.0;          // yaw gevşek
                else if (jointInLeg === 1) dangleTarget = 0.65;    // hip aşağı doğru sarkar (+0.65 rad)
                else if (jointInLeg === 2) dangleTarget = -0.20;   // knee aşağı uzanır (-0.20 rad)

                pdTargets[i] = dangleTarget;
              } else {
                const a = Math.max(-1.0, Math.min(1.0, rawAction[i] ?? 0));
                pdTargets[i] = activeBasePose[i] + a * actionScale + (snagOut.mode !== 'NONE' ? snagOut.pdOffset[i] : 0.0);
              }
            }

            // Politika geçişlerinde 160 ms yumuşak harmanlama (eklem sıçramasını önler)
            if (resolved.slot !== this.lastResolvedSlot) {
              this.policyBlendTimer = 0.16;
              this.lastResolvedSlot = resolved.slot;
            }
            if (this.policyBlendTimer > 0.0 && !airborneHeld) {
              this.policyBlendTimer = Math.max(0.0, this.policyBlendTimer - this.dtPolicy);
              const wNew = 1.0 - this.policyBlendTimer / 0.16;
              for (let i = 0; i < numDof; i++) {
                pdTargets[i] = this.prevPdTargetsBuf[i] * (1.0 - wNew) + pdTargets[i] * wNew;
              }
            }
            this.prevPdTargetsBuf.set(pdTargets.subarray(0, 18));
          } catch (policyErr) {
            console.error('Politika Çıkarım Hatası:', policyErr);
            const activeBasePose = this.getActiveDefaultPose();
            for (let i = 0; i < numDof; i++) {
              pdTargets[i] = activeBasePose[i];
            }
          }
        } else if (this.controlSource === 'SCRIPTED') {
          // Biyomekanik Kinematik Uzmanı [SCRIPTED] (Birleşik Taktik Yürüyüş + Uzman Modüller)
          const action = this.expert.computeSkillAction(
            this.currentSkill,
            this.cmdVelX,
            this.cmdVelY,
            this.cmdYaw,
            this.simTime,
            Math.max(0.0, this.simTime - this.skillStartTime),
            Math.floor(numDof / 3),
            this.lastTacticalPerception
          );
          this.lastAction.set(action);

          // Hızlı yürüyüş takibi için 50 ms LERP Blending (2.2 Hz tripod adım genliğini korumak için)
          const blendAlpha = 1.0 - Math.exp(-this.dtPolicy / 0.025);
          for (let i = 0; i < numDof; i++) {
            this.blendedAction[i] = (1.0 - blendAlpha) * this.blendedAction[i] + blendAlpha * action[i];
          }

          const scriptedScale = 1.00;
          const activeBasePose = this.getActiveDefaultPose();
          for (let i = 0; i < numDof; i++) {
            if (airborneHeld) {
              const jointInLeg = i % 3;
              let dangleTarget = 0.0;
              if (jointInLeg === 0) dangleTarget = 0.0;
              else if (jointInLeg === 1) dangleTarget = 0.65;
              else if (jointInLeg === 2) dangleTarget = -0.20;
              pdTargets[i] = dangleTarget;
            } else {
              pdTargets[i] = activeBasePose[i] + this.blendedAction[i] * scriptedScale;
            }
          }
        } else {
          // Standby dik duruş
          for (let i = 0; i < numDof; i++) {
            pdTargets[i] = this.physics.defaultPose[i];
          }
        }

        // 3.4 SAF RL POLİTİKASI (Hardcoded otopilot ve yapay refleks kilitleri kaldırıldı)
        // 18 DOF Hexapod, 5M BAM ile eğitilmiş sinir ağı (PPO) ile saf ve serbest hareket eder.

        // 4. Fizik Adımı (komut edilen hedefi bir sonraki kare proprioceptive takip hatası için kaydet)
        if (numDof === 18) {
          this.prevCmdPdTargetBuf.set(pdTargets.subarray(0, 18));
          this.hasPrevCmdPdTarget = !airborneHeld;
        }
        this.physics.step(pdTargets);
        this.simTime += this.dtPolicy;
        this.accumulator -= this.dtPolicy;
        substeps++;
        if (
          !Number.isFinite(this.physics.data?.qpos?.[0]) ||
          !Number.isFinite(this.physics.data?.qpos?.[1]) ||
          !Number.isFinite(this.physics.data?.qpos?.[2])
        ) {
          break;
        }

        if (this.benchmarkActive) {
          const postState = this.physics.getState();
          this.updateBenchmark(this.dtPolicy, postState);
        }
      }
    }

    // Görsel Güncelleme
    let currState = this.physics.getState();

    // Fizik NaN / Patlama Güvenlik Bekçisi (Watchdog):
    if (
      !Number.isFinite(currState.basePos[0]) ||
      !Number.isFinite(currState.basePos[1]) ||
      !Number.isFinite(currState.basePos[2]) ||
      currState.basePos[2] < -1.0 ||
      currState.basePos[2] > 5.0
    ) {
      console.warn('[Spider Lab Watchdog] Fizik kararsızlığı / patlama tespit edildi, simülasyon sıfırlanıyor.');
      this.resetSimulation();
      currState = this.physics.getState();
    }

    const ryaw = this.getYawFromQuat(currState.baseQuat);

    this.renderer.updateGeomPoses(this.physics.data, this.physics.defaultPose);
    this.renderer.updateFootVisuals(currState.feetContact);
    this.renderer.updateElevationDots(
      currState.basePos[0],
      currState.basePos[1],
      currState.basePos[2],
      ryaw,
      this.terrainCourse.gridLocalX,
      this.terrainCourse.gridLocalY,
      this.lastElevationGrid
    );
    this.renderer.updateGrabVisual(
      this.physics.grabActive,
      currState.basePos,
      this.physics.grabTarget
    );

    // Kamerayı robota odakla (Fare ile havaya kaldırılırken kamera geri beslemesini önlemek için dondur)
    // sim: [x, y, z] -> vis: [-y, z, x]
    if (!this.isDraggingRobot) {
      this.robotVisPosTmp.set(
        -currState.basePos[1],
        currState.basePos[2],
        currState.basePos[0]
      );
      this.renderer.followTarget(this.robotVisPosTmp);
    }

    // HUD Telemetri
    this.updateHUD(currState, frameTime);
    this.updateJointLabTelemetry(currState);

    // Bağımsız Derin Telemetri ve Tanı Sistemi (1 Hz throttle - her karede nesne tahsisi yapmaz)
    if (currentTime - this.lastTelemetryDispatchMs >= 1000) {
      this.lastTelemetryDispatchMs = currentTime;
      this.telemetry.record(
        currState,
        ryaw,
        this.simTime,
        this.cmdVelX,
        this.cmdVelY,
        this.cmdYaw,
        {
          thermal_detected: this.lastVisualNav.thermalDetected,
          thermal_bearing_deg: Number(((this.lastVisualNav.thermalBearingRad * 180) / Math.PI).toFixed(1)),
          thermal_dist_m: Number(this.lastVisualNav.thermalDistM.toFixed(2)),
          visual_avoid_steer: Number(this.lastVisualNav.visualAvoidSteer.toFixed(3)),
          tof_left_m: Number(this.lastTof.clearLeft.toFixed(3)),
          tof_right_m: Number(this.lastTof.clearRight.toFixed(3)),
          tof_ceil_m: Number(this.lastTof.clearCeil.toFixed(3)),
        },
        this.targetSimPos,
        this.currentSkill,
        this.isVisionValid
      );
    }

    // Sahneyi Render Et (Ana Kamera + FPV Spider Cam)
    const speedMps = Math.hypot(currState.baseLinVel[0], currState.baseLinVel[1]);
    this.renderer.setVisorMotionState(Math.min(1.0, speedMps / 0.35), this.currentSkill);
    this.renderer.render(currState.basePos, ryaw);
  }

  private updateHUD(st: RobotPhysicsState, frameTime: number): void {
    const fps = Math.round(1 / Math.max(1e-4, frameTime));
    this.fpsLabel.innerText = `${fps}`;
    const ryaw = this.getYawFromQuat(st.baseQuat);
    const bodyVx = st.baseLinVel[0] * Math.cos(ryaw) + st.baseLinVel[1] * Math.sin(ryaw);
    const bodyVy = -st.baseLinVel[0] * Math.sin(ryaw) + st.baseLinVel[1] * Math.cos(ryaw);
    this.vxLabel.innerText = `${bodyVx.toFixed(2)} m/s`;
    this.vyLabel.innerText = `${bodyVy.toFixed(2)} m/s`;
    this.yawLabel.innerText = `${st.baseAngVel[2].toFixed(2)} rad/s`;
    this.zLabel.innerText = `${st.basePos[2].toFixed(2)} m`;
    if (this.cmdValLabel) {
      const vxSign = this.cmdVelX >= 0 ? '+' : '';
      const vySign = this.cmdVelY >= 0 ? '+' : '';
      this.cmdValLabel.innerText = `[${vxSign}${this.cmdVelX.toFixed(2)}, ${vySign}${this.cmdVelY.toFixed(2)}]`;
    }

    if (this.visionStatusLabel) {
      if (this.currentSkill === 'righting') {
        this.visionStatusLabel.innerText = 'PURE PPO SELF-RIGHTING // BAM M6 ÖZ-DOĞRULMA AKTİF';
        this.visionStatusLabel.style.color = '#f43f5e';
      } else if (this.currentSkill === 'climb') {
        let maxDelta = -999;
        let minDelta = 999;
        for (let i = 0; i < 63; i++) {
          const v = this.lastElevationGrid[i];
          if (v > maxDelta) maxDelta = v;
          if (v < minDelta) minDelta = v;
        }
        if (maxDelta > 0.04) {
          this.visionStatusLabel.innerText = `PERCEPTION: MERDİVEN / BASAMAK TESPİT EDİLDİ (+${(maxDelta * 100).toFixed(0)}cm)`;
          this.visionStatusLabel.style.color = '#fb923c';
        } else if (minDelta < -0.06) {
          this.visionStatusLabel.innerText = `PERCEPTION: TEHLİKELİ ÇUKUR / HENDEK TESPİT EDİLDİ (${(minDelta * 100).toFixed(0)}cm)`;
          this.visionStatusLabel.style.color = '#c084fc';
        } else {
          this.visionStatusLabel.innerText = 'PERCEPTION: DÜZ ZEMİN // 63-NOKTA ToF ALGI GRIDI AKTİF';
          this.visionStatusLabel.style.color = '#34d399';
        }
      } else {
        this.visionStatusLabel.innerText = this.isNavPolicyValid
          ? `10Hz UPPER RL + 50Hz LOWER RL // ${this.navModeLabel}`
          : 'HIERARCHICAL RL // 8x8 ToF + 18-DOF TACTICAL WALK (PURE PPO)';
        this.visionStatusLabel.style.color = '#38bdf8';
      }
    }

    // Ayak temasları (Dinamik ayak sayısı)
    const numFeet = Math.min(st.feetContact.length, this.footCards.length);
    for (let i = 0; i < numFeet; i++) {
      const inContact = st.feetContact[i];
      if (inContact) {
        this.footCards[i].classList.add('in-contact');
        this.footStatuses[i].innerText = 'CONTACT';
      } else {
        this.footCards[i].classList.remove('in-contact');
        this.footStatuses[i].innerText = 'AIR';
      }
    }

    // Faz Saati (Aktif politikanın manifest frekansına veya Phase-Warp saatine göre)
    const activeObsSpec = this.resolveActiveLowerPolicy().artifact?.manifest?.obs_spec ?? this.skillPolicies.get(this.currentSkill)?.manifest?.obs_spec;
    const gpTerm = activeObsSpec?.find((t) => t.term === 'gait_phase');
    const rawFreq = gpTerm?.real_sensor?.frequency_hz;
    const phaseFreq = typeof rawFreq === 'number' && Number.isFinite(rawFreq) && rawFreq > 0 ? rawFreq : 1.5;
    const phaseRad = this.adaptivePhaseActive
      ? ((this.gaitPhaseRad % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)
      : (2 * Math.PI * phaseFreq * this.simTime) % (2 * Math.PI);
    const phaseDeg = Math.round((phaseRad * 180) / Math.PI);
    this.phaseDeg.innerText = `${phaseDeg}°`;
    const pct = ((phaseRad / (2 * Math.PI)) * 100).toFixed(0);
    this.phaseFill.style.width = `${pct}%`;

    this.chartFrameSkip++;
    if (this.chartFrameSkip % 3 === 0) {
      let peakTau = 0.0;
      const torq = this.physics.jointTorques;
      for (let i = 0; i < torq.length; i++) {
        const a = Math.abs(torq[i]);
        if (a > peakTau) peakTau = a;
      }
      let mask = 0;
      for (let i = 0; i < 6 && i < st.feetContact.length; i++) {
        if (st.feetContact[i]) mask |= 1 << i;
      }
      this.vxHist[this.chartHead] = bodyVx;
      this.cmdVxHist[this.chartHead] = this.cmdVelX;
      this.torqueHist[this.chartHead] = peakTau;
      this.contactHist[this.chartHead] = mask;
      this.chartHead = (this.chartHead + 1) % this.chartHistLen;
      this.drawWiredWhiteCharts();

      if (this.webinarChannel && this.chartFrameSkip % 6 === 0) {
        try {
          const legTorques: number[] = [];
          let sumLegTorques = 0;
          for (let i = 0; i < 6; i++) {
            const t0 = Math.abs(torq[3 * i] ?? 0);
            const t1 = Math.abs(torq[3 * i + 1] ?? 0);
            const t2 = Math.abs(torq[3 * i + 2] ?? 0);
            const legMax = Math.max(t0, t1, t2);
            legTorques.push(legMax);
            sumLegTorques += legMax;
          }
          const contacts: boolean[] = [];
          for (let i = 0; i < 6; i++) {
            contacts.push(Boolean(st.feetContact[i]));
          }
          const vBus = Math.max(10.2, 12.1 - sumLegTorques * 0.055);
          this.webinarChannel.postMessage({
            ts: performance.now(),
            simTime: this.simTime,
            skill: this.currentSkill,
            navMode: this.navModeLabel,
            vx: bodyVx,
            vy: bodyVy,
            z: st.basePos[2],
            peakTau,
            legTorques,
            contacts,
            tof: {
              left: this.lastTof.clearLeft,
              right: this.lastTof.clearRight,
              ceil: this.lastTof.clearCeil,
            },
            vBus,
          });
        } catch {
          // Ignore BroadcastChannel errors when closed
        }
      }
    }

    this.slamDrawSkip++;
    if (this.slamMapVisible && this.slamMapCtx && this.slamDrawSkip % 5 === 1) {
      this.drawSlamOccupancyMap(st, ryaw);
    }
  }

  private drawSlamOccupancyMap(st: RobotPhysicsState, ryaw: number): void {
    const ctx = this.slamMapCtx;
    if (!ctx) return;

    const w = ctx.canvas.width;
    const h = ctx.canvas.height;
    const grid = this.navMazeMapper.getGridData();
    const { occ, seenFree, visits, nx, ny, minX, minY, res } = grid;

    if (!this.slamOffCanvas || this.slamOffCanvas.width !== nx || this.slamOffCanvas.height !== ny) {
      this.slamOffCanvas = document.createElement('canvas');
      this.slamOffCanvas.width = nx;
      this.slamOffCanvas.height = ny;
      this.slamOffCtx = this.slamOffCanvas.getContext('2d');
      this.slamImgData = this.slamOffCtx ? this.slamOffCtx.createImageData(nx, ny) : null;
    }
    const offCtx = this.slamOffCtx;
    const imgData = this.slamImgData;
    if (!offCtx || !imgData || !this.slamOffCanvas) return;

    const data = imgData.data;
    let knownCells = 0;
    let wallCells = 0;

    for (let ix = 0; ix < nx; ix++) {
      const colOff = ix * ny;
      for (let iy = 0; iy < ny; iy++) {
        const idx = colOff + iy;
        const o = occ[idx];
        const py = ny - 1 - iy;
        const pIdx = (py * nx + ix) * 4;

        if (o >= 1.2) {
          wallCells++;
          const k = Math.min(1.0, (o - 1.2) / 3.8);
          data[pIdx] = Math.round(220 - 55 * k);
          data[pIdx + 1] = Math.round(38 - 14 * k);
          data[pIdx + 2] = Math.round(38 - 14 * k);
          data[pIdx + 3] = 255;
        } else if (seenFree[idx] === 1) {
          knownCells++;
          const v = visits[idx];
          if (v > 0) {
            const vMix = Math.min(1.0, v / 6.0);
            data[pIdx] = Math.round(255 - 46 * vMix);
            data[pIdx + 1] = Math.round(255 - 4 * vMix);
            data[pIdx + 2] = Math.round(255 - 24 * vMix);
          } else {
            data[pIdx] = 255;
            data[pIdx + 1] = 255;
            data[pIdx + 2] = 255;
          }
          data[pIdx + 3] = 255;
        } else {
          data[pIdx] = 221;
          data[pIdx + 1] = 228;
          data[pIdx + 2] = 238;
          data[pIdx + 3] = 255;
        }
      }
    }
    offCtx.putImageData(imgData, 0, 0);

    const isMaze =
      this.renderer.currentPresetId === 'zero_exit_labyrinth' ||
      this.renderer.currentPresetId === 'dead_end_u_maze';
    const viewH = isMaze ? 2.86 : 3.56;
    const viewW = viewH * (w / h);
    const centerX = isMaze ? 1.35 : Math.max(2.4, Math.min(3.4, st.basePos[0] + 1.2));
    const vxMin = centerX - viewW * 0.5;
    const vyMax = viewH * 0.5;

    const sx = (vxMin - minX) / res;
    const sy = ny - (vyMax - minY) / res;
    const sw = viewW / res;
    const sh = viewH / res;

    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.slamOffCanvas, sx, sy, sw, sh, 0, 0, w, h);

    const toPx = (wx: number) => ((wx - vxMin) / viewW) * w;
    const toPy = (wy: number) => ((vyMax - wy) / viewH) * h;

    // 1. İnce 1.0 m metrik ızgara & eksen işaretleri
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.08)';
    ctx.lineWidth = 1;
    ctx.font = 'bold 8px ui-monospace, monospace';
    ctx.fillStyle = 'rgba(71, 85, 105, 0.72)';
    const xTickStart = Math.ceil(vxMin);
    const xTickEnd = Math.floor(vxMin + viewW);
    for (let gx = xTickStart; gx <= xTickEnd; gx++) {
      const px = toPx(gx);
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
      ctx.fillText(`${gx}m`, px + 2, h - 4);
    }
    const yTickStart = Math.ceil(vyMax - viewH);
    const yTickEnd = Math.floor(vyMax);
    for (let gy = yTickStart; gy <= yTickEnd; gy++) {
      const py = toPy(gy);
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(w, py);
      ctx.stroke();
    }

    // 2. Aktif 63 noktalı ToF tarama ayak izi (robot önü x: -0.10..+0.30, y: ±0.15)
    const rx = st.basePos[0];
    const ry = st.basePos[1];
    const cy = Math.cos(ryaw);
    const syRot = Math.sin(ryaw);
    ctx.fillStyle = 'rgba(2, 132, 199, 0.14)';
    ctx.strokeStyle = 'rgba(2, 132, 199, 0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    const boxCorners = [
      [-0.10, -0.15],
      [0.30, -0.15],
      [0.30, 0.15],
      [-0.10, 0.15],
    ];
    for (let i = 0; i < 4; i++) {
      const lx = boxCorners[i][0];
      const ly = boxCorners[i][1];
      const wx = rx + cy * lx - syRot * ly;
      const wy = ry + syRot * lx + cy * ly;
      if (i === 0) ctx.moveTo(toPx(wx), toPy(wy));
      else ctx.lineTo(toPx(wx), toPy(wy));
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // 3. 5 Ön ToF ışını + Sol/Sağ yan ToF ışınları
    const rpx = toPx(rx);
    const rpy = toPy(ry);
    const fwdRays = this.renderer.getLastForwardRays();
    ctx.lineWidth = 1.25;
    for (let i = 0; i < fwdRays.length; i++) {
      const ray = fwdRays[i];
      const d = Math.min(ray.dist, 0.85);
      const ang = ryaw + ray.relAng;
      const ex = rx + Math.cos(ang) * d;
      const ey = ry + Math.sin(ang) * d;
      ctx.strokeStyle = d < 0.35 ? 'rgba(220, 38, 38, 0.78)' : 'rgba(2, 132, 199, 0.75)';
      ctx.beginPath();
      ctx.moveTo(rpx, rpy);
      ctx.lineTo(toPx(ex), toPy(ey));
      ctx.stroke();
    }
    const sidePairs: [number, number][] = [
      [Math.PI * 0.5, Math.min(this.lastTof.clearLeft, 0.85)],
      [-Math.PI * 0.5, Math.min(this.lastTof.clearRight, 0.85)],
    ];
    for (const [offAng, d] of sidePairs) {
      const ang = ryaw + offAng;
      const ex = rx + Math.cos(ang) * d;
      const ey = ry + Math.sin(ang) * d;
      ctx.strokeStyle = d < 0.25 ? 'rgba(217, 119, 6, 0.80)' : 'rgba(2, 132, 199, 0.45)';
      ctx.beginPath();
      ctx.moveTo(rpx, rpy);
      ctx.lineTo(toPx(ex), toPy(ey));
      ctx.stroke();
    }

    // 4. Canlı A* Kaçış / Devriye Rotası + Ara Hedef Noktası
    const path = this.navMazeMapper.getLastPath();
    const isSealed = this.navMazeMapper.lastSealed || this.navMazeSealed;
    if (path.len > 0) {
      ctx.strokeStyle = isSealed ? '#d97706' : '#059669';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(rpx, rpy);
      for (let i = 0; i < path.len; i++) {
        const cell = path.buf[i];
        const cix = Math.floor(cell / ny);
        const ciy = cell - cix * ny;
        const wx = minX + (cix + 0.5) * res;
        const wy = minY + (ciy + 0.5) * res;
        ctx.lineTo(toPx(wx), toPy(wy));
      }
      ctx.stroke();

      if (this.navMazeMapper.lastDetourActive) {
        const sxPx = toPx(this.navMazeMapper.lastSubgoalX);
        const syPx = toPy(this.navMazeMapper.lastSubgoalY);
        ctx.fillStyle = isSealed ? '#d97706' : '#059669';
        ctx.beginPath();
        ctx.arc(sxPx, syPx, 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 5. Nihai Hedef İşaretçisi
    if (this.targetSimPos) {
      const gx = toPx(this.targetSimPos.x);
      const gy = toPy(this.targetSimPos.y);
      ctx.strokeStyle = '#dc2626';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(gx, gy, 5.0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#ef4444';
      ctx.beginPath();
      ctx.arc(gx, gy, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 6. Robot Konum & Yön Oku
    ctx.save();
    ctx.translate(rpx, rpy);
    ctx.rotate(-ryaw);
    ctx.fillStyle = '#0f172a';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(6.5, 0);
    ctx.lineTo(-4.5, -4.2);
    ctx.lineTo(-2.5, 0);
    ctx.lineTo(-4.5, 4.2);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    if (this.slamModeTag) {
      const nextTag = isSealed
        ? '5CM · NO-EXIT'
        : this.navMazeMapper.lastDetourActive && path.len > 0
          ? '5CM · A* DETOUR'
          : '5CM · MAPPING';
      if (this.slamModeTag.textContent !== nextTag) {
        this.slamModeTag.textContent = nextTag;
      }
    }
    if (this.slamStatsVal) {
      this.slamStatsVal.textContent = `${knownCells} FREE · ${wallCells} WALL`;
    }
  }

  private drawWiredWhiteCharts(): void {
    const N = this.chartHistLen;

    const tel = this.telemetryChartCtx;
    if (tel) {
      const w = tel.canvas.width;
      const h = tel.canvas.height;
      tel.clearRect(0, 0, w, h);

      tel.strokeStyle = 'rgba(15, 23, 42, 0.08)';
      tel.lineWidth = 1;
      for (let g = 1; g < 4; g++) {
        const y = (h * g) / 4;
        tel.beginPath();
        tel.moveTo(0, y);
        tel.lineTo(w, y);
        tel.stroke();
      }

      // Peak Torque (0..3.0 Nm -> bottom..top)
      tel.strokeStyle = 'rgba(217, 119, 6, 0.72)';
      tel.lineWidth = 1.25;
      tel.beginPath();
      for (let i = 0; i < N; i++) {
        const idx = (this.chartHead + i) % N;
        const x = (i / (N - 1)) * w;
        const y = h - 4 - Math.min(1.0, this.torqueHist[idx] / 3.0) * (h - 8);
        if (i === 0) tel.moveTo(x, y);
        else tel.lineTo(x, y);
      }
      tel.stroke();

      // Commanded Vx (-0.4..+0.6 m/s)
      tel.strokeStyle = 'rgba(100, 116, 139, 0.75)';
      tel.setLineDash([3, 2]);
      tel.lineWidth = 1.25;
      tel.beginPath();
      for (let i = 0; i < N; i++) {
        const idx = (this.chartHead + i) % N;
        const x = (i / (N - 1)) * w;
        const norm = Math.max(0, Math.min(1, (this.cmdVxHist[idx] + 0.35) / 0.95));
        const y = h - 4 - norm * (h - 8);
        if (i === 0) tel.moveTo(x, y);
        else tel.lineTo(x, y);
      }
      tel.stroke();
      tel.setLineDash([]);

      // Actual Body Vx
      tel.strokeStyle = '#0284c7';
      tel.lineWidth = 1.8;
      tel.beginPath();
      for (let i = 0; i < N; i++) {
        const idx = (this.chartHead + i) % N;
        const x = (i / (N - 1)) * w;
        const norm = Math.max(0, Math.min(1, (this.vxHist[idx] + 0.35) / 0.95));
        const y = h - 4 - norm * (h - 8);
        if (i === 0) tel.moveTo(x, y);
        else tel.lineTo(x, y);
      }
      tel.stroke();
    }

    const gait = this.gaitChartCtx;
    if (gait) {
      const w = gait.canvas.width;
      const h = gait.canvas.height;
      gait.clearRect(0, 0, w, h);

      const rowH = (h - 4) / 6;
      const labels = ['L1', 'R1', 'L2', 'R2', 'L3', 'R3'];
      const labelW = 18;
      const plotW = w - labelW - 2;

      gait.font = 'bold 8px ui-monospace, monospace';
      gait.textBaseline = 'middle';
      for (let r = 0; r < 6; r++) {
        const yMid = 2 + r * rowH + rowH * 0.5;
        gait.fillStyle = '#475569';
        gait.fillText(labels[r], 1, yMid);

        gait.fillStyle = 'rgba(15, 23, 42, 0.06)';
        gait.fillRect(labelW, 2 + r * rowH + 1.5, plotW, rowH - 3);
      }

      const barW = Math.max(1.5, plotW / N);
      for (let i = 0; i < N; i++) {
        const idx = (this.chartHead + i) % N;
        const mask = this.contactHist[idx];
        const x = labelW + (i / N) * plotW;
        for (let r = 0; r < 6; r++) {
          if ((mask & (1 << r)) !== 0) {
            gait.fillStyle = r === 0 || r === 3 || r === 4 ? '#059669' : '#0284c7';
            gait.fillRect(x, 2 + r * rowH + 1.5, barW + 0.4, rowH - 3);
          }
        }
      }
    }
  }
}

// Uygulamayı Başlat
window.addEventListener('DOMContentLoaded', () => {
  const app = new SpiderWebDemoApp();
  app.start();
});
