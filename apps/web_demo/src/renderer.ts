import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { UsarEnvironmentLibrary } from './environment_library';
import type { TerrainOBB, UsarTerrainCourse } from './terrain';
import { configureDarkGlassMaterial, createDiagLedMaterial, createVisorLedMaterial, updateDiagLedMaterials, updateVisorLedMaterials } from './visor_leds';
import {
  CAMERA_CONTRACT,
  clampDt,
  sanitizeFinite,
} from '../../../packages/web/contracts/safety_switch_contract.ts';

export interface GeomMeshInfo {
  mesh: THREE.Object3D;
  geomId: number;
  bodyId: number;
  footHalo?: THREE.Mesh;
}

export interface LegKinematicRig {
  coxaMesh: THREE.Object3D;
  hipKnuckle: THREE.Object3D;
  thighGroup: THREE.Object3D;
  kneeKnuckle: THREE.Object3D;
  calfMesh: THREE.Object3D;
  footBall: THREE.Object3D;
  footHalo: THREE.Mesh;
  bodyIndices: [number, number, number, number]; // [yaw_link, hip_link, knee_link, foot_body]
}

export interface CustomLegBinding {
  pivotGroup?: THREE.Group;
  initialRot?: THREE.Euler;
  yawBone?: THREE.Bone;
  hipBone?: THREE.Bone;
  kneeBone?: THREE.Bone;
  initialYawRot?: THREE.Euler;
  initialHipRot?: THREE.Euler;
  initialKneeRot?: THREE.Euler;
}

/** Gercek CAD (build123d) skin'inde her bacagin 1:1 segment parcalari. */
export interface CadSkinLeg {
  coxa: THREE.Object3D;
  femur: THREE.Object3D;
  tibia: THREE.Object3D;
  coxaExtraYawZ: number;
}

export type SkinName = 'procedural' | 'robot_spider' | 'wolf_spider' | 'cad_real';


export class SimulationRenderer {
  public scene: THREE.Scene;
  public camera: THREE.PerspectiveCamera;
  public renderer: THREE.WebGLRenderer;
  public controls: OrbitControls;
  private sunLight!: THREE.DirectionalLight;
  private footWasContact: boolean[] = [false, false, false, false, false, false];
  private footFxPool: { mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial; age: number; maxAge: number; active: boolean }[] = [];
  private footFxCursor: number = 0;
  private lastRenderMs: number = performance.now();
  public robotGroup: THREE.Group;
  public footHaloGroup: THREE.Group;
  public customModelGroup: THREE.Group | null = null;
  public customLegBindings: CustomLegBinding[] = [];
  public geomMeshes: GeomMeshInfo[] = [];
  public mechaTorsoGroup: THREE.Group | null = null;
  public mechaLegs: LegKinematicRig[] = [];
  public dynamicDebrisMeshes: { bodyId: number; mesh: THREE.Object3D }[] = [];
  public heavyBallMesh: THREE.Group | null = null;
  public heavyBallBodyId: number = -1;
  public activeSkin: SkinName = 'cad_real';
  public customModelMinY: number = -0.368;

  // Gercek CAD Skin (cad/export_web_skin.py -> hexapod_cad_<preset>.glb & hexapod_cad_skin_<preset>.glb)
  public cadSkinGroup: THREE.Group | null = null;
  public cadActivePreset: 'compact' | 'pi5' = 'compact';
  private cadSkinTorso: THREE.Object3D | null = null;
  private cadSkinLegs: CadSkinLeg[] = [];
  private cadSkinCache: Map<'compact' | 'pi5', {
    group: THREE.Group;
    torso: THREE.Object3D;
    legs: CadSkinLeg[];
    len: { coxa: number; femur: number; tibia: number };
  }> = new Map();
  private cadSkinLoading: Promise<void> | null = null;
  private visorLedMats: Map<string, THREE.MeshStandardMaterial> = new Map();
  private diagLedMats: Map<string, THREE.MeshStandardMaterial> = new Map();
  private visorSpeedNorm: number = 0;
  private visorMode: string = 'walk';
  private visorStartMs: number = performance.now();
  private readonly cadTmp = {
    m: new THREE.Matrix4(),
    tx: new THREE.Vector3(), ty: new THREE.Vector3(), tz: new THREE.Vector3(),
    pC: new THREE.Vector3(), pH: new THREE.Vector3(), pK: new THREE.Vector3(), pF: new THREE.Vector3(),
    radial: new THREE.Vector3(), hinge: new THREE.Vector3(),
    x: new THREE.Vector3(), y: new THREE.Vector3(), z: new THREE.Vector3(),
    a: new THREE.Vector3(), b: new THREE.Vector3(), c: new THREE.Vector3(), o: new THREE.Vector3(),
  };
  public envLibrary: UsarEnvironmentLibrary = UsarEnvironmentLibrary.getInstance();
  public thermalTargets: THREE.Object3D[] = [];
  public currentPresetId: string = 'rocky_pathfinding_field';
  public blenderMeshTemplates: Map<string, THREE.Object3D> = new Map();
  private astarPathGroup: THREE.Group = new THREE.Group();

  private readonly UP_VECTOR = new THREE.Vector3(0, 1, 0);
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpRotMat = new THREE.Matrix4();
  private readonly tmpKnuckleMat = new THREE.Matrix4();
  private readonly tmpSegMat = new THREE.Matrix4();
  private readonly tmpPHip = new THREE.Vector3();
  private readonly tmpPKnee = new THREE.Vector3();
  private readonly tmpRadial = new THREE.Vector3();
  private readonly tmpHinge = new THREE.Vector3();
  private readonly tmpXAxis = new THREE.Vector3();
  private readonly tmpZAxis = new THREE.Vector3();
  private readonly forwardTofRaycaster = new THREE.Raycaster();
  private readonly forwardTofOrigin = new THREE.Vector3();
  private readonly forwardTofDir = new THREE.Vector3();

  // Extreme Parkour Vision & Navigation Elements (RGB + MLX90640 Thermal + 2.5D ToF Grid)
  public fpvCamera: THREE.PerspectiveCamera;
  public fpvRenderer: THREE.WebGLRenderer | null = null;
  private thermalCanvas: HTMLCanvasElement | null = null;
  private thermalCtx: CanvasRenderingContext2D | null = null;
  private thermalImgData: ImageData | null = null;
  private rgbSampleCanvas: HTMLCanvasElement | null = null;
  private rgbSampleCtx: CanvasRenderingContext2D | null = null;
  private thermalOffCanvas: HTMLCanvasElement | null = null;
  private thermalOffCtx: CanvasRenderingContext2D | null = null;
  private readonly tofOriginTmp = new THREE.Vector3();
  private readonly tofDirTmp = new THREE.Vector3();
  private readonly forwardTofLowerOrigin = new THREE.Vector3();
  private readonly dynamicObbScratch: TerrainOBB[] = [];
  private readonly followTargetTmp = new THREE.Vector3();
  private readonly followDeltaTmp = new THREE.Vector3();
  private readonly tmpProjVec = new THREE.Vector3();
  private tofVisualsEnabled: boolean = true;
  private tofVisualGroup: THREE.Group | null = null;
  private tofGridLines: THREE.LineSegments | null = null;
  private tofImpactDots: THREE.InstancedMesh | null = null;
  private tofLinePositions: Float32Array | null = null;
  private tofLineColors: Float32Array | null = null;
  private lastFwdRays: { relAng: number; dist: number }[] = [];
  private lastSideTof = { clearLeft: 1.0, clearRight: 1.0, clearCeil: 1.0, clearCeilAhead: 1.0 };
  private readonly gridThreePos = new Float32Array(63 * 3);
  private readonly gridThreeCol = new Float32Array(63 * 3);
  public targetMesh!: THREE.Mesh;
  public targetHalo!: THREE.Mesh;
  public targetBeacon!: THREE.Mesh;
  public groundMesh!: THREE.Mesh;
  public obstacleGroup: THREE.Group = new THREE.Group();
  public colliderGroup: THREE.Group = new THREE.Group();
  public obstacles: { mesh: THREE.Mesh; x: number; z: number; radius: number }[] = [];
  public rubbleCourseGroup: THREE.Group = new THREE.Group();
  public rubbleColliders: THREE.Object3D[] = [];
  public elevationDots!: THREE.InstancedMesh;
  public targetSimPos: { x: number; y: number } = { x: 4.80, y: 0.0 };
  public grabLine!: THREE.Line;
  public grabOrb!: THREE.Mesh;

  // Proving Ground Assets & PBR Materials
  public assetsLoaded: boolean = false;
  public stoneVariations: THREE.Object3D[] = [];
  private crackedConcreteMat!: THREE.MeshStandardMaterial;
  public sceneColliders: THREE.Object3D[] = [];
  private lastMujocoArgs: { model: any; data: any; mujoco: any } | null = null;
  private terrainCourse?: UsarTerrainCourse;

  private container: HTMLElement;
  private gltfLoader: GLTFLoader = new GLTFLoader();
  private ceilingRaycaster: THREE.Raycaster = new THREE.Raycaster();
  private dummyMatrix: THREE.Matrix4 = new THREE.Matrix4();
  private dummyColor: THREE.Color = new THREE.Color();
  private readonly boundResizeHandler = () => this.onWindowResize();

  constructor(containerId: string) {
    const container = document.getElementById(containerId);
    if (!container) throw new Error(`Container #${containerId} bulunamadı.`);
    this.container = container;

    // 1. Scene
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0e17);
    this.scene.fog = new THREE.FogExp2(0x0b0e17, 0.042);

    // 2. Camera (Robot ve Pist Genel Bakış Açısı)
    this.camera = new THREE.PerspectiveCamera(
      45,
      window.innerWidth / window.innerHeight,
      0.05,
      120
    );
    this.camera.position.set(2.4, 1.4, -1.0);

    // 3. Renderer
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.18;
    this.container.appendChild(this.renderer.domElement);

    // 4. Controls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.05;
    this.controls.enablePan = false;
    this.controls.minDistance = CAMERA_CONTRACT.minDistance;
    this.controls.maxDistance = CAMERA_CONTRACT.maxDistance;
    this.controls.maxPolarAngle = CAMERA_CONTRACT.maxPolarAngle;
    this.controls.target.set(0, 0.20, 1.2);

    // 5. Materials & Textures
    this.initMaterials();

    // 6. Lighting (IBL + Proving Ground Floodlights)
    this.setupLighting();

    // 7. Ground & Proving Ground Runway
    this.setupGround();
    this.setupFootstepFxPool();

    // 8. Robot & Ayak Temas Halka Gruplari
    this.robotGroup = new THREE.Group();
    this.scene.add(this.robotGroup);
    this.footHaloGroup = new THREE.Group();
    this.scene.add(this.footHaloGroup);

    // 9. Gövde Burnuna Gömülü cam_rgb_wide + MLX90640 Termal Sensör
    this.fpvCamera = new THREE.PerspectiveCamera(75, 244 / 112, CAMERA_CONTRACT.fpvNear, 40);
    this.visorCamera = new THREE.PerspectiveCamera(68, 1.0, 0.015, 50);
    this.mainFpvCamera = new THREE.PerspectiveCamera(
      68,
      window.innerWidth / window.innerHeight,
      CAMERA_CONTRACT.fpvNear,
      50
    );
    this.visorRenderTarget = new THREE.WebGLRenderTarget(96, 96, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
      stencilBuffer: false,
    });
    const fpvCanvas = document.getElementById('fpv-canvas') as HTMLCanvasElement;
    if (fpvCanvas) {
      this.fpvRenderer = new THREE.WebGLRenderer({ canvas: fpvCanvas, antialias: true, preserveDrawingBuffer: true });
      this.fpvRenderer.setSize(244, 112);
      this.fpvRenderer.setPixelRatio(1);
    }
    this.thermalCanvas = document.getElementById('thermal-canvas') as HTMLCanvasElement | null;
    if (this.thermalCanvas) {
      this.thermalCtx = this.thermalCanvas.getContext('2d');
    }
    this.rgbSampleCanvas = document.createElement('canvas');
    this.rgbSampleCanvas.width = 24;
    this.rgbSampleCanvas.height = 12;
    this.rgbSampleCtx = this.rgbSampleCanvas.getContext('2d', { willReadFrequently: true });

    // 10. Preload Real 3D GLTF Assets (Namaqualand Stones, Barriers, Modular Pipes)
    this.preloadEnvironmentAssets();

    // Resize handler
    window.addEventListener('resize', this.boundResizeHandler);
  }

  private setupLighting(): void {
    // 1. IBL Environment Map via RoomEnvironment & PMREMGenerator
    try {
      const pmrem = new THREE.PMREMGenerator(this.renderer);
      pmrem.compileCubemapShader();
      const room = new RoomEnvironment();
      const envMap = pmrem.fromScene(room).texture;
      this.scene.environment = envMap;
      room.dispose();
      pmrem.dispose();
    } catch (e) {
      console.warn('[Renderer] RoomEnvironment başlatılamadı:', e);
    }

    // 2. Proving Ground Ana Güneş / Stüdyo Anahtarı Işığı (Robotu dar kadrajla takip eden jilet gibi gölgeler)
    const sunLight = new THREE.DirectionalLight(0xfff6ec, 2.5);
    sunLight.position.set(3.5, 7.0, 2.5);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.width = 2048;
    sunLight.shadow.mapSize.height = 2048;
    sunLight.shadow.camera.near = 0.5;
    sunLight.shadow.camera.far = 22;
    sunLight.shadow.camera.left = -2.4;
    sunLight.shadow.camera.right = 2.4;
    sunLight.shadow.camera.top = 2.4;
    sunLight.shadow.camera.bottom = -2.4;
    sunLight.shadow.bias = -0.0002;
    sunLight.shadow.normalBias = 0.006;
    this.scene.add(sunLight);
    this.scene.add(sunLight.target);
    this.sunLight = sunLight;

    // 3. Gökyüzü / Zemin Yumuşak Yansıma Işığı
    const hemiLight = new THREE.HemisphereLight(0xb8d0f0, 0x141926, 0.72);
    this.scene.add(hemiLight);

    // 4. Stüdyo Rim / Dolgu Işığı
    const fillLight = new THREE.DirectionalLight(0x7dd3fc, 0.55);
    fillLight.position.set(-6, 8, -4);
    this.scene.add(fillLight);

    // 5. Test Sahası 4 Köşe Aydınlatma Kuleleri
    this.createArenaFloodlights();
  }

  private createArenaFloodlights(): void {
    const mastPositions = [
      [-3.4, -2.5],
      [3.4, -2.5],
      [-3.4, 10.5],
      [3.4, 10.5],
    ];

    const mastMat = new THREE.MeshStandardMaterial({
      color: 0x1f2937,
      metalness: 0.85,
      roughness: 0.25,
    });
    const lampHeadMat = new THREE.MeshStandardMaterial({
      color: 0x374151,
      metalness: 0.7,
      roughness: 0.3,
    });
    const basePlinthMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      metalness: 0.15,
      roughness: 0.85,
    });
    const collarWarnMat = new THREE.MeshStandardMaterial({
      color: 0xfacc15,
      metalness: 0.2,
      roughness: 0.45,
    });
    const ledMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
    });

    for (const [mx, mz] of mastPositions) {
      const mastGroup = new THREE.Group();

      // Beton Direk Kaidesi + Sarı İkaz Yakası
      const plinth = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.28, 0.42), basePlinthMat);
      plinth.position.y = 0.14;
      plinth.castShadow = true;
      plinth.receiveShadow = true;
      mastGroup.add(plinth);

      const collar = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.045, 0.44), collarWarnMat);
      collar.position.y = 0.26;
      mastGroup.add(collar);

      // Dikey Çelik Direk
      const poleGeo = new THREE.CylinderGeometry(0.045, 0.065, 3.8, 12);
      const pole = new THREE.Mesh(poleGeo, mastMat);
      pole.position.y = 1.9;
      pole.castShadow = true;
      mastGroup.add(pole);

      // Üst Braket ve LED Projektör Başlığı
      const headGeo = new THREE.BoxGeometry(0.35, 0.16, 0.22);
      const head = new THREE.Mesh(headGeo, lampHeadMat);
      head.position.set(0, 3.8, 0);
      head.lookAt(0, 0.5, 4.0); // Pist merkezine doğru eğik açılı bakış
      mastGroup.add(head);

      const ledGeo = new THREE.PlaneGeometry(0.30, 0.12);
      const led = new THREE.Mesh(ledGeo, ledMat);
      led.position.set(0, 0, 0.115);
      head.add(led);

      // Projektör Aydınlatması
      const pLight = new THREE.PointLight(0xfff5ea, 1.6, 14, 1.8);
      pLight.position.set(0, 3.7, 0);
      mastGroup.add(pLight);

      mastGroup.position.set(mx, 0, mz);
      this.scene.add(mastGroup);
    }
  }

  private initMaterials(): void {
    // Temiz Stüdyo Mat Zemin (Fotoğrafik doku gürültüsü yok, göz yormayan yüzey)
    this.crackedConcreteMat = new THREE.MeshStandardMaterial({
      color: 0x1b2230,
      roughness: 0.78,
      metalness: 0.10,
    });
  }

  private setupFootstepFxPool(): void {
    const ringGeo = new THREE.RingGeometry(0.012, 0.022, 24);
    ringGeo.rotateX(-Math.PI / 2);
    for (let i = 0; i < 12; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      const mesh = new THREE.Mesh(ringGeo, mat);
      mesh.visible = false;
      mesh.position.set(0, 0.004, 0);
      this.scene.add(mesh);
      this.footFxPool.push({ mesh, mat, age: 0, maxAge: 0.45, active: false });
    }
  }

  private spawnFootstepRipple(x: number, y: number, z: number): void {
    if (!this.footFxPool.length) return;
    const item = this.footFxPool[this.footFxCursor % this.footFxPool.length];
    this.footFxCursor = (this.footFxCursor + 1) % this.footFxPool.length;
    item.mesh.position.set(x, Math.max(0.0035, y), z);
    item.mesh.scale.set(0.6, 1, 0.6);
    item.mat.opacity = 0.30;
    item.mesh.visible = true;
    item.age = 0;
    item.active = true;
  }

  private updateFootstepFx(dt: number): void {
    for (let i = 0; i < this.footFxPool.length; i++) {
      const item = this.footFxPool[i];
      if (!item.active) continue;
      item.age += dt;
      const t = item.age / item.maxAge;
      if (t >= 1.0) {
        item.active = false;
        item.mesh.visible = false;
        item.mat.opacity = 0;
        continue;
      }
      const easeOut = 1.0 - Math.pow(1.0 - t, 3);
      const scale = 0.65 + easeOut * 2.85;
      item.mesh.scale.set(scale, 1, scale);
      item.mat.opacity = 0.30 * (1.0 - t) * (1.0 - t);
    }
  }

  private setupGround(): void {
    // 1. Temiz Stüdyo Laboratuvar Zemin Düzlemi (Dokudan arındırılmış sakin mat zemin)
    const groundGeo = new THREE.PlaneGeometry(60, 60);
    const ground = new THREE.Mesh(groundGeo, this.crackedConcreteMat);
    ground.name = 'ground_tile';
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = 0.0;
    ground.receiveShadow = true;
    this.scene.add(ground);
    this.groundMesh = ground;

    // İnce Mühendislik Zemin Izgarası (50 cm aralık, göz yormayan düşük kontrast)
    const studioGrid = new THREE.GridHelper(40, 80, 0x222b3d, 0x161c28);
    (studioGrid.material as THREE.Material).transparent = true;
    (studioGrid.material as THREE.Material).opacity = 0.48;
    studioGrid.position.y = 0.001;
    this.scene.add(studioGrid);

    // Pist Zemin Kalibrasyon & Metrik Mesafe Çizgileri
    this.setupArenaFloorMarkings();

    // Obstacles Container
    this.scene.add(this.obstacleGroup);
    this.scene.add(this.colliderGroup);
    this.colliderGroup.visible = false;
    this.scene.add(this.rubbleCourseGroup);
    this.astarPathGroup.name = 'astar_path_ribbon_group';
    this.scene.add(this.astarPathGroup);

    // Target Orb & Waypoint Hologram
    this.setupTargetVisual();

    // Dinamik 3.5 kg Ağır Darbe Topu (Heavy Cannonball)
    this.setupHeavyBallVisual();

    // 63-Noktalı 2.5D ToF Yükseklik Izgarası Görseli
    this.setupElevationGridVisual();
  }

  private setupArenaFloorMarkings(): void {
    const cw = 1024;
    const ch = 2048;
    const canvas = document.createElement('canvas');
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, cw, ch);

    const worldW = 3.7;
    const worldH = 8.2;
    const centerZ = 2.8;
    const zToPy = (wz: number) => (0.5 - (wz - centerZ) / worldH) * ch;
    const xToPx = (wx: number) => (0.5 - wx / worldW) * cw;

    const laneL = xToPx(1.56);
    const laneR = xToPx(-1.56);

    // 1. İnce şerit sınır çizgileri (düz, yormayan cyan/slate hat)
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.28)';
    ctx.lineWidth = 4;
    for (const bx of [xToPx(1.60), xToPx(-1.60)]) {
      ctx.beginPath();
      ctx.moveTo(bx, 40);
      ctx.lineTo(bx, ch - 40);
      ctx.stroke();
    }

    // 2. İnce merkez kılavuz çizgisi (simY = 0)
    const midX = xToPx(0);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 2;
    ctx.setLineDash([28, 28]);
    ctx.beginPath();
    ctx.moveTo(midX, zToPy(-0.8));
    ctx.lineTo(midX, zToPy(6.3));
    ctx.stroke();
    ctx.setLineDash([]);

    // 3. Metrik Mesafe Çizgileri (0M .. 6M)
    ctx.font = 'bold 24px ui-monospace, monospace';
    for (let m = 0; m <= 6; m++) {
      const py = zToPy(m);
      ctx.strokeStyle = m === 0 ? 'rgba(56, 189, 248, 0.48)' : 'rgba(148, 163, 184, 0.20)';
      ctx.lineWidth = m === 0 ? 3 : 2;
      ctx.beginPath();
      ctx.moveTo(laneL + 16, py);
      ctx.lineTo(laneR - 16, py);
      ctx.stroke();

      ctx.fillStyle = m === 0 ? '#38bdf8' : 'rgba(203, 213, 225, 0.55)';
      ctx.fillText(`${m}.0 M`, laneR - 110, py - 10);
      ctx.fillText(`${m}.0 M`, laneL + 22, py - 10);
    }

    // 4. Başlangıç Kalibrasyon Hedef Dairesi (SPAWN @ 0,0)
    const spawnPy = zToPy(0);
    const radiusPx = (0.34 / worldW) * cw;
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(midX, spawnPy, radiusPx, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = 'rgba(56, 189, 248, 0.85)';
    ctx.font = 'bold 22px ui-monospace, monospace';
    ctx.fillText('SPAWN // 1:1 CAD', midX - 105, spawnPy + radiusPx + 32);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());

    const decalGeo = new THREE.PlaneGeometry(worldW, worldH);
    const decalMat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
    });
    const decal = new THREE.Mesh(decalGeo, decalMat);
    decal.name = 'arena_floor_markings';
    decal.rotation.order = 'YXZ';
    decal.rotation.set(-Math.PI / 2, Math.PI, 0);
    decal.position.set(0, 0.0025, centerZ);
    this.scene.add(decal);
  }

  private disposeObjectTree(
    root: THREE.Object3D,
    protectedGeoms?: Set<THREE.BufferGeometry>,
    protectedMats?: Set<THREE.Material>
  ): void {
    const disposedGeoms = new Set<THREE.BufferGeometry>();
    const disposedMats = new Set<THREE.Material>();
    const texKeys = ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'aoMap', 'alphaMap'];

    const disposeMat = (m: THREE.Material) => {
      if (!m || protectedMats?.has(m) || disposedMats.has(m)) return;
      disposedMats.add(m);
      const anyMat = m as any;
      for (const tk of texKeys) {
        if (anyMat[tk] && typeof anyMat[tk].dispose === 'function') {
          anyMat[tk].dispose();
        }
      }
      m.dispose();
    };

    root.traverse((child) => {
      const renderObj = child as THREE.Mesh | THREE.Line | THREE.InstancedMesh;
      const geom = renderObj.geometry;
      if (geom && !protectedGeoms?.has(geom) && !disposedGeoms.has(geom)) {
        disposedGeoms.add(geom);
        geom.dispose();
      }
      const mat = renderObj.material;
      if (Array.isArray(mat)) {
        for (const m of mat) disposeMat(m);
      } else if (mat) {
        disposeMat(mat);
      }
    });
  }

  public async preloadEnvironmentAssets(): Promise<void> {
    try {
      console.log('[Renderer] Parkur taş modelleri (fiziksel engel için) yükleniyor...');

      const stoneMat = new THREE.MeshStandardMaterial({
        color: 0x3b4658,
        roughness: 0.88,
        metalness: 0.06,
      });

      // Yalnızca gerçek MuJoCo fiziksel 'pebble' engellerinin görseli için taş modellerini yükle
      try {
        const stonesGltf = await this.gltfLoader.loadAsync('/assets/models/namaqualand_stones_01/namaqualand_stones_01_1k.gltf');
        const sScene = stonesGltf.scene;
        for (const prev of this.stoneVariations) {
          this.disposeObjectTree(prev);
        }
        this.stoneVariations = [];

        for (const k of ['namaqualand_stones_01_a', 'namaqualand_stones_01_b', 'namaqualand_stones_01_c', 'namaqualand_stones_01_d', 'namaqualand_stones_01_e']) {
          const m = sScene.getObjectByName(k) as THREE.Mesh;
          if (m && m.isMesh) {
            const geom = m.geometry.clone();
            geom.computeBoundingBox();
            const bb = geom.boundingBox!;
            const cx = (bb.max.x + bb.min.x) / 2;
            const cz = (bb.max.z + bb.min.z) / 2;
            const minY = bb.min.y;
            geom.translate(-cx, -minY, -cz);
            geom.computeVertexNormals();

            const normalizedMesh = new THREE.Mesh(geom, stoneMat);
            normalizedMesh.castShadow = true;
            normalizedMesh.receiveShadow = true;

            const nativeWidth = Math.max(bb.max.x - bb.min.x, bb.max.z - bb.min.z);
            const nativeHeight = bb.max.y - bb.min.y;
            normalizedMesh.userData = { nativeWidth, nativeHeight };
            this.stoneVariations.push(normalizedMesh);
          }
        }
        // Ham GLTF sahnesi ve kullanılmayan 1K kaplamalarını hemen serbest bırak
        this.disposeObjectTree(sScene);
      } catch (stErr) {
        console.warn('[Renderer] Taş modelleri yüklenemedi:', stErr);
      }

      // Blender PBR arazi kiti (walk_terrain_kit.glb — gömülü baked PBR materyalleri korunur)
      try {
        const kitGltf = await this.gltfLoader.loadAsync('/assets/terrain_blender/walk_terrain_kit.glb');
        for (const prev of this.blenderMeshTemplates.values()) {
          this.disposeObjectTree(prev);
        }
        this.blenderMeshTemplates.clear();

        const expectedNames = [
          'rock_boulder_a',
          'rock_boulder_b',
          'rock_slab_c',
          'brick_clay_chipped',
          'brick_cinder_cracked',
          'slab_fractured_a',
        ];
        for (const name of expectedNames) {
          const found = kitGltf.scene.getObjectByName(name);
          if (found) {
            const tpl = found.clone(true);
            tpl.position.set(0, 0, 0);
            tpl.rotation.set(0, 0, 0);
            tpl.scale.set(1, 1, 1);
            tpl.traverse((c) => {
              if ((c as THREE.Mesh).isMesh) {
                c.castShadow = true;
                c.receiveShadow = true;
              }
            });
            this.blenderMeshTemplates.set(name, tpl);
          }
        }
        console.log(
          `[Renderer] Blender PBR terrain kit yüklendi (${this.blenderMeshTemplates.size}/${expectedNames.length} mesh).`
        );
      } catch (kitErr) {
        console.warn('[Renderer] Blender PBR terrain kit (walk_terrain_kit.glb) yüklenemedi, fallback aktif:', kitErr);
      }

      this.assetsLoaded = true;
      console.log(`[Renderer] Varlıklar yüklendi (${this.stoneVariations.length} normalize taş, ${this.blenderMeshTemplates.size} Blender PBR mesh).`);

      this.envLibrary.setExternalAssets({
        stoneVariations: this.stoneVariations,
        blenderMeshTemplates: this.blenderMeshTemplates,
      });

      // MuJoCo modeli hazırsa sahneyi güncelle
      if (this.lastMujocoArgs) {
        this.syncObstaclesFromMujoco(this.lastMujocoArgs.model, this.lastMujocoArgs.data, this.lastMujocoArgs.mujoco);
      } else {
        this.setupObstacles();
      }
    } catch (err) {
      console.error('[Renderer] Varlık yükleme sürecinde hata:', err);
    }
  }

  private clearObstacleGroup(): void {
    this.disposeObjectTree(this.obstacleGroup);
    this.disposeObjectTree(this.colliderGroup);
    while (this.obstacleGroup.children.length > 0) {
      this.obstacleGroup.remove(this.obstacleGroup.children[0]);
    }
    while (this.colliderGroup.children.length > 0) {
      this.colliderGroup.remove(this.colliderGroup.children[0]);
    }
    this.obstacles = [];
    this.rubbleColliders = [];
    this.sceneColliders = [];
    this.dynamicDebrisMeshes = [];
  }

  public setTerrainCourse(terrainCourse: UsarTerrainCourse): void {
    this.terrainCourse = terrainCourse;
    if (this.currentPresetId) {
      this.loadEnvironmentPreset(this.currentPresetId, terrainCourse);
    }
  }

  public loadEnvironmentPreset(
    presetId: string,
    terrainCourse?: UsarTerrainCourse
  ): { targetPos: { x: number; y: number } } {
    this.currentPresetId = presetId;
    const activeTerrain = terrainCourse ?? this.terrainCourse;
    if (activeTerrain) {
      activeTerrain.clear();
    }
    this.sceneColliders = [];
    const res = this.envLibrary.populateEnvironment(
      presetId,
      this.rubbleCourseGroup,
      this.sceneColliders,
      activeTerrain
    );
    this.thermalTargets = res.thermalTargets;
    this.dynamicDebrisMeshes = res.dynamicObjects.map((mesh) => ({ bodyId: -1, mesh }));
    this.updateTargetVisual(res.targetPos.x, res.targetPos.y);
    return res;
  }

  /**
   * MuJoCo fizik modeli başlatıldığında Three.js sahnesini senkronize eder.
   * Tüm statik ve parkur engelleri UsarEnvironmentLibrary modüler kütüphanesinden yönetilir.
   */
  public syncObstaclesFromMujoco(model: any, data: any, mujoco: any): void {
    if (!model || !data) return;
    this.lastMujocoArgs = { model, data, mujoco };
    this.lastPoseData = data;
    if (mujoco) {
      try {
        this.heavyBallBodyId = mujoco.mj_name2id(model, 1, 'heavy_cannonball');
      } catch {
        this.heavyBallBodyId = -1;
      }
    } else {
      this.heavyBallBodyId = -1;
    }

    this.clearObstacleGroup();

    // Dinamik Fiziksel Tuğlalar & Çakıl Taşları (Freejoint Rigid Bodies)
    this.buildDynamicDebrisVisuals();

    // Modüler Çevre Kütüphanesini Aktifleştir
    this.loadEnvironmentPreset(this.currentPresetId);

    console.log(`[Renderer] USAR parkur varlıkları hazır! (${this.currentPresetId})`);
  }

  private setupObstacles(): void {
    this.clearObstacleGroup();
    this.buildDynamicDebrisVisuals();
    this.loadEnvironmentPreset(this.currentPresetId);
  }

  private buildDynamicDebrisVisuals(): void {
    // Mevcut dinamik mesh'leri temizle
    for (const d of this.dynamicDebrisMeshes) {
      if (d.mesh.parent) {
        d.mesh.parent.remove(d.mesh);
      }
    }
    this.dynamicDebrisMeshes = [];
  }

  private setupTargetVisual(): void {
    const targetGeo = new THREE.SphereGeometry(0.12, 24, 24);
    const targetMat = new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0xdc2626,
      emissiveIntensity: 0.85,
      roughness: 0.2,
      metalness: 0.5,
    });
    this.targetMesh = new THREE.Mesh(targetGeo, targetMat);
    this.targetMesh.castShadow = true;
    this.scene.add(this.targetMesh);

    const haloGeo = new THREE.RingGeometry(0.18, 0.26, 32);
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
    });
    this.targetHalo = new THREE.Mesh(haloGeo, haloMat);
    this.targetHalo.rotation.x = -Math.PI / 2;
    this.targetHalo.position.y = 0.02;
    this.scene.add(this.targetHalo);

    // Holografik Hedef Işın Sütunu (Vertical Target Beacon Beam)
    const beamGeo = new THREE.CylinderGeometry(0.025, 0.025, 3.5, 16);
    const beamMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.35,
      blending: THREE.AdditiveBlending,
    });
    this.targetBeacon = new THREE.Mesh(beamGeo, beamMat);
    this.targetBeacon.position.y = 1.75;
    this.scene.add(this.targetBeacon);

    this.updateTargetVisual(this.targetSimPos.x, this.targetSimPos.y);

    // Sanal El (Mouse Grab & Lift) Görseli
    const grabGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0.3, 0),
    ]);
    const grabMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.9,
    });
    this.grabLine = new THREE.Line(grabGeo, grabMat);
    this.grabLine.visible = false;
    this.grabLine.frustumCulled = false;
    this.scene.add(this.grabLine);

    const orbGeo = new THREE.SphereGeometry(0.045, 16, 16);
    const orbMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.85,
    });
    this.grabOrb = new THREE.Mesh(orbGeo, orbMat);
    this.grabOrb.visible = false;
    this.scene.add(this.grabOrb);
  }

  public setupHeavyBallVisual(): void {
    if (this.heavyBallMesh) {
      this.disposeObjectTree(this.heavyBallMesh);
      this.scene.remove(this.heavyBallMesh);
    }

    const group = new THREE.Group();
    group.name = 'heavy_cannonball_group';

    const r = 0.045; // 4.5 cm yarıçap (9 cm çap, 1.35 kg Mini-Spider ölçeği)
    // 1. Ana Döküm Çelik Küre (Cast Iron Heavy Sphere)
    const sphereGeo = new THREE.SphereGeometry(r, 24, 24);
    const sphereMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      metalness: 0.95,
      roughness: 0.28,
    });
    const sphere = new THREE.Mesh(sphereGeo, sphereMat);
    sphere.castShadow = true;
    sphere.receiveShadow = true;
    group.add(sphere);

    // 2. Tehlike / Yüksek Enerji Ekvator Halkası (Hazard Ring)
    const ringGeo = new THREE.TorusGeometry(r + 0.002, 0.007, 8, 32);
    const ringMat = new THREE.MeshStandardMaterial({
      color: 0xf43f5e,
      emissive: 0x9f1239,
      emissiveIntensity: 0.8,
      metalness: 0.4,
      roughness: 0.3,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = Math.PI / 2;
    group.add(ring);

    // 3. Çelik Güçlendirme Dikişleri
    const seamGeo = new THREE.TorusGeometry(r + 0.002, 0.005, 8, 32);
    const seamMat = new THREE.MeshStandardMaterial({
      color: 0xfbbf24,
      metalness: 0.8,
      roughness: 0.4,
    });
    const seam = new THREE.Mesh(seamGeo, seamMat);
    group.add(seam);

    // Başlangıçta robotun sağ tarafında parkur dışında dursun (simX = 0.45, simY = -0.68, simZ = 0.045)
    group.position.set(0.68, 0.045, 0.45);
    this.scene.add(group);
    this.heavyBallMesh = group;
  }

  public updateGrabVisual(
    active: boolean,
    torsoSimPos?: [number, number, number],
    targetSimPos?: [number, number, number]
  ): void {
    if (!this.grabLine || !this.grabOrb) return;
    if (!active || !torsoSimPos || !targetSimPos) {
      this.grabLine.visible = false;
      this.grabOrb.visible = false;
      return;
    }
    this.grabLine.visible = true;
    this.grabOrb.visible = true;
    const posAttr = this.grabLine.geometry.getAttribute('position') as THREE.BufferAttribute;
    posAttr.setXYZ(0, -torsoSimPos[1], torsoSimPos[2], torsoSimPos[0]);
    posAttr.setXYZ(1, -targetSimPos[1], targetSimPos[2], targetSimPos[0]);
    posAttr.needsUpdate = true;
    this.grabOrb.position.set(-targetSimPos[1], targetSimPos[2], targetSimPos[0]);
  }

  public getVisualTerrainHeight(_simX: number, _simY: number): number {
    // USAR Pürüzsüz Temiz Zemin: Taban seviyesi 0.0m
    return 0.0;
  }

  public updateTargetVisual(simX: number, simY: number): void {
    this.targetSimPos = { x: simX, y: simY };
    const visX = -simY;
    const visZ = simX;
    const baseH = this.getVisualTerrainHeight(simX, simY);
    if (this.targetMesh) {
      this.targetMesh.position.set(visX, baseH + 0.20, visZ);
    }
    if (this.targetHalo) {
      this.targetHalo.position.set(visX, baseH + 0.015, visZ);
    }
    if (this.targetBeacon) {
      this.targetBeacon.position.set(visX, baseH + 1.75, visZ);
    }
  }

  /**
   * 2D A* yolunu zemin/engel yüksekliğinin hemen üzerinde parlayan 3D şerit + ara nokta işaretçileri olarak çizer.
   */
  public updateAStarPathVisual(
    points: ReadonlyArray<{ x: number; y: number }>,
    terrainCourse?: UsarTerrainCourse
  ): void {
    this.disposeObjectTree(this.astarPathGroup);
    while (this.astarPathGroup.children.length > 0) {
      this.astarPathGroup.remove(this.astarPathGroup.children[0]);
    }

    if (!points || points.length < 2) return;

    const course = terrainCourse ?? this.terrainCourse;
    const pts3: THREE.Vector3[] = [];
    for (const p of points) {
      const gz = course ? course.getTerrainHeight(p.x, p.y) : 0.0;
      const safeZ = Number.isFinite(gz) ? Math.max(0.0, gz) : 0.0;
      pts3.push(new THREE.Vector3(-p.y, safeZ + 0.018, p.x));
    }

    // Crisp glowing 3D tube ribbon along the smoothed polyline
    const pathCurve = new THREE.CurvePath<THREE.Vector3>();
    for (let i = 0; i < pts3.length - 1; i++) {
      if (pts3[i].distanceToSquared(pts3[i + 1]) > 1e-6) {
        pathCurve.add(new THREE.LineCurve3(pts3[i], pts3[i + 1]));
      }
    }
    if (pathCurve.curves.length > 0) {
      const segs = Math.max(12, Math.min(120, pts3.length * 6));
      const tubeGeo = new THREE.TubeGeometry(pathCurve, segs, 0.008, 6, false);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.90,
        depthWrite: false,
      });
      const tube = new THREE.Mesh(tubeGeo, tubeMat);
      tube.renderOrder = 2;
      this.astarPathGroup.add(tube);
    }

    // Glowing waypoint markers at each smoothed path vertex
    const markerGeo = new THREE.SphereGeometry(0.018, 12, 12);
    const markerMat = new THREE.MeshBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.95,
    });
    for (let i = 1; i < pts3.length; i++) {
      const m = new THREE.Mesh(markerGeo, markerMat);
      m.position.copy(pts3[i]);
      m.position.y += 0.004;
      m.renderOrder = 3;
      this.astarPathGroup.add(m);
    }
  }

  private setupElevationGridVisual(): void {
    // 63 Noktalı 2.5D Algı Izgarası (VL53L5CX ToF Eşdeğeri: Yassı Diskler + Tel Kafes + Frustum Işınları)
    const elevGeo = new THREE.CylinderGeometry(0.0055, 0.0055, 0.002, 12);
    const elevMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.92,
    });
    this.elevationDots = new THREE.InstancedMesh(elevGeo, elevMat, 63);
    this.elevationDots.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.elevationDots.frustumCulled = false;

    // 9x7 Grid Tel Kafes (54 + 56) + 64 Gerçek -15° Ön ToF Konisi + 5 SLAM Yatay + 2 Yan + 2 Tavan = 183 Segment
    const segCount = 54 + 56 + 64 + 5 + 2 + 2;
    const vertCount = segCount * 2;
    this.tofLinePositions = new Float32Array(vertCount * 3);
    this.tofLineColors = new Float32Array(vertCount * 3);

    const lineGeo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(this.tofLinePositions, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const colAttr = new THREE.BufferAttribute(this.tofLineColors, 3);
    colAttr.setUsage(THREE.DynamicDrawUsage);
    lineGeo.setAttribute('position', posAttr);
    lineGeo.setAttribute('color', colAttr);

    const lineMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.34,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.tofGridLines = new THREE.LineSegments(lineGeo, lineMat);
    this.tofGridLines.frustumCulled = false;

    const hitDotGeo = new THREE.SphereGeometry(0.0034, 8, 8);
    const hitDotMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.tofImpactDots = new THREE.InstancedMesh(hitDotGeo, hitDotMat, 64);
    this.tofImpactDots.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.tofImpactDots.frustumCulled = false;

    this.tofVisualGroup = new THREE.Group();
    this.tofVisualGroup.add(this.elevationDots);
    this.tofVisualGroup.add(this.tofGridLines);
    this.tofVisualGroup.add(this.tofImpactDots);
    this.tofVisualGroup.visible = this.tofVisualsEnabled;
    this.scene.add(this.tofVisualGroup);
  }

  public setTofVisualsEnabled(enabled: boolean): void {
    this.tofVisualsEnabled = enabled;
    if (this.tofVisualGroup) {
      this.tofVisualGroup.visible = enabled;
    }
  }

  public toggleTofVisuals(): boolean {
    this.setTofVisualsEnabled(!this.tofVisualsEnabled);
    return this.tofVisualsEnabled;
  }

  public isTofVisualsEnabled(): boolean {
    return this.tofVisualsEnabled;
  }

  public getLastForwardRays(): ReadonlyArray<{ relAng: number; dist: number }> {
    return this.lastFwdRays;
  }

  /**
   * Üst Beyin Görsel Navigasyonu (cam_rgb_wide + MLX90640 32×24 IR Termal + VL53L8CX ToF):
   * - MLX90640 Termal matrisi (#thermal-canvas) Ironbow renk haritasıyla gerçek zamanlı çizer.
   * - Termal kapsül/kazazede kameranın 45° IR görüş alanındaysa açı ve mesafe kilidi üretir.
   * - cam_rgb_wide piksellerinin sol/sağ alt kadran kontrast/parlaklık farkı + yan ToF ile kaçınma direksiyonu hesaplar.
   */
  public updateThermalAndVisualNav(
    simPos: [number, number, number] | Float64Array | number[],
    simYaw: number,
    tof: { clearLeft: number; clearRight: number; clearCeil: number }
  ): {
    thermalDetected: boolean;
    thermalBearingRad: number;
    thermalDistM: number;
    visualAvoidSteer: number;
    frontClearanceScore: number;
  } {
    let thermalDetected = false;
    let thermalBearingRad = 0.0;
    let thermalDistM = 99.0;
    let bestScreenX = 0.5;
    let bestScreenY = 0.5;

    // 1. MLX90640 Termal Hedef Tespiti (45° HFOV ≈ ±0.40 rad)
    this.syncVisorCameras(simPos, simYaw);
    this.fpvCamera.updateMatrixWorld();
    for (const target of this.thermalTargets) {
      target.getWorldPosition(this.tmpVecA);
      const tSimX = this.tmpVecA.z;
      const tSimY = -this.tmpVecA.x;
      const dx = tSimX - simPos[0];
      const dy = tSimY - simPos[1];
      const dist = Math.hypot(dx, dy);
      let relAngle = Math.atan2(dy, dx) - simYaw;
      relAngle = Math.atan2(Math.sin(relAngle), Math.cos(relAngle));

      this.tmpProjVec.copy(this.tmpVecA).project(this.fpvCamera);
      const inFrustum =
        this.tmpProjVec.z > 0 &&
        this.tmpProjVec.z < 1 &&
        Math.abs(this.tmpProjVec.x) <= 0.95 &&
        Math.abs(this.tmpProjVec.y) <= 0.95;

      if (inFrustum && dist < thermalDistM && dist < 8.0) {
        thermalDetected = true;
        thermalDistM = dist;
        thermalBearingRad = relAngle;
        bestScreenX = 0.5 * (this.tmpProjVec.x + 1.0);
        bestScreenY = 0.5 * (1.0 - this.tmpProjVec.y);
      }
    }

    // 2. MLX90640 32×24 (64×48 canvas) Ironbow Termal Görüntü Sentezi
    if (this.thermalCtx && this.thermalCanvas) {
      const w = 32;
      const h = 24;
      const ctx = this.thermalCtx;
      if (!this.thermalImgData) {
        this.thermalImgData = ctx.createImageData(w, h);
      }
      const img = this.thermalImgData;
      const data = img.data;
      const tNow = performance.now() * 0.004;
      const cx = bestScreenX * w;
      const cy = bestScreenY * h;
      const sigma = thermalDetected ? Math.max(1.4, 5.2 / Math.max(thermalDistM, 0.5)) : 1.0;
      const inv2Sig2 = 1.0 / (2.0 * sigma * sigma);

      for (let py = 0; py < h; py++) {
        for (let px = 0; px < w; px++) {
          const baseHeat = 0.16 + 0.05 * (py / h) + 0.03 * Math.sin(px * 0.7 + py * 0.5 + tNow);
          let hot = 0.0;
          if (thermalDetected) {
            const d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
            hot = 0.85 * Math.exp(-d2 * inv2Sig2);
          }
          const v = Math.max(0.0, Math.min(1.0, baseHeat + hot));
          // Ironbow pseudo-color
          const r = Math.min(255, Math.floor(v < 0.4 ? v * 280 : 112 + (v - 0.4) * 238));
          const g = Math.min(255, Math.floor(v < 0.5 ? v * 70 : (v - 0.5) * 460));
          const b = Math.min(255, Math.floor(v < 0.35 ? 30 + v * 320 : Math.max(0, 142 - (v - 0.35) * 220)));
          const idx = (py * w + px) * 4;
          data[idx] = r;
          data[idx + 1] = g;
          data[idx + 2] = b;
          data[idx + 3] = 255;
        }
      }
      if (!this.thermalOffCanvas) {
        this.thermalOffCanvas = document.createElement('canvas');
        this.thermalOffCanvas.width = w;
        this.thermalOffCanvas.height = h;
        this.thermalOffCtx = this.thermalOffCanvas.getContext('2d');
      }
      this.thermalOffCtx?.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.thermalOffCanvas, 0, 0, this.thermalCanvas.width, this.thermalCanvas.height);

      if (thermalDetected) {
        const rx = bestScreenX * this.thermalCanvas.width;
        const ry = bestScreenY * this.thermalCanvas.height;
        ctx.strokeStyle = '#fef08a';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(rx - 5, ry - 5, 10, 10);
      }
    }

    // 3. cam_rgb_wide Görüntü Örnekleme (24×12) + ToF Yan Duvar Kaçınma Direksiyonu
    let rgbSteer = 0.0;
    let frontClearanceScore = 1.0;
    if (this.rgbSampleCtx && this.rgbSampleCanvas && this.fpvRenderer) {
      try {
        this.rgbSampleCtx.drawImage(this.fpvRenderer.domElement, 0, 0, 24, 12);
        const px = this.rgbSampleCtx.getImageData(0, 4, 24, 6).data;
        let leftLuma = 0;
        let rightLuma = 0;
        let centerDark = 0;
        for (let y = 0; y < 6; y++) {
          for (let x = 0; x < 24; x++) {
            const idx = (y * 24 + x) * 4;
            const luma = (0.299 * px[idx] + 0.587 * px[idx + 1] + 0.114 * px[idx + 2]) / 255.0;
            if (x < 8) leftLuma += luma;
            else if (x >= 16) rightLuma += luma;
            else if (luma < 0.28) centerDark += 1;
          }
        }
        leftLuma /= 48;
        rightLuma /= 48;
        frontClearanceScore = Math.max(0.2, 1.0 - centerDark / 48);
        // Compensate for (-simY, simZ, simX) det=-1 reflection:
        // rendered image x >= 16 (rightLuma) is robot LEFT (+Y_body), x < 8 (leftLuma) is robot RIGHT (-Y_body).
        rgbSteer = Math.max(-0.18, Math.min(0.18, (rightLuma - leftLuma) * 0.45));
      } catch {
        // Canvas okuma hatası olursa sadece ToF yan kaçınması kullanılır
      }
    }

    const tofSteer = Math.max(-0.22, Math.min(0.22, (tof.clearLeft - tof.clearRight) * 0.55));
    const visualAvoidSteer = Math.max(-0.25, Math.min(0.25, 0.70 * tofSteer + 0.30 * rgbSteer));
    return { thermalDetected, thermalBearingRad, thermalDistM, visualAvoidSteer, frontClearanceScore };
  }

  /**
   * 10 Hz ToF haritalama için göğüs yüksekliğinden (+5.5 cm) ön çok bölgeli ışın taraması.
   * Yalnızca tırmanılamaz duvarlara (> ~14 cm) çarpar; alçak basamakları yol engeli sanmaz.
   */
  public getForwardToFFan(
    simPos: [number, number, number] | Float64Array | number[],
    simYaw: number,
    maxRange: number = 0.85
  ): Array<{ relAng: number; dist: number }> {
    const angles = [-0.50, -0.25, 0.0, 0.25, 0.50];
    const results: Array<{ relAng: number; dist: number }> = [];
    const baseGroundY = Math.max(0.0, simPos[2] - 0.062);
    // Üst sıra (tavan/duvar) + Alt sıra (5-12cm dikey basamak/kolon/duvar yüzleri için göğüs altı)
    this.forwardTofOrigin.set(-simPos[1], simPos[2] + 0.068, simPos[0]);
    this.forwardTofLowerOrigin.set(-simPos[1], simPos[2] + 0.022, simPos[0]);
    this.forwardTofRaycaster.near = 0.005;
    this.forwardTofRaycaster.far = maxRange;

    for (let i = 0; i < angles.length; i++) {
      const relAng = angles[i];
      const worldAng = simYaw + relAng;
      // MuJoCo (cos, sin) -> Three.js (-sin, 0, cos)
      this.forwardTofDir.set(-Math.sin(worldAng), 0.0, Math.cos(worldAng)).normalize();
      let minDist = maxRange;
      if (this.sceneColliders.length > 0) {
        this.forwardTofRaycaster.set(this.forwardTofOrigin, this.forwardTofDir);
        const upperHits = this.forwardTofRaycaster.intersectObjects(this.sceneColliders, true);
        if (upperHits.length > 0 && upperHits[0].distance < minDist) {
          minDist = upperHits[0].distance;
        }
        this.forwardTofRaycaster.set(this.forwardTofLowerOrigin, this.forwardTofDir);
        const lowerHits = this.forwardTofRaycaster.intersectObjects(this.sceneColliders, true);
        if (lowerHits.length > 0 && lowerHits[0].distance < minDist && lowerHits[0].point.y >= baseGroundY + 0.135) {
          minDist = lowerHits[0].distance;
        }
      }
      results.push({ relAng, dist: minDist });
    }
    this.lastFwdRays = results;
    return results;
  }

  public getCeilingClearanceZones(
    simPos: [number, number, number] | Float64Array | number[],
    simYaw: number = 0,
    supportGroundZ?: number
  ): { clearCeil: number; clearCeilAhead: number } {
    const colliders = this.sceneColliders;
    if (colliders.length === 0) return { clearCeil: 1.0, clearCeilAhead: 1.0 };

    let minOverhead = 1.0;
    let minAhead = 1.0;

    // Robotun gerçek bastığı zemin seviyesi (platform üstünde 0.0 varsayımı yapılmaz)
    const groundY =
      supportGroundZ !== undefined && Number.isFinite(supportGroundZ)
        ? Math.max(0.0, supportGroundZ)
        : Math.max(0.0, simPos[2] - 0.062);

    const cy = Math.cos(simYaw);
    const sy = Math.sin(simYaw);

    // 1. Gerçek Üst Kapak VL53L8CX Penceresi (Z_local = +0.038m, Y_local = +0.027m): 0..22.5 deg konik üst tarama
    const sensorWorldX = -(simPos[1] + sy * 0.038);
    const sensorWorldY = Math.max(groundY + 0.02, simPos[2] + 0.027);
    const sensorWorldZ = simPos[0] + cy * 0.038;
    this.tofOriginTmp.set(sensorWorldX, sensorWorldY, sensorWorldZ);
    this.ceilingRaycaster.near = 0.005;
    this.ceilingRaycaster.far = 1.0;

    // Tam tepe zonu (0..12 deg): robot alçak menfez altındayken erken kalkmayı engeller
    const overheadDirs: Array<[number, number]> = [
      [0.0, 0.0],
      [-0.18, 0.0],
      [0.0, -0.20],
      [0.0, 0.20],
    ];
    for (const [fwdSlope, latSlope] of overheadDirs) {
      const dx = -sy * fwdSlope - cy * latSlope;
      const dz = cy * fwdSlope - sy * latSlope;
      this.tofDirTmp.set(dx, 1.0, dz).normalize();
      this.ceilingRaycaster.set(this.tofOriginTmp, this.tofDirTmp);
      const hits = this.ceilingRaycaster.intersectObjects(colliders, true);
      if (hits.length > 0 && hits[0].point.y - groundY >= 0.085) {
        minOverhead = Math.min(minOverhead, hits[0].point.y - groundY);
      }
    }

    // Ön-üst zon (+15..+22.5 deg eğimli): menfez/kiriş dudağını kapağın önünden algılar
    const aheadConeDirs: Array<[number, number]> = [
      [0.24, 0.0],
      [0.41, 0.0],
      [0.32, -0.22],
      [0.32, 0.22],
    ];
    for (const [fwdSlope, latSlope] of aheadConeDirs) {
      const dx = -sy * fwdSlope - cy * latSlope;
      const dz = cy * fwdSlope - sy * latSlope;
      this.tofDirTmp.set(dx, 1.0, dz).normalize();
      this.ceilingRaycaster.set(this.tofOriginTmp, this.tofDirTmp);
      const hits = this.ceilingRaycaster.intersectObjects(colliders, true);
      if (hits.length > 0 && hits[0].point.y - groundY >= 0.085) {
        minAhead = Math.min(minAhead, hits[0].point.y - groundY);
      }
    }

    // Ayrıca üst-kapak ön kenarı (0.14..0.26m önündeki düşük kiriş yaklaşımı) - yerel taban üstünden başlatılır
    for (const ahead of [0.14, 0.26]) {
      const aheadX = simPos[0] + cy * ahead;
      const aheadY = simPos[1] + sy * ahead;
      const localFloorY = this.terrainCourse
        ? Math.max(groundY, this.terrainCourse.getTerrainHeight(aheadX, aheadY))
        : groundY;
      this.tofOriginTmp.set(-aheadY, localFloorY + 0.035, aheadX);
      this.ceilingRaycaster.set(this.tofOriginTmp, this.UP_VECTOR);
      const hitsAhead = this.ceilingRaycaster.intersectObjects(colliders, true);
      if (hitsAhead.length > 0 && hitsAhead[0].point.y - localFloorY >= 0.085) {
        minAhead = Math.min(minAhead, hitsAhead[0].point.y - localFloorY);
      }
    }

    return { clearCeil: minOverhead, clearCeilAhead: Math.min(minOverhead, minAhead) };
  }

  public getCeilingClearance(
    simPos: [number, number, number] | Float64Array | number[],
    simYaw: number = 0,
    supportGroundZ?: number
  ): number {
    return this.getCeilingClearanceZones(simPos, simYaw, supportGroundZ).clearCeilAhead;
  }

  /**
   * Sağ, Sol ve Üst Kapak ST VL53L8CX 8x8 ToF sensörlerinden gerçek konik mesafe okuması döndürür.
   * Çıktıya gerçek VL53L8CX gürültüsü (sigma = 8 mm, 1 mm kuantizasyon) uygulanır.
   */
  public getSideAndCeilingToF(
    simPos: [number, number, number] | Float64Array | number[],
    simYaw: number = 0,
    supportGroundZ?: number
  ): { clearLeft: number; clearRight: number; clearCeil: number; clearCeilAhead: number } {
    const ceilZones = this.getCeilingClearanceZones(simPos, simYaw, supportGroundZ);
    const colliders = this.sceneColliders;

    const cy = Math.cos(simYaw);
    const sy = Math.sin(simYaw);

    const quantizeWithNoise = (rawDist: number): number => {
      if (rawDist >= 0.99) return 1.0;
      const u1 = Math.max(1e-7, Math.random());
      const u2 = Math.random();
      const noise = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2) * 0.008;
      return Math.max(0.02, Math.min(1.0, Math.round((rawDist + noise) * 1000.0) / 1000.0));
    };

    const sampleSideCone = (dirX: number, dirZ: number, fwdSign: number): number => {
      let minD = 1.0;
      for (const zHeightOff of [0.032, 0.062]) {
        const slopeY = zHeightOff < 0.05 ? 0.0 : 0.04;
        for (const aheadOff of [0.06, -0.11]) {
          const ox = simPos[0] + cy * aheadOff;
          const oy = simPos[1] + sy * aheadOff;
          this.tofOriginTmp.set(-oy, simPos[2] + zHeightOff, ox);
          for (const angOff of [-0.26, 0.0, 0.26, fwdSign * 0.65]) {
            const ca = Math.cos(angOff);
            const sa = Math.sin(angOff);
            const rx = dirX * ca - dirZ * sa;
            const rz = dirX * sa + dirZ * ca;
            this.tofDirTmp.set(rx, slopeY, rz).normalize();
            this.ceilingRaycaster.set(this.tofOriginTmp, this.tofDirTmp);
            this.ceilingRaycaster.near = 0.005;
            this.ceilingRaycaster.far = 1.0;
            const hits = this.ceilingRaycaster.intersectObjects(colliders, true);
            if (hits.length > 0 && hits[0].distance < minD) {
              minD = hits[0].distance;
            }
          }
        }
      }
      return quantizeWithNoise(minD);
    };

    // MuJoCo Sol (+Y_body) -> Three.js (-cosYaw, 0, -sinYaw), ileri (+Z_three) yönüne -0.65 rad
    const clearLeft = sampleSideCone(-cy, -sy, -1.0);
    // MuJoCo Sağ (-Y_body) -> Three.js (+cosYaw, 0, +sinYaw), ileri (+Z_three) yönüne +0.65 rad
    const clearRight = sampleSideCone(cy, sy, 1.0);

    const res = {
      clearLeft,
      clearRight,
      clearCeil: quantizeWithNoise(ceilZones.clearCeil),
      clearCeilAhead: quantizeWithNoise(ceilZones.clearCeilAhead),
    };
    this.lastSideTof = res;
    return res;
  }

  /**
   * Sağ, Sol ve Tavan pahlı ST VL53L8CX 8x8 ToF sensörlerinden gerçek konik mesafe okuması döndürür.
   * 63 Noktalı 2.5D Algı Izgarasını 3D sahnede günceller.
   * Yeşil: Düz Zemin (|deltaZ| <= 0.03m)
   * Turuncu / Kırmızı: Basamak / Engel Tırmanışı (deltaZ > 0.03m)
   * Mor / Camgöbeği: Tehlikeli Çukur / Yarık (deltaZ < -0.05m)
   */
  public updateElevationDots(
    torsoX: number,
    torsoY: number,
    torsoZ: number,
    yawRad: number,
    gridLocalX: Float32Array,
    gridLocalY: Float32Array,
    elevGrid: Float32Array
  ): void {
    if (!this.elevationDots || !this.tofVisualsEnabled) return;

    const cy = Math.cos(yawRad);
    const sy = Math.sin(yawRad);
    const cellSrc = this.terrainCourse?.gridCellSource;

    for (let i = 0; i < 63; i++) {
      const lx = gridLocalX[i];
      const ly = gridLocalY[i];

      // MuJoCo sim koordinatları
      const wx = torsoX + cy * lx - sy * ly;
      const wy = torsoY + sy * lx + cy * ly;
      const deltaZ = elevGrid[i];
      const groundZ = torsoZ - 0.060 + deltaZ;

      const threeX = -wy;
      const rawThreeY = Math.max(0.003, groundZ + 0.004);
      const threeY = deltaZ > 0.14 ? Math.min(rawThreeY, Math.max(0.02, torsoZ + 0.012)) : rawThreeY;
      const threeZ = wx;

      const src = cellSrc ? cellSrc[i] : 1; // 0=görülmemiş, 1=odometri hafıza, 2=canlı ön ToF
      const sc = src === 0 ? 0.65 : src === 2 ? 1.18 : 1.0;
      this.dummyMatrix.makeScale(sc, 1.0, sc);
      this.dummyMatrix.setPosition(threeX, threeY, threeZ);
      this.elevationDots.setMatrixAt(i, this.dummyMatrix);

      let cr = src === 0 ? 0.14 : src === 2 ? 0.18 : 0.08;
      let cg = src === 0 ? 0.28 : src === 2 ? 0.90 : 0.74;
      let cb = src === 0 ? 0.34 : src === 2 ? 0.98 : 0.50;
      if (deltaZ > 0.14) {
        // Duvar / Yüksek Engel (Mercan Kırmızı)
        cr = 0.96; cg = 0.22; cb = 0.26;
      } else if (deltaZ > 0.025) {
        // Basamak / Rampa (Canlı: parlak amber, Hafıza: sıcak altın)
        cr = 0.98; cg = src === 2 ? 0.68 : 0.50; cb = src === 2 ? 0.18 : 0.08;
      } else if (deltaZ < -0.045) {
        // Çukur / Boşluk (Elektrik Moru)
        cr = 0.62; cg = 0.28; cb = 0.98;
      }
      this.dummyColor.setRGB(cr, cg, cb);
      this.elevationDots.setColorAt(i, this.dummyColor);

      const pIdx = i * 3;
      this.gridThreePos[pIdx] = threeX;
      this.gridThreePos[pIdx + 1] = threeY;
      this.gridThreePos[pIdx + 2] = threeZ;
      this.gridThreeCol[pIdx] = cr;
      this.gridThreeCol[pIdx + 1] = cg;
      this.gridThreeCol[pIdx + 2] = cb;
    }

    this.elevationDots.instanceMatrix.needsUpdate = true;
    if (this.elevationDots.instanceColor) {
      this.elevationDots.instanceColor.needsUpdate = true;
    }

    if (!this.tofGridLines || !this.tofLinePositions || !this.tofLineColors) return;

    const pos = this.tofLinePositions;
    const col = this.tofLineColors;
    const gp = this.gridThreePos;
    const gc = this.gridThreeCol;
    let ptr = 0;

    // 1. Enine Tel Kafes (9 satır x 6 segment = 54)
    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 6; c++) {
        const a = (r * 7 + c) * 3;
        const b = a + 3;
        pos[ptr] = gp[a]; pos[ptr + 1] = gp[a + 1]; pos[ptr + 2] = gp[a + 2];
        pos[ptr + 3] = gp[b]; pos[ptr + 4] = gp[b + 1]; pos[ptr + 5] = gp[b + 2];
        col[ptr] = gc[a] * 0.85; col[ptr + 1] = gc[a + 1] * 0.85; col[ptr + 2] = gc[a + 2] * 0.85;
        col[ptr + 3] = gc[b] * 0.85; col[ptr + 4] = gc[b + 1] * 0.85; col[ptr + 5] = gc[b + 2] * 0.85;
        ptr += 6;
      }
    }

    // 2. Boyuna Tel Kafes (8 ara x 7 sütun = 56)
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 7; c++) {
        const a = (r * 7 + c) * 3;
        const b = ((r + 1) * 7 + c) * 3;
        pos[ptr] = gp[a]; pos[ptr + 1] = gp[a + 1]; pos[ptr + 2] = gp[a + 2];
        pos[ptr + 3] = gp[b]; pos[ptr + 4] = gp[b + 1]; pos[ptr + 5] = gp[b + 2];
        col[ptr] = gc[a] * 0.85; col[ptr + 1] = gc[a + 1] * 0.85; col[ptr + 2] = gc[a + 2] * 0.85;
        col[ptr + 3] = gc[b] * 0.85; col[ptr + 4] = gc[b + 1] * 0.85; col[ptr + 5] = gc[b + 2] * 0.85;
        ptr += 6;
      }
    }

    // 1:1 CAD Fiziksel Sensör Pencere Koordinatları (cad/parts.py: 02_VISOR_POD & 04_CH_TOP_LID yuvaları)
    // Ön Çift ST VL53L8CX: 02_VISOR_POD sol (+0.098, +0.0198, +0.004) & sağ (+0.098, -0.0198, +0.004) — L1/R1 bacaklarına çarpmayan ön koridor!
    const flX = -(torsoY + sy * 0.098 + cy * 0.0198);
    const flY = Math.max(0.015, torsoZ + 0.004);
    const flZ = torsoX + cy * 0.098 - sy * 0.0198;
    const frX = -(torsoY + sy * 0.098 - cy * 0.0198);
    const frZ = torsoX + cy * 0.098 + sy * 0.0198;
    const fcX = -(torsoY + sy * 0.098);
    const fcZ = torsoX + cy * 0.098;

    // Yan ST VL53L8CX Yuvaları: daraltılan 88mm kaporta (Y=±0.045m, X=+0.028m, Z=+0.0265m)
    const slX = -(torsoY + sy * 0.028 + cy * 0.045);
    const slY = Math.max(0.025, torsoZ + 0.0265);
    const slZ = torsoX + cy * 0.028 - sy * 0.045;
    const srX = -(torsoY + sy * 0.028 - cy * 0.045);
    const srZ = torsoX + cy * 0.028 + sy * 0.045;

    // 3. 64 Adet Gerçek -15° Aşağı Eğik Çift Ön 8×8 VL53L8CX Konisi & Zemin Vuruş Noktaları
    const raysBuf = this.terrainCourse?.frontTofRays;
    const raysN = this.terrainCourse ? this.terrainCourse.frontTofRayCount : 0;
    for (let k = 0; k < 64; k++) {
      if (raysBuf && k < raysN) {
        const p7 = k * 7;
        const ox = -raysBuf[p7 + 1], oy = raysBuf[p7 + 2], oz = raysBuf[p7 + 0];
        const hx = -raysBuf[p7 + 4], hy = raysBuf[p7 + 5], hz = raysBuf[p7 + 3];
        const kind = raysBuf[p7 + 6];
        const rr = kind === 2 ? 0.98 : kind === 1 ? 0.98 : kind === 3 ? 0.68 : 0.16;
        const rg = kind === 2 ? 0.24 : kind === 1 ? 0.64 : kind === 3 ? 0.30 : 0.84;
        const rb = kind === 2 ? 0.34 : kind === 1 ? 0.12 : kind === 3 ? 0.98 : 0.98;
        pos[ptr] = ox; pos[ptr + 1] = oy; pos[ptr + 2] = oz;
        pos[ptr + 3] = hx; pos[ptr + 4] = hy; pos[ptr + 5] = hz;
        col[ptr] = rr * 0.45; col[ptr + 1] = rg * 0.45; col[ptr + 2] = rb * 0.45;
        col[ptr + 3] = rr; col[ptr + 4] = rg; col[ptr + 5] = rb;

        if (this.tofImpactDots) {
          const dSc = kind === 0 ? 0.82 : 1.25;
          this.dummyMatrix.makeScale(dSc, dSc, dSc);
          this.dummyMatrix.setPosition(hx, hy + 0.002, hz);
          this.tofImpactDots.setMatrixAt(k, this.dummyMatrix);
          this.dummyColor.setRGB(rr, rg, rb);
          this.tofImpactDots.setColorAt(k, this.dummyColor);
        }
      } else {
        pos[ptr] = flX; pos[ptr + 1] = flY; pos[ptr + 2] = flZ;
        pos[ptr + 3] = flX; pos[ptr + 4] = flY; pos[ptr + 5] = flZ;
        if (this.tofImpactDots) {
          this.dummyMatrix.makeScale(0.001, 0.001, 0.001);
          this.dummyMatrix.setPosition(flX, flY, flZ);
          this.tofImpactDots.setMatrixAt(k, this.dummyMatrix);
        }
      }
      ptr += 6;
    }
    if (this.tofImpactDots) {
      this.tofImpactDots.instanceMatrix.needsUpdate = true;
      if (this.tofImpactDots.instanceColor) this.tofImpactDots.instanceColor.needsUpdate = true;
    }

    // 4. 5 Adet Yatay 2D SLAM Duvar Tarama Işını (yalnızca duvar yaklaşınca parlaklaşır)
    const fwdCount = this.lastFwdRays.length;
    for (let k = 0; k < 5; k++) {
      const defaultAng = k === 0 ? -0.30 : k === 1 ? -0.15 : k === 2 ? 0.0 : k === 3 ? 0.15 : 0.30;
      const relAng = k < fwdCount ? this.lastFwdRays[k].relAng : defaultAng;
      const rawDist = k < fwdCount ? this.lastFwdRays[k].dist : 0.45;
      const d = Math.max(0.04, Math.min(rawDist, 0.45) - 0.098);
      const ang = yawRad + relAng;
      const dx = -Math.sin(ang);
      const dz = Math.cos(ang);
      const ox = k < 2 ? frX : k === 2 ? fcX : flX;
      const oy = flY;
      const oz = k < 2 ? frZ : k === 2 ? fcZ : flZ;
      pos[ptr] = ox; pos[ptr + 1] = oy; pos[ptr + 2] = oz;
      pos[ptr + 3] = ox + dx * d; pos[ptr + 4] = oy; pos[ptr + 5] = oz + dz * d;
      const hit = rawDist < 0.35;
      const lr = hit ? 0.98 : 0.14;
      const lg = hit ? (rawDist < 0.20 ? 0.22 : 0.62) : 0.46;
      const lb = hit ? 0.16 : 0.62;
      col[ptr] = lr; col[ptr + 1] = lg; col[ptr + 2] = lb;
      col[ptr + 3] = lr * (hit ? 1.0 : 0.25); col[ptr + 4] = lg * (hit ? 1.0 : 0.25); col[ptr + 5] = lb * (hit ? 1.0 : 0.25);
      ptr += 6;
    }

    // 5. Sol & Sağ Yan Mesafe Işınları (04_CH_TOP_LID 45° yan ToF saçaklarından)
    const leftDist = Math.max(0.04, Math.min(this.lastSideTof.clearLeft, 0.45) - 0.054);
    const leftWarn = this.lastSideTof.clearLeft < 0.22;
    pos[ptr] = slX; pos[ptr + 1] = slY; pos[ptr + 2] = slZ;
    pos[ptr + 3] = slX - cy * leftDist; pos[ptr + 4] = slY; pos[ptr + 5] = slZ - sy * leftDist;
    col[ptr] = leftWarn ? 0.98 : 0.20; col[ptr + 1] = leftWarn ? 0.42 : 0.74; col[ptr + 2] = leftWarn ? 0.14 : 0.98;
    col[ptr + 3] = col[ptr]; col[ptr + 4] = col[ptr + 1]; col[ptr + 5] = col[ptr + 2];
    ptr += 6;

    const rightDist = Math.max(0.04, Math.min(this.lastSideTof.clearRight, 0.45) - 0.054);
    const rightWarn = this.lastSideTof.clearRight < 0.22;
    pos[ptr] = srX; pos[ptr + 1] = slY; pos[ptr + 2] = srZ;
    pos[ptr + 3] = srX + cy * rightDist; pos[ptr + 4] = slY; pos[ptr + 5] = srZ + sy * rightDist;
    col[ptr] = rightWarn ? 0.98 : 0.20; col[ptr + 1] = rightWarn ? 0.42 : 0.74; col[ptr + 2] = rightWarn ? 0.14 : 0.98;
    col[ptr + 3] = col[ptr]; col[ptr + 4] = col[ptr + 1]; col[ptr + 5] = col[ptr + 2];
    ptr += 6;

    // 6. Üst Kapak VL53L8CX Çift-Zon Tavan Işını (Dikey Tepe + +21° Öne-Yukarı Erken Kiriş Algılama)
    const ceilDist = Math.min(this.lastSideTof.clearCeil, 0.35);
    const ceilAheadDist = Math.min(this.lastSideTof.clearCeilAhead, 0.35);
    const ceilWarn = Math.min(this.lastSideTof.clearCeil, this.lastSideTof.clearCeilAhead) < 0.20;
    const ceilBaseX = -(torsoY + sy * 0.038);
    const ceilBaseY = Math.max(0.03, torsoZ + 0.028);
    const ceilBaseZ = torsoX + cy * 0.038;
    // Tepe ışını (tam dikey)
    pos[ptr] = ceilBaseX; pos[ptr + 1] = ceilBaseY; pos[ptr + 2] = ceilBaseZ;
    pos[ptr + 3] = ceilBaseX; pos[ptr + 4] = ceilBaseY + ceilDist; pos[ptr + 5] = ceilBaseZ;
    col[ptr] = ceilWarn ? 0.96 : 0.65; col[ptr + 1] = ceilWarn ? 0.32 : 0.45; col[ptr + 2] = ceilWarn ? 0.78 : 0.98;
    col[ptr + 3] = col[ptr]; col[ptr + 4] = col[ptr + 1]; col[ptr + 5] = col[ptr + 2];
    ptr += 6;
    // Ön-üst (+21° ileri) ışını
    pos[ptr] = ceilBaseX; pos[ptr + 1] = ceilBaseY; pos[ptr + 2] = ceilBaseZ;
    pos[ptr + 3] = ceilBaseX - sy * (ceilAheadDist * 0.36);
    pos[ptr + 4] = ceilBaseY + ceilAheadDist * 0.93;
    pos[ptr + 5] = ceilBaseZ + cy * (ceilAheadDist * 0.36);
    col[ptr] = ceilWarn ? 0.98 : 0.25; col[ptr + 1] = ceilWarn ? 0.55 : 0.85; col[ptr + 2] = ceilWarn ? 0.20 : 0.98;
    col[ptr + 3] = col[ptr]; col[ptr + 4] = col[ptr + 1]; col[ptr + 5] = col[ptr + 2];
    ptr += 6;

    this.tofGridLines.geometry.attributes.position.needsUpdate = true;
    this.tofGridLines.geometry.attributes.color.needsUpdate = true;
  }

  /**
   * MuJoCo modelindeki geom'lara karşılık gelen Three.js mesh'lerini oluşturur.
   * VTK Studio CAD PBR paletiyle (compact_hero_3_4.png) birebir aynı endüstriyel mat-metalik renkler:
   */
  private createMechaMaterials() {
    const carbonMat = new THREE.MeshStandardMaterial({
      color: 0x3b424d,
      metalness: 0.14,
      roughness: 0.42,
      envMapIntensity: 0.95,
    });
    const titaniumMat = new THREE.MeshStandardMaterial({
      color: 0x626c7a,
      metalness: 0.42,
      roughness: 0.28,
      envMapIntensity: 1.05,
    });
    const chromeMat = new THREE.MeshStandardMaterial({
      color: 0xdbe2ec,
      metalness: 0.38,
      roughness: 0.18,
      envMapIntensity: 1.15,
    });
    const goldMat = new THREE.MeshStandardMaterial({
      color: 0xd8a638,
      metalness: 0.45,
      roughness: 0.24,
      envMapIntensity: 1.10,
    });
    const hoseMat = new THREE.MeshStandardMaterial({
      color: 0x262b33,
      roughness: 0.72,
      metalness: 0.10,
    });
    const clawMat = new THREE.MeshStandardMaterial({
      color: 0x282d35,
      metalness: 0.12,
      roughness: 0.78,
    });
    const cyanEyeMat = new THREE.MeshStandardMaterial({
      color: 0x10e8ff,
      emissive: 0x08d8ff,
      emissiveIntensity: 1.45,
      roughness: 0.12,
      metalness: 0.08,
    });
    const amberCoreMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0xd97706,
      emissiveIntensity: 1.25,
      roughness: 0.15,
      metalness: 0.25,
    });
    const rubberMat = new THREE.MeshStandardMaterial({
      color: 0x252930,
      roughness: 0.85,
      metalness: 0.03,
    });
    const neonRingMat = new THREE.MeshBasicMaterial({
      color: 0x00f0ff,
    });

    return { carbonMat, titaniumMat, chromeMat, goldMat, hoseMat, clawMat, cyanEyeMat, amberCoreMat, rubberMat, neonRingMat };
  }

  private buildMechaTorso(mats: ReturnType<typeof this.createMechaMaterials>): THREE.Group {
    const group = new THREE.Group();
    // Gerçek SI metre ölçüsü: 136mm Boy (Z) x 90mm En (X) x 41mm Kalınlık (Y) — Üstte çıkıntılı LiDAR kulesi YOK (Flush Deck)
    group.scale.set(1.0, 1.0, 1.0);

    // 1. Merkezi Karbon-Fiber Sandviç Gövde (Alt tekne: 01_CH_LOWER, Üst kolay açılır 4-vidalı kaporta: 04_CH_TOP_LID)
    const centralHullGeo = new THREE.BoxGeometry(0.056, 0.036, 0.136);
    const centralHull = new THREE.Mesh(centralHullGeo, mats.carbonMat);
    centralHull.castShadow = true;
    centralHull.receiveShadow = true;
    group.add(centralHull);

    // 2. Alt POM/TPU Karın Kızak Plakası (05_SKID_RAILS)
    const bellySkidGeo = new THREE.BoxGeometry(0.076, 0.002, 0.128);
    const bellySkid = new THREE.Mesh(bellySkidGeo, mats.rubberMat);
    bellySkid.position.set(0, -0.0195, 0);
    bellySkid.castShadow = true;
    bellySkid.receiveShadow = true;
    group.add(bellySkid);

    // 3. Üst Stealth Kolay Açılır Kapak (04_CH_TOP_LID: Pahlı gri-karbon kaporta + 4x M3 civata + üst durum barı)
    const dorsalLidGeo = new THREE.BoxGeometry(0.064, 0.009, 0.098);
    const dorsalLid = new THREE.Mesh(dorsalLidGeo, mats.titaniumMat);
    dorsalLid.position.set(0, 0.0215, 0);
    dorsalLid.castShadow = true;
    dorsalLid.receiveShadow = true;
    group.add(dorsalLid);

    // 4 adet M3 kapak civatası (04_CH_TOP_LID köşelerinde)
    const screwHeadGeo = new THREE.CylinderGeometry(0.0022, 0.0022, 0.0008, 12);
    for (const sx of [-0.022, 0.022]) {
      for (const sz of [-0.036, 0.036]) {
        const screw = new THREE.Mesh(screwHeadGeo, mats.chromeMat);
        screw.position.set(sx, 0.0262, sz);
        group.add(screw);
      }
    }

    // Üst kapak ortası çerçeveli Cyan LED bar + Altın yama (compact_hero_3_4.png ile birebir!)
    const ledBezelGeo = new THREE.BoxGeometry(0.014, 0.0014, 0.048);
    const ledBezel = new THREE.Mesh(ledBezelGeo, mats.chromeMat);
    ledBezel.position.set(0, 0.0262, 0.002);
    group.add(ledBezel);

    const pcbPatchGeo = new THREE.BoxGeometry(0.010, 0.0018, 0.009);
    const pcbPatch = new THREE.Mesh(pcbPatchGeo, mats.goldMat);
    pcbPatch.position.set(0, 0.0265, -0.016);
    group.add(pcbPatch);

    const ledStripGeo = new THREE.BoxGeometry(0.006, 0.0018, 0.032);
    const ledStrip = new THREE.Mesh(ledStripGeo, mats.cyanEyeMat);
    ledStrip.position.set(0, 0.0265, 0.006);
    group.add(ledStrip);

    // Üst Kapak Ön-Orta Gömülü Yukarı Bakan ST VL53L8CX Tavan ToF Penceresi (Z = +38mm, Y = +26.8mm)
    const topCeilBezel = new THREE.Mesh(new THREE.BoxGeometry(0.015, 0.0022, 0.011), mats.chromeMat);
    topCeilBezel.position.set(0, 0.0266, 0.038);
    group.add(topCeilBezel);

    const topCeilLensHousing = new THREE.Mesh(new THREE.BoxGeometry(0.011, 0.0026, 0.007), mats.carbonMat);
    topCeilLensHousing.position.set(0, 0.0268, 0.038);
    group.add(topCeilLensHousing);

    const topCeilWindow = new THREE.Mesh(new THREE.BoxGeometry(0.007, 0.0028, 0.0038), mats.cyanEyeMat);
    topCeilWindow.position.set(0, 0.0270, 0.038);
    group.add(topCeilWindow);

    // 4. Sol & Sağ 6x STS3215 Coxa Yaw Yuvaları + Üstte Görünür Gri Horn Göbekleri ve Altın Halkalar
    const wingGeo = new THREE.BoxGeometry(0.024, 0.036, 0.130);
    const servoHousingGeo = new THREE.BoxGeometry(0.021, 0.035, 0.024);
    const yawHornDiskGeo = new THREE.CylinderGeometry(0.0085, 0.0085, 0.0375, 20);
    const yawGoldRingGeo = new THREE.CylinderGeometry(0.0122, 0.0122, 0.0018, 22);
    const legZOffsets = [0.058, 0.0, -0.058];

    for (const sx of [-0.0335, 0.0335]) {
      const wing = new THREE.Mesh(wingGeo, mats.carbonMat);
      wing.position.set(sx, 0, 0);
      wing.castShadow = true;
      wing.receiveShadow = true;
      group.add(wing);

      const mountX = sx > 0 ? 0.040 : -0.040;
      for (const lz of legZOffsets) {
        const servoMesh = new THREE.Mesh(servoHousingGeo, mats.hoseMat);
        servoMesh.position.set(sx, 0, lz);
        group.add(servoMesh);

        const hornDisk = new THREE.Mesh(yawHornDiskGeo, mats.chromeMat);
        hornDisk.position.set(mountX, 0, lz);
        group.add(hornDisk);

        for (const sy of [-0.0182, 0.0182]) {
          const goldRing = new THREE.Mesh(yawGoldRingGeo, mats.goldMat);
          goldRing.position.set(mountX, sy, lz);
          group.add(goldRing);
        }
      }

      // Yan Üst 45° Pahlı Tavan/Duvar VL53L8CX ToF Penceresi (X = ±42mm, Y = +14mm)
      const sideTofBezel = new THREE.Mesh(new THREE.BoxGeometry(0.008, 0.008, 0.016), mats.titaniumMat);
      sideTofBezel.position.set(sx > 0 ? 0.042 : -0.042, 0.014, 0.0);
      sideTofBezel.rotation.z = sx > 0 ? -Math.PI / 4 : Math.PI / 4;
      group.add(sideTofBezel);

      const sideTofWindow = new THREE.Mesh(new THREE.BoxGeometry(0.002, 0.006, 0.012), mats.cyanEyeMat);
      sideTofWindow.position.set(sx > 0 ? 0.045 : -0.045, 0.0165, 0.0);
      sideTofWindow.rotation.z = sx > 0 ? -Math.PI / 4 : Math.PI / 4;
      group.add(sideTofWindow);
    }

    // 5. Ön Gömülü (Flush-Mount) USAR Sensör Kafası (Z = +0.068 m)
    const frontPod = new THREE.Group();
    frontPod.position.set(0, 0, 0.068);

    // Merkez Üst: RPi Camera Module 3 Wide (120° FoV)
    const rgbBezelGeo = new THREE.CylinderGeometry(0.0065, 0.007, 0.004, 16);
    rgbBezelGeo.rotateX(Math.PI / 2);
    const rgbBezel = new THREE.Mesh(rgbBezelGeo, mats.chromeMat);
    rgbBezel.position.set(0, 0.008, 0.001);
    frontPod.add(rgbBezel);

    const rgbLens = new THREE.Mesh(new THREE.SphereGeometry(0.0048, 12, 12), mats.carbonMat);
    rgbLens.position.set(0, 0.008, 0.0025);
    frontPod.add(rgbLens);

    // Merkez Alt: Melexis MLX90640 Termal IR Mercek (Amber/Gold Germanyum Lens)
    const thermalBezelGeo = new THREE.CylinderGeometry(0.0065, 0.007, 0.004, 16);
    thermalBezelGeo.rotateX(Math.PI / 2);
    const thermalBezel = new THREE.Mesh(thermalBezelGeo, mats.goldMat);
    thermalBezel.position.set(0, -0.006, 0.001);
    frontPod.add(thermalBezel);

    const thermalLens = new THREE.Mesh(new THREE.SphereGeometry(0.0048, 12, 12), mats.amberCoreMat);
    thermalLens.position.set(0, -0.006, 0.0025);
    frontPod.add(thermalLens);

    // Sağ & Sol Gömülü ST VL53L8CX 8x8 ToF Pencereleri (±20° Yaw Dışa Açılı, -15° Pitch Aşağı Eğimli)
    for (const sx of [-0.020, 0.020]) {
      const tofHolder = new THREE.Group();
      tofHolder.position.set(sx, 0.006, 0.0);
      tofHolder.rotation.y = sx > 0 ? 0.349 : -0.349; // ±20° yaw
      tofHolder.rotation.x = 0.262; // -15° aşağı pitch

      const tofHousing = new THREE.Mesh(new THREE.BoxGeometry(0.013, 0.011, 0.004), mats.titaniumMat);
      tofHolder.add(tofHousing);

      const tofWindow = new THREE.Mesh(new THREE.BoxGeometry(0.010, 0.008, 0.0015), mats.cyanEyeMat);
      tofWindow.position.set(0, 0, 0.0022);
      tofHolder.add(tofWindow);

      frontPod.add(tofHolder);
    }
    group.add(frontPod);

    // 6. Arka Gömülü ST VL53L8CX ToF Penceresi & Bakır Soğutucu Kanatçıklar (Z = -0.068 m)
    const rearTofWindow = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.009, 0.002), mats.cyanEyeMat);
    rearTofWindow.position.set(0, 0.004, -0.0685);
    group.add(rearTofWindow);

    for (let f = -2; f <= 2; f++) {
      const finGeo = new THREE.BoxGeometry(0.0025, 0.016, 0.006);
      const fin = new THREE.Mesh(finGeo, mats.goldMat);
      fin.position.set(f * 0.007, -0.008, -0.0685);
      group.add(fin);
    }

    return group;
  }

  /**
   * 2B CAD Teknik Çiziminden (dış yuvarlatılmış kontur + dairesel hafifletme delikleri)
   * 45° pah kırılmış (beveled) gerçek 3B CNC / 3D Baskı CAD plakası üretir.
   * ÖNEMLİ: AlignSegment Y ekseninde (len) ölçekleme yaptığı için, Y eksenindeki ölçüler [0..1] normalize birimdir;
   * bu yüzden dairesel deliklerin uzamaması için elips yarıçapları (rx = r, ry = r / nominalLenM) olarak açılır!
   */
  private createPerforatedCADLink(
    halfW: number,
    halfL: number,
    thickness: number,
    holeRadii: { y: number; r: number }[],
    bevel: number = 0.0008,
    nominalLenM: number = 0.068
  ): THREE.ExtrudeGeometry {
    const shape = new THREE.Shape();
    const rx = Math.min(halfW * 0.55, 0.008);
    const ry = rx / Math.max(0.02, nominalLenM);
    shape.moveTo(-halfW + rx, -halfL);
    shape.lineTo(halfW - rx, -halfL);
    shape.quadraticCurveTo(halfW, -halfL, halfW, -halfL + ry);
    shape.lineTo(halfW, halfL - ry);
    shape.quadraticCurveTo(halfW, halfL, halfW - rx, halfL);
    shape.lineTo(-halfW + rx, halfL);
    shape.quadraticCurveTo(-halfW, halfL, -halfW, halfL - ry);
    shape.lineTo(-halfW, -halfL + ry);
    shape.quadraticCurveTo(-halfW, -halfL, -halfW + rx, -halfL);

    for (const h of holeRadii) {
      const hole = new THREE.Path();
      hole.absellipse(0, h.y, h.r, h.r / Math.max(0.02, nominalLenM), 0, Math.PI * 2, false, 0);
      shape.holes.push(hole);
    }

    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: thickness,
      bevelEnabled: true,
      bevelThickness: bevel,
      bevelSize: bevel * 0.6,
      bevelSegments: 2,
    });
    geo.center();
    return geo;
  }

  private buildCoxaSegment(mats: ReturnType<typeof this.createMechaMaterials>): THREE.Group {
    // CAD modeldeki 06_COXA_TOP & 07_COXA_BOT C-Braket Tasarımı (pCoxa -> pHip, nominal ~23.4 mm)
    const group = new THREE.Group();
    const nomLen = 0.0234;
    const sidePlateGeo = this.createPerforatedCADLink(
      0.0125,
      0.48,
      0.0032,
      [{ y: -0.08, r: 0.0032 }, { y: 0.14, r: 0.0028 }],
      0.0006,
      nomLen
    );

    for (const sz of [-0.0155, 0.0155]) {
      const plate = new THREE.Mesh(sidePlateGeo, mats.carbonMat);
      plate.position.set(0, 0, sz);
      plate.castShadow = true;
      plate.receiveShadow = true;
      group.add(plate);
    }

    // U-Braket Sırt/Taban Köprü Plakaları
    const bridgeGeo = new THREE.BoxGeometry(0.024, 0.24, 0.031);
    const bridge = new THREE.Mesh(bridgeGeo, mats.carbonMat);
    bridge.position.y = -0.26;
    group.add(bridge);

    // M3 Kilit Civata Başları (Krom)
    for (const sx of [-0.0075, 0.0075]) {
      for (const sz of [-0.0172, 0.0172]) {
        const boltGeo = new THREE.CylinderGeometry(0.0018, 0.0018, 0.0015 / nomLen, 8);
        boltGeo.rotateX(Math.PI / 2);
        const bolt = new THREE.Mesh(boltGeo, mats.chromeMat);
        bolt.position.set(sx, 0.02, sz);
        group.add(bolt);
      }
    }

    return group;
  }

  private buildHipKnuckle(mats: ReturnType<typeof this.createMechaMaterials>): THREE.Group {
    // CAD modeldeki STS3215 Servo Kasası + Altın Anodize Horn Halkası + Gri Horn Göbeği (compact_hero_3_4.png ile birebir!)
    const group = new THREE.Group();

    // Koyu Mat STS3215 Servo Gövdesi
    const bodyGeo = new THREE.BoxGeometry(0.032, 0.042, 0.028);
    const body = new THREE.Mesh(bodyGeo, mats.hoseMat);
    body.position.set(-0.003, -0.002, 0);
    body.castShadow = true;
    group.add(body);

    // Orta Titanyum Kemer Dilimi
    const midSinkGeo = new THREE.BoxGeometry(0.033, 0.024, 0.029);
    const midSink = new THREE.Mesh(midSinkGeo, mats.carbonMat);
    midSink.position.set(-0.003, -0.002, 0);
    group.add(midSink);

    // Çift Taraf Gri Metal Servo Horn Göbeği + Kalın Düz Altın Anodize Rulman/Horn Bileziği
    const hornGeo = new THREE.CylinderGeometry(0.0095, 0.0095, 0.0355, 22);
    hornGeo.rotateX(Math.PI / 2);
    const horn = new THREE.Mesh(hornGeo, mats.chromeMat);
    group.add(horn);

    const goldCollarGeo = new THREE.CylinderGeometry(0.0138, 0.0138, 0.0024, 24);
    goldCollarGeo.rotateX(Math.PI / 2);
    for (const sz of [-0.0168, 0.0168]) {
      const collar = new THREE.Mesh(goldCollarGeo, mats.goldMat);
      collar.position.z = sz;
      group.add(collar);
    }

    return group;
  }

  private buildThighSegment(mats: ReturnType<typeof this.createMechaMaterials>): THREE.Group {
    // CAD modeldeki 08/09_FEMUR_SHELL + 10_FEMUR_SPINE_SNAP (Tam Dairesel Delikler + Üst Kapak + Cyan Şerit + Altın Çizgi)
    const group = new THREE.Group();
    const nomLen = 0.068;

    const plateGeo = this.createPerforatedCADLink(
      0.0155,
      0.48,
      0.0030,
      [
        { y: -0.18, r: 0.0046 },
        { y: 0.18, r: 0.0046 },
      ],
      0.0008,
      nomLen
    );

    for (const sz of [-0.0165, 0.0165]) {
      const plate = new THREE.Mesh(plateGeo, mats.carbonMat);
      plate.position.set(0.002, 0, sz);
      plate.castShadow = true;
      plate.receiveShadow = true;
      group.add(plate);
    }

    // Yan Plakalardaki 4x M3 Krom Civata Başları + Altın Ara Standofflar
    for (const [xOff, yOff] of [[-0.008, -0.32], [0.011, -0.32], [-0.008, 0.32], [0.011, 0.32]]) {
      const standoffGeo = new THREE.CylinderGeometry(0.0020, 0.0020, 0.033, 8);
      standoffGeo.rotateX(Math.PI / 2);
      const standoff = new THREE.Mesh(standoffGeo, mats.chromeMat);
      standoff.position.set(xOff, yOff, 0);
      group.add(standoff);
    }

    // Üst Kablo Kanalı Kapağı (10_FEMUR_SPINE_SNAP) + Cyan Telemetri Şeridi + Yan Altın Trim Çizgileri
    const spineGeo = new THREE.BoxGeometry(0.0055, 0.78, 0.031);
    const spine = new THREE.Mesh(spineGeo, mats.carbonMat);
    spine.position.set(0.0155, 0, 0);
    spine.castShadow = true;
    group.add(spine);

    const ledStripeGeo = new THREE.BoxGeometry(0.0018, 0.56, 0.0065);
    const ledStripe = new THREE.Mesh(ledStripeGeo, mats.cyanEyeMat);
    ledStripe.position.set(0.0182, 0, 0);
    group.add(ledStripe);

    for (const sz of [-0.0125, 0.0125]) {
      const goldTrimGeo = new THREE.BoxGeometry(0.0016, 0.66, 0.0018);
      const goldTrim = new THREE.Mesh(goldTrimGeo, mats.goldMat);
      goldTrim.position.set(0.0180, 0, sz);
      group.add(goldTrim);
    }

    return group;
  }

  private buildKneeKnuckle(mats: ReturnType<typeof this.createMechaMaterials>): THREE.Group {
    // CAD modeldeki Diz Eklemi: Koyu Mat STS3215 Servo + Gri Horn Göbeği + Kalın Düz Altın Horn Halkası
    const group = new THREE.Group();

    const servoGeo = new THREE.BoxGeometry(0.030, 0.038, 0.027);
    const servo = new THREE.Mesh(servoGeo, mats.hoseMat);
    servo.position.set(0.002, -0.002, 0);
    servo.castShadow = true;
    group.add(servo);

    const bandGeo = new THREE.BoxGeometry(0.031, 0.022, 0.028);
    const band = new THREE.Mesh(bandGeo, mats.carbonMat);
    band.position.set(0.002, -0.002, 0);
    group.add(band);

    const hornGeo = new THREE.CylinderGeometry(0.0092, 0.0092, 0.0345, 22);
    hornGeo.rotateX(Math.PI / 2);
    const horn = new THREE.Mesh(hornGeo, mats.chromeMat);
    group.add(horn);

    const goldCollarGeo = new THREE.CylinderGeometry(0.0134, 0.0134, 0.0024, 24);
    goldCollarGeo.rotateX(Math.PI / 2);
    for (const sz of [-0.0162, 0.0162]) {
      const collar = new THREE.Mesh(goldCollarGeo, mats.goldMat);
      collar.position.z = sz;
      group.add(collar);
    }

    return group;
  }

  private buildCalfSegment(mats: ReturnType<typeof this.createMechaMaterials>): THREE.Group {
    // CAD modeldeki 11/12_TIBIA_SHELL: Konik Karbon Üst Zırh + Cyan Şerit + Silindirik Alt Şaft + Altın Bilezik
    const group = new THREE.Group();
    const nomLen = 0.0912;

    const tibiaPlateGeo = this.createPerforatedCADLink(
      0.0125,
      0.28,
      0.0028,
      [
        { y: -0.14, r: 0.0022 },
        { y: 0.12, r: 0.0022 },
      ],
      0.0006,
      nomLen
    );

    for (const sz of [-0.0135, 0.0135]) {
      const plate = new THREE.Mesh(tibiaPlateGeo, mats.carbonMat);
      plate.position.set(0.002, -0.16, sz);
      plate.castShadow = true;
      group.add(plate);
    }

    // Üst Kaval Köprü Gövdesi & Cyan Telemetri Şeridi (compact_hero_3_4.png ile birebir!)
    const upperBridgeGeo = new THREE.BoxGeometry(0.022, 0.48, 0.026);
    const upperBridge = new THREE.Mesh(upperBridgeGeo, mats.carbonMat);
    upperBridge.position.set(0.002, -0.16, 0);
    upperBridge.castShadow = true;
    group.add(upperBridge);

    const cyanLineGeo = new THREE.BoxGeometry(0.0020, 0.36, 0.0052);
    const cyanLine = new THREE.Mesh(cyanLineGeo, mats.cyanEyeMat);
    cyanLine.position.set(0.0132, -0.15, 0);
    group.add(cyanLine);

    // Alt Silindirik Karbon/Titanyum Şaft + Altın Bilek Halkası
    const lowerTubeGeo = new THREE.CylinderGeometry(0.0072, 0.0085, 0.42, 16);
    const lowerTube = new THREE.Mesh(lowerTubeGeo, mats.titaniumMat);
    lowerTube.position.set(0.001, 0.21, 0);
    lowerTube.castShadow = true;
    group.add(lowerTube);

    const ankleCollarGeo = new THREE.CylinderGeometry(0.0098, 0.0098, 0.055, 18);
    const ankleCollar = new THREE.Mesh(ankleCollarGeo, mats.goldMat);
    ankleCollar.position.set(0.001, 0.38, 0);
    group.add(ankleCollar);

    return group;
  }

  private buildFootBall(mats: ReturnType<typeof this.createMechaMaterials>): THREE.Group {
    const group = new THREE.Group();

    // Top yerine dar (Ø15 mm) konik TPU tutucu pabuç + titanyum bilek yüksüğü + 3 tırnak (r <= 0.012 m fizik sınırı)
    const ankleCapGeo = new THREE.CylinderGeometry(0.0072, 0.0092, 0.010, 14);
    const ankleCap = new THREE.Mesh(ankleCapGeo, mats.titaniumMat);
    ankleCap.position.y = 0.005;
    ankleCap.castShadow = true;
    group.add(ankleCap);

    const goldRingGeo = new THREE.CylinderGeometry(0.0096, 0.0096, 0.003, 14);
    const goldRing = new THREE.Mesh(goldRingGeo, mats.goldMat);
    goldRing.position.y = 0.001;
    group.add(goldRing);

    const tpuTipGeo = new THREE.CylinderGeometry(0.0082, 0.0056, 0.008, 14);
    const tpuTip = new THREE.Mesh(tpuTipGeo, mats.rubberMat);
    tpuTip.position.y = -0.0045;
    tpuTip.castShadow = true;
    group.add(tpuTip);

    const tpuDomeGeo = new THREE.SphereGeometry(0.0056, 12, 10, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2);
    const tpuDome = new THREE.Mesh(tpuDomeGeo, mats.rubberMat);
    tpuDome.position.y = -0.0064;
    group.add(tpuDome);

    // 3 Yönlü Mikro Titanyum Kaya Tutucu Pençe (En alt ucu y = -0.0115m <= 0.012m fiziksel yarıçap içinde)
    const clawAngles = [-0.55, 0.55, Math.PI];
    for (const ang of clawAngles) {
      const clawGeo = new THREE.ConeGeometry(0.0026, 0.011, 8);
      clawGeo.rotateX(Math.PI / 2.65);
      const claw = new THREE.Mesh(clawGeo, mats.goldMat);
      claw.position.set(Math.sin(ang) * 0.0082, -0.0055, Math.cos(ang) * 0.0082);
      claw.rotation.y = ang;
      claw.castShadow = true;
      group.add(claw);
    }

    return group;
  }

  private buildFootHalo(mats: ReturnType<typeof this.createMechaMaterials>): THREE.Mesh {
    const geo = new THREE.TorusGeometry(0.018, 0.0024, 12, 24);
    const mesh = new THREE.Mesh(geo, mats.neonRingMat);
    mesh.rotation.x = -Math.PI / 2;
    return mesh;
  }

  /**
   * MuJoCo modelindeki bacak eklemlerini ve tüm fiziksel engelleri %100 birebir inşa eder.
   */
  public buildRobotFromMujoco(_model: any, _data?: any, _mujoco?: any): void {
    if (_model && _data) {
      this.syncObstaclesFromMujoco(_model, _data, _mujoco);
    }
    this.lastPoseData = _data ?? null;
    if (_mujoco && _model) {
      try {
        this.heavyBallBodyId = _mujoco.mj_name2id(_model, 1, 'heavy_cannonball');
      } catch {
        this.heavyBallBodyId = -1;
      }
    }

    const numLegs = _model?.nu ? Math.floor(_model.nu / 3) : 8;
    // Aynı eklem sayısına sahip robot zaten kuruluysa GPU mesh/materyallerini yeniden üretme
    if (this.mechaLegs.length === numLegs && this.mechaTorsoGroup !== null) {
      return;
    }

    this.disposeObjectTree(this.robotGroup);
    this.disposeObjectTree(this.footHaloGroup);
    while (this.robotGroup.children.length > 0) {
      this.robotGroup.remove(this.robotGroup.children[0]);
    }
    while (this.footHaloGroup.children.length > 0) {
      this.footHaloGroup.remove(this.footHaloGroup.children[0]);
    }
    this.mechaLegs = [];
    this.geomMeshes = [];

    const mats = this.createMechaMaterials();

    // 1. Torso Grubu
    this.mechaTorsoGroup = this.buildMechaTorso(mats);
    this.robotGroup.add(this.mechaTorsoGroup);

    // 2. Kapalı Kinematik Zincir Rig'i (Bacak sayısına göre dinamik Body ID eşleşmesi)
    const legBodyMap: [number, number, number, number][] = [];
    for (let i = 0; i < numLegs; i++) {
      const b0 = 2 + i * 4;
      legBodyMap.push([b0, b0 + 1, b0 + 2, b0 + 3]);
    }

    for (let i = 0; i < numLegs; i++) {
      const coxaMesh = this.buildCoxaSegment(mats);
      const hipKnuckle = this.buildHipKnuckle(mats);
      const thighGroup = this.buildThighSegment(mats);
      const kneeKnuckle = this.buildKneeKnuckle(mats);
      const calfMesh = this.buildCalfSegment(mats);
      const footBall = this.buildFootBall(mats);
      const footHalo = this.buildFootHalo(mats);

      this.robotGroup.add(coxaMesh);
      this.robotGroup.add(hipKnuckle);
      this.robotGroup.add(thighGroup);
      this.robotGroup.add(kneeKnuckle);
      this.robotGroup.add(calfMesh);
      this.robotGroup.add(footBall);
      this.footHaloGroup.add(footHalo);

      this.mechaLegs.push({
        coxaMesh,
        hipKnuckle,
        thighGroup,
        kneeKnuckle,
        calfMesh,
        footBall,
        footHalo,
        bodyIndices: legBodyMap[i],
      });
    }
  }

  /**
   * İki 3D eklem noktası arasına bir segmenti bacak düzleminde (burulmasız / twist-free) milimetrik kilitler.
   */
  private alignSegment(
    mesh: THREE.Object3D,
    pA: THREE.Vector3,
    pB: THREE.Vector3,
    hingeAxis?: THREE.Vector3
  ): void {
    const dir = this.tmpDir.subVectors(pB, pA);
    const len = dir.length();
    mesh.position.addVectors(pA, pB).multiplyScalar(0.5);
    mesh.scale.set(1, len, 1);
    if (len > 0.0001) {
      const yAxis = dir.normalize();
      if (hingeAxis && hingeAxis.lengthSq() > 0.0001) {
        const zAxis = this.tmpZAxis.copy(hingeAxis).normalize();
        const xAxis = this.tmpXAxis.crossVectors(yAxis, zAxis).normalize();
        zAxis.crossVectors(xAxis, yAxis).normalize();
        this.tmpSegMat.makeBasis(xAxis, yAxis, zAxis);
        mesh.quaternion.setFromRotationMatrix(this.tmpSegMat);
      } else {
        mesh.quaternion.setFromUnitVectors(this.UP_VECTOR, yAxis);
      }
    }
  }

  private getSimPoint(xpos: Float64Array | number[], bodyId: number, out: THREE.Vector3): THREE.Vector3 {
    const idx = bodyId * 3;
    const simX = xpos[idx + 0];
    const simY = xpos[idx + 1];
    const simZ = xpos[idx + 2];
    return out.set(-simY, simZ, simX);
  }

  /**
   * Ayak temas durumuna göre ayak uçlarındaki LED halkalarını yeşil (temas) veya cyan (hava) yapar.
   */
  public updateFootVisuals(feetContact: boolean[]): void {
    for (let i = 0; i < Math.min(this.mechaLegs.length, feetContact.length); i++) {
      this.mechaLegs[i].footHalo.visible = false;
    }
  }

  /**
   * MuJoCo simülasyonundan gelen pozisyon ve matrisleri robot iskeletine uygular.
   */
  public updateGeomPoses(data: any, defaultPose?: Float32Array | number[]): void {
    const xmTop = data?.xmat;
    const torsoValid =
      data?.xpos &&
      xmTop &&
      data.xpos.length >= 6 &&
      xmTop.length >= 18 &&
      Number.isFinite(data.xpos[3]) &&
      Number.isFinite(data.xpos[4]) &&
      Number.isFinite(data.xpos[5]) &&
      Number.isFinite(xmTop[9]) &&
      xmTop[9] * xmTop[9] + xmTop[10] * xmTop[10] + xmTop[11] * xmTop[11] > 0.5;
    if (!torsoValid) return;

    // 1 & 2. Procedural Torso & Legs (Yalnızca procedural görünüm aktifken tam güncelle, aksi halde sadece ayak halolarını güncelle)
    if (this.robotGroup.visible) {
      if (this.mechaTorsoGroup && data.xpos && data.xpos.length >= 6) {
        const simX = data.xpos[3], simY = data.xpos[4], simZ = data.xpos[5];
        this.mechaTorsoGroup.position.set(-simY, simZ, simX);

        const m00 = data.xmat[9], m01 = data.xmat[10], m02 = data.xmat[11];
        const m10 = data.xmat[12], m11 = data.xmat[13], m12 = data.xmat[14];
        const m20 = data.xmat[15], m21 = data.xmat[16], m22 = data.xmat[17];

        this.tmpRotMat.set(
          m11, -m12, -m10, 0,
          -m21, m22, m20, 0,
          -m01, m02, m00, 0,
          0, 0, 0, 1
        );
        this.mechaTorsoGroup.setRotationFromMatrix(this.tmpRotMat);
      }

      if (this.mechaLegs.length > 0 && data.xpos && data.xpos.length >= (2 + this.mechaLegs.length * 4) * 3) {
        for (let k = 0; k < this.mechaLegs.length; k++) {
          const leg = this.mechaLegs[k];
          const [bYaw, bHip, bKnee, bFoot] = leg.bodyIndices;

          const pCoxa = this.getSimPoint(data.xpos, bYaw, this.tmpVecA);
          const pHip = this.getSimPoint(data.xpos, bHip, this.tmpPHip);
          const pKnee = this.getSimPoint(data.xpos, bKnee, this.tmpPKnee);
          const pFoot = this.getSimPoint(data.xpos, bFoot, this.tmpVecB);

          const radial = this.tmpRadial.set(pFoot.x - pCoxa.x, 0, pFoot.z - pCoxa.z);
          if (radial.lengthSq() < 0.0001) radial.set(1, 0, 0);
          radial.normalize();
          const hingeAxis = this.tmpHinge.crossVectors(this.UP_VECTOR, radial).normalize();

          this.tmpKnuckleMat.makeBasis(radial, this.UP_VECTOR, hingeAxis);

          this.alignSegment(leg.coxaMesh, pCoxa, pHip, hingeAxis);
          leg.hipKnuckle.position.copy(pHip);
          leg.hipKnuckle.quaternion.setFromRotationMatrix(this.tmpKnuckleMat);

          this.alignSegment(leg.thighGroup, pHip, pKnee, hingeAxis);
          leg.kneeKnuckle.position.copy(pKnee);
          leg.kneeKnuckle.quaternion.setFromRotationMatrix(this.tmpKnuckleMat);

          this.alignSegment(leg.calfMesh, pKnee, pFoot, hingeAxis);
          leg.footBall.position.copy(pFoot);
          leg.footBall.rotation.y = Math.atan2(radial.x, radial.z);
          leg.footHalo.position.set(pFoot.x, Math.max(0.002, pFoot.y - 0.0105), pFoot.z);
          leg.footHalo.rotation.set(-Math.PI / 2, 0, 0);
          const inContact = pFoot.y < 0.016;
          if (inContact && !this.footWasContact[k]) {
            this.spawnFootstepRipple(pFoot.x, Math.max(0.0035, pFoot.y - 0.009), pFoot.z);
          }
          this.footWasContact[k] = inContact;
        }
      }
    } else if (
      this.footHaloGroup.visible &&
      this.mechaLegs.length > 0 &&
      data.xpos &&
      data.xpos.length >= (2 + this.mechaLegs.length * 4) * 3
    ) {
      for (let k = 0; k < this.mechaLegs.length; k++) {
        const leg = this.mechaLegs[k];
        const bFoot = leg.bodyIndices[3];
        const pFoot = this.getSimPoint(data.xpos, bFoot, this.tmpVecB);
        leg.footHalo.position.set(pFoot.x, Math.max(0.002, pFoot.y - 0.0105), pFoot.z);
        leg.footHalo.rotation.set(-Math.PI / 2, 0, 0);
        const inContact = pFoot.y < 0.016;
        if (inContact && !this.footWasContact[k]) {
          this.spawnFootstepRipple(pFoot.x, Math.max(0.0035, pFoot.y - 0.009), pFoot.z);
        }
        this.footWasContact[k] = inContact;
      }
    }

    // Gercek CAD Skin: her segment simulasyon eklemlerine birebir kilitlenir
    this.updateCadSkinPoses(data);

    // Ana gölge kamerasını robotun üzerinde dar tut (~1 mm gölge çözünürlüğü)
    if (this.sunLight && data.xpos && data.xpos.length >= 6) {
      const tx = -data.xpos[4];
      const ty = data.xpos[5];
      const tz = data.xpos[3];
      this.sunLight.target.position.set(tx, ty, tz);
      this.sunLight.position.set(tx + 3.5, ty + 7.0, tz + 2.5);
      this.sunLight.target.updateMatrixWorld();
    }

    // Özel 3D Model Grubu Senkronizasyonu (Gövde konumu ve yönelimi)
    if (this.customModelGroup && this.customModelGroup.visible && data.xpos && data.xpos.length >= 6) {
      // Body 1 (Torso) pozisyonu: data.xpos[3..5]
      const simX = data.xpos[3], simY = data.xpos[4], simZ = data.xpos[5];

      // KESİN ZEMİN KALKANI (Floor Collision Shield):
      // Modelin en alt noktasının zemin ızgarasının (Y = 0.002) altına inmesini matematiksel olarak engeller.
      const minRequiredY = Math.abs(this.customModelMinY) + 0.005;
      const safeVisY = Math.max(minRequiredY, simZ);
      this.customModelGroup.position.set(-simY, safeVisY, simX);

      // Body 1 (Torso) rotasyon matrisi: data.xmat[9..17]
      const m00 = data.xmat[9], m01 = data.xmat[10], m02 = data.xmat[11];
      const m10 = data.xmat[12], m11 = data.xmat[13], m12 = data.xmat[14];
      const m20 = data.xmat[15], m21 = data.xmat[16], m22 = data.xmat[17];

      this.tmpRotMat.set(
        m11, -m12, -m10, 0,
        -m21, m22, m20, 0,
        -m01, m02, m00, 0,
        0, 0, 0, 1
      );
      this.customModelGroup.setRotationFromMatrix(this.tmpRotMat);

      // 8 Bacağın Ayrı Ayrı Eklemlerle Canlandırılması (Robot Spider & Wolf Spider)
      if (this.customLegBindings.length === 8 && data.qpos && data.qpos.length >= 31) {
        for (let k = 0; k < 8; k++) {
          const binding = this.customLegBindings[k];
          const qYaw = data.qpos[7 + k * 3 + 0];
          const qHip = data.qpos[7 + k * 3 + 1];
          const qKnee = data.qpos[7 + k * 3 + 2];
          const refYaw = defaultPose ? (defaultPose[k * 3 + 0] ?? 0) : 0;
          const refHip = defaultPose ? (defaultPose[k * 3 + 1] ?? 0) : 0;
          const refKnee = defaultPose ? (defaultPose[k * 3 + 2] ?? 0) : 0;

          const dYaw = qYaw - refYaw;
          const dHip = qHip - refHip;
          const dKnee = qKnee - refKnee;
          const isRight = (k % 2 === 1);

          if (this.activeSkin === 'robot_spider') {
            if (binding.pivotGroup && binding.initialRot) {
              // Yaw: Y ekseninde ileri-geri açılma
              binding.pivotGroup.rotation.y = binding.initialRot.y + (isRight ? -dYaw : dYaw);
              // Hip: Adım atarken bacağı yukarı kaldırma ve öne savurma
              binding.pivotGroup.rotation.x = binding.initialRot.x + (isRight ? -dHip : dHip) * 0.8 - dKnee * 0.4;
              // Roll: Yana adım esnemesi
              binding.pivotGroup.rotation.z = binding.initialRot.z + (isRight ? -dHip * 0.2 : dHip * 0.2);
            }
          } else if (this.activeSkin === 'wolf_spider') {
            if (binding.yawBone && binding.initialYawRot) {
              binding.yawBone.rotation.z = binding.initialYawRot.z + (isRight ? -dYaw : dYaw) * 0.45;
            }
            if (binding.hipBone && binding.initialHipRot) {
              binding.hipBone.rotation.x = binding.initialHipRot.x + (isRight ? -dHip : dHip) * 0.45;
            }
            if (binding.kneeBone && binding.initialKneeRot) {
              binding.kneeBone.rotation.x = binding.initialKneeRot.x + (isRight ? -dKnee : dKnee) * 0.35;
            }
          }
        }
      }
    }

    // 3. Dinamik Fiziksel Tuğlalar & Çakıl Taşları (Freejoint Body Synchronizer + 2.5D Terrain Sync)
    this.dynamicObbScratch.length = 0;
    if (this.dynamicDebrisMeshes.length > 0 && data.xpos && data.xmat) {
      for (const item of this.dynamicDebrisMeshes) {
        if (item.bodyId < 0 && this.lastMujocoArgs?.model && this.lastMujocoArgs?.mujoco) {
          try {
            item.bodyId = this.lastMujocoArgs.mujoco.mj_name2id(this.lastMujocoArgs.model, 1, item.mesh.name);
          } catch {
            item.bodyId = -1;
          }
        }

        if (item.bodyId >= 0 && data.xpos.length >= (item.bodyId + 1) * 3) {
          const simX = data.xpos[item.bodyId * 3 + 0];
          const simY = data.xpos[item.bodyId * 3 + 1];
          const simZ = data.xpos[item.bodyId * 3 + 2];

          // MuJoCo sim: X=ileri, Y=sol, Z=yukarı -> Three.js: X = -simY, Y = simZ, Z = simX
          item.mesh.position.set(-simY, simZ, simX);

          // Rotasyon matrisi: data.xmat[bodyId*9 .. bodyId*9+8]
          const mIdx = item.bodyId * 9;
          if (data.xmat.length >= mIdx + 9) {
            const m00 = data.xmat[mIdx + 0], m01 = data.xmat[mIdx + 1], m02 = data.xmat[mIdx + 2];
            const m10 = data.xmat[mIdx + 3], m11 = data.xmat[mIdx + 4], m12 = data.xmat[mIdx + 5];
            const m20 = data.xmat[mIdx + 6], m21 = data.xmat[mIdx + 7], m22 = data.xmat[mIdx + 8];

            this.tmpRotMat.set(
              m11, -m12, -m10, 0,
              -m21, m22, m20, 0,
              -m01, m02, m00, 0,
              0, 0, 0, 1
            );
            item.mesh.setRotationFromMatrix(this.tmpRotMat);

            const u = item.mesh.userData;
            if (u?.dynamic && u.type !== 'seesaw' && Array.isArray(u.size)) {
              const dx = u.size[0] ?? 0.11;
              const dy = u.size[1] ?? 0.068;
              const dz = u.size[2] ?? 0.022;
              const yaw = Math.atan2(m10, m00);
              const topZ = u.type === 'blender_mesh' ? simZ + dz : simZ + dz * 0.5;
              this.dynamicObbScratch.push({
                cx: simX,
                cy: simY,
                topZ,
                hx: dx * 0.5,
                hy: dy * 0.5,
                cosYaw: Math.cos(yaw),
                sinYaw: Math.sin(yaw),
              });
            }
          }
        }
      }
    }
    this.terrainCourse?.setDynamicOBBs(this.dynamicObbScratch);

    // 4. Dinamik 3.5 kg Ağır Darbe Topu (Heavy Cannonball) Görsel Senkronizasyonu
    if (this.heavyBallMesh && data.xpos) {
      if (this.heavyBallBodyId < 0 && this.lastMujocoArgs?.model && this.lastMujocoArgs?.mujoco) {
        try {
          this.heavyBallBodyId = this.lastMujocoArgs.mujoco.mj_name2id(this.lastMujocoArgs.model, 1, 'heavy_cannonball');
        } catch {
          this.heavyBallBodyId = -1;
        }
      }

      if (this.heavyBallBodyId >= 0 && data.xpos.length >= (this.heavyBallBodyId + 1) * 3) {
        const simX = data.xpos[this.heavyBallBodyId * 3 + 0];
        const simY = data.xpos[this.heavyBallBodyId * 3 + 1];
        const simZ = data.xpos[this.heavyBallBodyId * 3 + 2];
        this.heavyBallMesh.position.set(-simY, simZ, simX);

        const mIdx = this.heavyBallBodyId * 9;
        if (data.xmat && data.xmat.length >= mIdx + 9) {
          const m00 = data.xmat[mIdx + 0], m01 = data.xmat[mIdx + 1], m02 = data.xmat[mIdx + 2];
          const m10 = data.xmat[mIdx + 3], m11 = data.xmat[mIdx + 4], m12 = data.xmat[mIdx + 5];
          const m20 = data.xmat[mIdx + 6], m21 = data.xmat[mIdx + 7], m22 = data.xmat[mIdx + 8];

          this.tmpRotMat.set(
            m11, -m12, -m10, 0,
            -m21, m22, m20, 0,
            -m01, m02, m00, 0,
            0, 0, 0, 1
          );
          this.heavyBallMesh.setRotationFromMatrix(this.tmpRotMat);
        }
      }
    }
  }


  private clampOrbitCameraAboveTerrain(): void {
    if (
      !Number.isFinite(this.camera.position.x) ||
      !Number.isFinite(this.camera.position.y) ||
      !Number.isFinite(this.camera.position.z)
    ) {
      return;
    }
    const camSimX = this.camera.position.z;
    const camSimY = -this.camera.position.x;
    const rawGroundZ = this.terrainCourse ? this.terrainCourse.getTerrainHeight(camSimX, camSimY) : 0;
    const groundZ = sanitizeFinite(rawGroundZ, 0);
    const minY = Math.max(0, groundZ) + CAMERA_CONTRACT.terrainClearanceM;
    if (this.camera.position.y < minY) {
      this.camera.position.y = minY;
    }
  }

  public getActiveCamera(): THREE.PerspectiveCamera {
    return this.fpvMode ? this.mainFpvCamera : this.camera;
  }

  public resetOrbitCameraToRobot(): void {
    const rx = sanitizeFinite(this.lastSimPos[0], 0);
    const ry = sanitizeFinite(this.lastSimPos[1], 0);
    const rz = sanitizeFinite(this.lastSimPos[2], 0.08);
    const yaw = sanitizeFinite(this.lastSimYaw, 0);

    const targetX = -ry;
    const targetY = rz + 0.15;
    const targetZ = rx;

    const backM = 1.25;
    const sideM = 0.35;
    const upM = 0.68;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const camSimX = rx - backM * cosY + sideM * sinY;
    const camSimY = ry - backM * sinY - sideM * cosY;

    this.controls.target.set(targetX, targetY, targetZ);
    this.camera.position.set(-camSimY, rz + upM, camSimX);
    this.clampOrbitCameraAboveTerrain();
    this.controls.update();
  }

  public followTarget(targetPos: THREE.Vector3, dt: number = 1 / 60): void {
    if (this.fpvMode) {
      return;
    }
    if (
      !Number.isFinite(targetPos.x) ||
      !Number.isFinite(targetPos.y) ||
      !Number.isFinite(targetPos.z)
    ) {
      return;
    }
    if (
      !Number.isFinite(this.controls.target.x) ||
      !Number.isFinite(this.controls.target.y) ||
      !Number.isFinite(this.controls.target.z) ||
      !Number.isFinite(this.camera.position.x) ||
      !Number.isFinite(this.camera.position.y) ||
      !Number.isFinite(this.camera.position.z)
    ) {
      this.controls.target.set(targetPos.x, targetPos.y + 0.15, targetPos.z);
      this.camera.position.set(targetPos.x + 1.2, targetPos.y + 0.85, targetPos.z - 0.85);
      this.clampOrbitCameraAboveTerrain();
      return;
    }
    // Frame-rate-independent exponential smoothing (Smooth Chase Cam)
    const alpha = 1 - Math.exp(-CAMERA_CONTRACT.chaseSmoothLambda * clampDt(dt));
    this.followTargetTmp.set(targetPos.x, targetPos.y + 0.15, targetPos.z);
    this.followDeltaTmp.copy(this.controls.target);
    this.controls.target.lerp(this.followTargetTmp, alpha);
    this.followDeltaTmp.subVectors(this.controls.target, this.followDeltaTmp);
    this.camera.position.add(this.followDeltaTmp);
    this.clampOrbitCameraAboveTerrain();
  }

  /**
   * Özel GLTF/GLB modeli yükler, otomatik olarak 0.75m boyutuna ölçekler ve ayakları zemine oturtur.
   */
  public async loadCustomModel(url: string, skinName: 'robot_spider' | 'wolf_spider'): Promise<void> {
    if (this.customModelGroup) {
      this.disposeObjectTree(this.customModelGroup);
      this.scene.remove(this.customModelGroup);
      this.customModelGroup = null;
    }

    const gltf = await this.gltfLoader.loadAsync(url);
    this.customModelGroup = new THREE.Group();
    const model = gltf.scene;

    // Gölgeler ve PBR materyaller
    model.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        child.castShadow = true;
        child.receiveShadow = true;
        const mat = (child as THREE.Mesh).material as THREE.MeshStandardMaterial;
        if (mat) {
          mat.roughness = 0.4;
          mat.metalness = 0.6;
        }
      }
    });

    // GLTF modellerinin kafası geleneksel olarak -Z yönüne bakar.
    // MuJoCo simülasyonunda +X (İleri) Three.js sahnesinde +Z'ye eşlendiğinden,
    // modelin kafasının hareket yönüne bakması için Y ekseninde 180° (Math.PI) döndürüyoruz.
    model.rotation.y = Math.PI;
    model.updateMatrixWorld(true);

    // 1. Orijinal BoundingBox hesapla
    const initialBox = new THREE.Box3().setFromObject(model);
    const size = initialBox.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.z); // Yatay genişlik

    // 2. Hedef Boyut: 1.20 metre genişlik (Tok, iri ve heybetli örümcek)
    const targetSpan = 1.20;
    const autoScale = targetSpan / Math.max(maxDim, 0.001);
    model.scale.set(autoScale, autoScale, autoScale);
    model.updateMatrixWorld(true);

    // 3. Ayakları tam zemine oturt ve merkezle
    const scaledBox = new THREE.Box3().setFromObject(model);
    const centerX = (scaledBox.max.x + scaledBox.min.x) / 2;
    const centerZ = (scaledBox.max.z + scaledBox.min.z) / 2;

    const nominalTorsoHeight = 0.368;
    model.position.x = -centerX;
    model.position.z = -centerZ;
    model.position.y = -scaledBox.min.y - nominalTorsoHeight;
    this.customModelMinY = -nominalTorsoHeight;

    // 4. 8 Bacağın Ayrı Ayrı Mafsallara ve Kemiklere Bağlanması
    this.customLegBindings = [];

    if (skinName === 'wolf_spider') {
      // Model 180° döndürüldüğünde, modelin mesh üzerindeki R kemikleri MuJoCo sol tarafına (L),
      // L kemikleri ise MuJoCo sağ tarafına (R) tam olarak oturur.
      const legOrder = [
        { side: 'R', idx: 1 },
        { side: 'L', idx: 1 },
        { side: 'R', idx: 2 },
        { side: 'L', idx: 2 },
        { side: 'R', idx: 3 },
        { side: 'L', idx: 3 },
        { side: 'R', idx: 4 },
        { side: 'L', idx: 4 },
      ];

      for (let k = 0; k < 8; k++) {
        const { side, idx } = legOrder[k];
        let yawBone: THREE.Bone | undefined;
        let hipBone: THREE.Bone | undefined;
        let kneeBone: THREE.Bone | undefined;

        model.traverse((child) => {
          if ((child as THREE.Bone).isBone) {
            const name = child.name;
            if (name.includes(`LegSegmentA${side}00${idx}`)) yawBone = child as THREE.Bone;
            if (name.includes(`LegSegmentB${side}00${idx}`)) hipBone = child as THREE.Bone;
            if (name.includes(`LegSegmentD${side}00${idx}`)) kneeBone = child as THREE.Bone;
          }
        });

        this.customLegBindings.push({
          yawBone,
          hipBone,
          kneeBone,
          initialYawRot: yawBone ? yawBone.rotation.clone() : undefined,
          initialHipRot: hipBone ? hipBone.rotation.clone() : undefined,
          initialKneeRot: kneeBone ? kneeBone.rotation.clone() : undefined,
        });
      }
    }

    this.customModelGroup.add(model);
    this.scene.add(this.customModelGroup);
    this.setSkin(skinName);

    // Kamerayı robota odakla
    this.controls.target.set(0, 0.25, 0);
    this.camera.position.set(1.4, 0.8, 1.4);
  }

  public setSkin(skin: SkinName): void {
    this.activeSkin = skin;
    this.robotGroup.visible = skin === 'procedural';
    this.footHaloGroup.visible = skin === 'procedural' || skin === 'cad_real';
    if (this.customModelGroup) this.customModelGroup.visible = skin === 'robot_spider' || skin === 'wolf_spider';
    for (const entry of this.cadSkinCache.values()) {
      entry.group.visible = false;
    }
    if (this.cadSkinGroup) this.cadSkinGroup.visible = skin === 'cad_real';
  }

  /**
   * VTK 35° creased-normal GLB mesh'lerini stüdyo PBR malzemeleri ve çift taraflı gölgeyle grup halinde çıkarır.
   */
  private extractCadTemplates(gltfScene: THREE.Object3D): Map<string, THREE.Group> {
    gltfScene.updateMatrixWorld(true);
    const templates = new Map<string, THREE.Group>();
    const meshes: THREE.Mesh[] = [];
    gltfScene.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
    });

    // Stüdyo PBR paleti: FDM/PETG-CF parçalarda düşük envMap (sıfır plastik parlaması), metallerde sakin ton
    const cadPalette: Record<string, { hex: number; metal: number; rough: number; env: number }> = {
      carbon: { hex: 0x363d48, metal: 0.12, rough: 0.48, env: 0.52 },
      titanium: { hex: 0x5c6674, metal: 0.42, rough: 0.30, env: 0.72 },
      chrome: { hex: 0xdce2ec, metal: 0.76, rough: 0.18, env: 1.05 },
      stainless: { hex: 0xcbd5e1, metal: 0.80, rough: 0.24, env: 0.90 },
      brass: { hex: 0xc49a3a, metal: 0.72, rough: 0.28, env: 0.85 },
      gold: { hex: 0x222730, metal: 0.52, rough: 0.34, env: 0.62 },
      servo_dark: { hex: 0x262b34, metal: 0.14, rough: 0.52, env: 0.45 },
      heatshrink_black: { hex: 0x171a20, metal: 0.04, rough: 0.72, env: 0.35 },
      tpu: { hex: 0x1e2228, metal: 0.02, rough: 0.88, env: 0.30 },
      cyan: { hex: 0x10e8ff, metal: 0.08, rough: 0.12, env: 0.80 },
      amber: { hex: 0xf59e0b, metal: 0.22, rough: 0.15, env: 0.80 },
      dark_glass: { hex: 0x12161f, metal: 0.55, rough: 0.08, env: 1.10 },
      lipo_blue: { hex: 0x2b5b9e, metal: 0.14, rough: 0.45, env: 0.50 },
      pcb_green: { hex: 0x1e6f43, metal: 0.20, rough: 0.40, env: 0.55 },
      pcb_blue: { hex: 0x1d4ed8, metal: 0.18, rough: 0.38, env: 0.55 },
      term_green: { hex: 0x16a34a, metal: 0.08, rough: 0.46, env: 0.45 },
    };

    const matCache = new Map<string, THREE.MeshStandardMaterial>();
    for (const src of meshes) {
      const tag = src.name.includes('__') ? src.name : (src.parent?.name ?? '');
      const [seg, matKey = ''] = tag.split('__');
      if (!seg) continue;

      const geo = src.geometry.clone();
      geo.applyMatrix4(src.matrixWorld);
      if (!geo.attributes.normal) geo.computeVertexNormals();
      geo.computeBoundingSphere();

      const srcMat = src.material as THREE.MeshStandardMaterial;
      const isVisorLed = matKey.startsWith('visor_led_');
      const isDiagLed = matKey.startsWith('diag_led_');
      const pSpec = cadPalette[matKey];
      const cacheKey = isVisorLed || isDiagLed
        ? matKey
        : (pSpec ? matKey : `${matKey}:${srcMat?.color ? srcMat.color.getHexString() : '5c6674'}`);
      let mat = matCache.get(cacheKey);
      if (!mat) {
        if (isVisorLed) {
          mat = createVisorLedMaterial();
          this.visorLedMats.set(matKey, mat);
        } else if (isDiagLed) {
          mat = createDiagLedMaterial(matKey === 'diag_led_warn');
          this.diagLedMats.set(matKey, mat);
        } else {
          mat = new THREE.MeshStandardMaterial({
            color: pSpec ? new THREE.Color(pSpec.hex) : (srcMat?.color ? srcMat.color.clone() : new THREE.Color(0x5c6674)),
            metalness: pSpec ? pSpec.metal : (srcMat?.metalness ?? 0.30),
            roughness: pSpec ? pSpec.rough : (srcMat?.roughness ?? 0.45),
            envMapIntensity: pSpec ? pSpec.env : 0.65,
          });
          if (matKey === 'dark_glass') {
            configureDarkGlassMaterial(mat);
          } else if (matKey === 'cyan' || matKey === 'amber') {
            mat.emissive = mat.color.clone();
            mat.emissiveIntensity = matKey === 'cyan' ? 1.35 : 1.05;
            mat.toneMapped = false;
          }
        }
        matCache.set(cacheKey, mat);
      }

      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = tag;
      const isEmissive = isVisorLed || matKey === 'cyan' || matKey === 'amber';
      if (isVisorLed) mesh.renderOrder = 3;
      else if (matKey === 'dark_glass') mesh.renderOrder = 2;
      mesh.castShadow = !isEmissive && matKey !== 'dark_glass';
      mesh.receiveShadow = !isEmissive;

      let grp = templates.get(seg);
      if (!grp) {
        grp = new THREE.Group();
        grp.name = `cad_${seg}`;
        templates.set(seg, grp);
      }
      grp.add(mesh);
    }
    return templates;
  }

  /**
   * Gercek CAD skin'ini (build123d -> GLB) yukler ve her bacak icin segment kopyalarini olusturur.
   * GLB node isimleri "<segment>__<materyal>" bicimindedir; koordinatlar MuJoCo cercevesinde (m).
   */
  public async loadCadSkin(preset: 'compact' | 'pi5' = 'compact'): Promise<void> {
    this.cadActivePreset = preset;
    let cached = this.cadSkinCache.get(preset);
    if (!cached) {
      if (!this.cadSkinLoading) {
        this.cadSkinLoading = this.buildCadSkin(preset).finally(() => {
          this.cadSkinLoading = null;
        });
      }
      await this.cadSkinLoading;
      cached = this.cadSkinCache.get(preset);
    }
    if (cached) {
      this.cadSkinGroup = cached.group;
      this.cadSkinTorso = cached.torso;
      this.cadSkinLegs = cached.legs;
    }
    if (this.customModelGroup) this.customModelGroup.visible = false;
    this.setSkin('cad_real');
    if (this.lastPoseData) this.updateCadSkinPoses(this.lastPoseData);
  }

  private lastPoseData: any = null;

  private async buildCadSkin(preset: 'compact' | 'pi5'): Promise<void> {
    const base = `/assets/hexapod_cad/hexapod_cad_${preset}`;
    const [gltf, meta] = await Promise.all([
      this.gltfLoader.loadAsync(`${base}.glb?v=20270101`),
      fetch(`${base}.json?v=20270101`)
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null),
    ]);
    let lenMeta = { coxa: 0.056, femur: 0.096, tibia: 0.120 };
    if (meta && typeof meta.coxa_len_m === 'number') {
      lenMeta = { coxa: meta.coxa_len_m, femur: meta.femur_len_m, tibia: meta.tibia_len_m };
    }

    const templates = this.extractCadTemplates(gltf.scene);
    // Kaynak GLB geometri ve dokularını şablonlar çıkarıldıktan hemen sonra serbest bırak
    this.disposeObjectTree(gltf.scene);

    const need = ['torso', 'coxa', 'femur', 'tibia'];
    for (const n of need) {
      if (!templates.has(n)) throw new Error(`CAD GLB icinde '${n}' segmenti bulunamadi.`);
    }

    // GLB export sirasinda Three.js uzayina cevrildigi icin root identity (det=+1) kalir
    const root = new THREE.Group();
    root.name = 'cad_real_skin';
    root.matrixAutoUpdate = false;
    root.matrix.identity();

    const prep = (o: THREE.Object3D): THREE.Object3D => {
      o.matrixAutoUpdate = false;
      root.add(o);
      return o;
    };

    const torso = prep(templates.get('torso')!);
    const legs: CadSkinLeg[] = [];
    const numLegs = 6;
    for (let i = 0; i < numLegs; i++) {
      legs.push({
        coxa: prep(templates.get('coxa')!.clone()),
        femur: prep(templates.get('femur')!.clone()),
        tibia: prep(templates.get('tibia')!.clone()),
        coxaExtraYawZ: 0,
      });
    }

    root.visible = false;
    this.scene.add(root);
    this.cadSkinCache.set(preset, { group: root, torso, legs, len: lenMeta });
  }

  /** MuJoCo cercevesindeki eksenleri Three.js uzayina (det=+1) donusturup matrisi yazar. */
  private setCadMatrix(
    obj: THREE.Object3D,
    origin: THREE.Vector3,
    x: THREE.Vector3, kx: number,
    y: THREE.Vector3, ky: number,
    z: THREE.Vector3, kz: number
  ): void {
    const T = this.cadTmp;
    T.a.set(+y.y, -y.z, -y.x).multiplyScalar(ky);
    T.b.set(-z.y, +z.z, +z.x).multiplyScalar(kz);
    T.c.set(-x.y, +x.z, +x.x).multiplyScalar(kx);
    T.o.set(-origin.y, origin.z, origin.x);
    obj.matrix.makeBasis(T.a, T.b, T.c).setPosition(T.o);
    obj.matrixWorldNeedsUpdate = true;
  }

  /**
   * 1:1 CAD segmentlerini MuJoCo govde pozisyonlarina (xpos/xmat) bosluksuz kilitler.
   */
  private updateCadSkinPoses(data: any): void {
    if (data) this.lastPoseData = data;
    if (!this.cadSkinGroup || !this.cadSkinGroup.visible || !this.cadSkinTorso || !data) return;
    const xp = data.xpos, xm = data.xmat;
    if (!xp || !xm || xp.length < 6 || xm.length < 18) return;

    const T = this.cadTmp;
    const setBody1to1 = (obj: THREE.Object3D, b: number) => {
      const m = b * 9;
      const rNorm = xm[m] * xm[m] + xm[m + 1] * xm[m + 1] + xm[m + 2] * xm[m + 2];
      if (
        !Number.isFinite(rNorm) ||
        rNorm < 0.5 ||
        !Number.isFinite(xp[b * 3]) ||
        !Number.isFinite(xp[b * 3 + 1]) ||
        !Number.isFinite(xp[b * 3 + 2])
      ) {
        return;
      }
      T.o.set(xp[b * 3], xp[b * 3 + 1], xp[b * 3 + 2]);
      T.tx.set(xm[m + 0], xm[m + 3], xm[m + 6]);
      T.ty.set(xm[m + 1], xm[m + 4], xm[m + 7]);
      T.tz.set(xm[m + 2], xm[m + 5], xm[m + 8]);
      this.setCadMatrix(obj, T.o, T.tx, 1, T.ty, 1, T.tz, 1);
    };

    // 1. Govde (b=1, 1:1 uretim olcusu)
    setBody1to1(this.cadSkinTorso, 1);

    // 2. 6 Bacak x 3 Eklem (Coxa=bYaw, Femur=bHip, Tibia=bKnee — 0.00 mm sifir projeksiyon hatasi)
    const n = Math.min(this.cadSkinLegs.length, this.mechaLegs.length);
    for (let k = 0; k < this.cadSkinLegs.length; k++) {
      const skin = this.cadSkinLegs[k];
      const visible = k < n;
      skin.coxa.visible = skin.femur.visible = skin.tibia.visible = visible;
      if (!visible) continue;

      const [bYaw, bHip, bKnee] = this.mechaLegs[k].bodyIndices;
      if (xp.length < (bKnee + 1) * 3 || xm.length < (bKnee + 1) * 9) continue;

      setBody1to1(skin.coxa, bYaw);
      setBody1to1(skin.femur, bHip);
      setBody1to1(skin.tibia, bKnee);
    }
  }

  public setVisorMotionState(speedNorm: number, mode: string): void {
    this.visorSpeedNorm = Math.max(0, Math.min(1, speedNorm));
    this.visorMode = mode;
  }

  private updateVisorLeds(nowMs: number): void {
    updateVisorLedMaterials(this.visorLedMats, nowMs, this.visorStartMs, this.visorSpeedNorm, this.visorMode);
    updateDiagLedMaterials(this.diagLedMats, nowMs, this.visorStartMs, this.visorMode);
  }

  public isFpvMode(): boolean {
    return this.fpvMode;
  }

  public setFpvMode(enabled: boolean): void {
    this.fpvMode = enabled;
    this.controls.enabled = !enabled;
    if (enabled) {
      this.mainFpvCamera.aspect = window.innerWidth / window.innerHeight;
      this.mainFpvCamera.updateProjectionMatrix();
      this.syncVisorCameras(this.lastSimPos, this.lastSimYaw);
    }
  }

  /**
   * Synchronize `visorCamera` (64x48) and `mainFpvCamera` (viewport) to the front visor mount
   * (`+0.125 m` forward, `+0.016 m` up in MuJoCo torso body frame — clear of L1/R1 shoulders).
   */
  private syncVisorCameras(
    simPos?: [number, number, number] | Float64Array | number[],
    simYaw: number = this.lastSimYaw
  ): void {
    const CAM_FWD_M = 0.125;
    const CAM_UP_M = 0.016;

    let px: number;
    let py: number;
    let pz: number;
    let bx0: number;
    let bx1: number;
    let bx2: number;
    let bz0: number;
    let bz1: number;
    let bz2: number;

    const d = this.lastPoseData;
    const xm = d?.xmat;
    const xp = d?.xpos;
    const hasValidTorso =
      xp &&
      xm &&
      xp.length >= 6 &&
      xm.length >= 18 &&
      Number.isFinite(xp[3]) &&
      Number.isFinite(xp[4]) &&
      Number.isFinite(xp[5]) &&
      xm[9] * xm[9] + xm[12] * xm[12] + xm[15] * xm[15] > 0.5;

    if (hasValidTorso) {
      px = xp[3];
      py = xp[4];
      pz = xp[5];
      // MuJoCo row-major 3x3 body 1 rotation matrix columns: +X (forward), +Z (up)
      bx0 = xm[9];
      bx1 = xm[12];
      bx2 = xm[15];
      bz0 = xm[11];
      bz1 = xm[14];
      bz2 = xm[17];
    } else if (simPos) {
      px = simPos[0];
      py = simPos[1];
      pz = simPos[2];
      bx0 = Math.cos(simYaw);
      bx1 = Math.sin(simYaw);
      bx2 = 0.0;
      bz0 = 0.0;
      bz1 = 0.0;
      bz2 = 1.0;
    } else {
      return;
    }

    const cx = px + CAM_FWD_M * bx0 + CAM_UP_M * bz0;
    const cy = py + CAM_FWD_M * bx1 + CAM_UP_M * bz1;
    const cz = pz + CAM_FWD_M * bx2 + CAM_UP_M * bz2;

    // Scene maps MuJoCo world (x, y, z) -> Three.js (-y, +z, +x)
    this.visorPosTmp.set(-cy, cz, cx);
    this.visorLookTmp.set(-(cy + 2.0 * bx1), cz + 2.0 * bx2, cx + 2.0 * bx0);
    this.visorUpTmp.set(-bz1, bz2, bz0).normalize();

    this.visorCamera.position.copy(this.visorPosTmp);
    this.visorCamera.up.copy(this.visorUpTmp);
    this.visorCamera.lookAt(this.visorLookTmp);
    this.visorCamera.updateMatrixWorld();

    this.mainFpvCamera.position.copy(this.visorPosTmp);
    this.mainFpvCamera.up.copy(this.visorUpTmp);
    this.mainFpvCamera.lookAt(this.visorLookTmp);
    this.mainFpvCamera.updateMatrixWorld();

    // Sync cam_rgb_wide (fpvCamera) with full 3D torso orientation (pitch + roll + yaw)
    // and a -5 deg downward pitch in torso frame so ground + horizon stay framed.
    const fpvFwdM = this.activeSkin === 'cad_real' ? 0.112 : 0.068;
    const fpvUpM = 0.012;
    const fcx = px + fpvFwdM * bx0 + fpvUpM * bz0;
    const fcy = py + fpvFwdM * bx1 + fpvUpM * bz1;
    const fcz = pz + fpvFwdM * bx2 + fpvUpM * bz2;
    const lookDist = 2.0;
    const pitchDrop = 0.175; // ~ -5 deg in torso -Z_body direction
    this.fpvCamera.position.set(-fcy, fcz, fcx);
    this.fpvCamera.up.copy(this.visorUpTmp);
    this.fpvCamera.lookAt(
      -(fcy + lookDist * bx1 - pitchDrop * bz1),
      fcz + lookDist * bx2 - pitchDrop * bz2,
      fcx + lookDist * bx0 - pitchDrop * bz0
    );
    this.fpvCamera.updateMatrixWorld();
  }

  /**
   * Capture a `96x96` top-down RGBA frame from the front visor camera using normal studio lighting
   * for `FomoDetectorRunner` + FPV HUD preview. Renders only when called (10 Hz — zero cost otherwise).
   *
   * Pixel flips:
   *   - Vertical (`srcY = 95 - y`): WebGL `readRenderTargetPixels` is bottom-up; output is top-down.
   *   - Horizontal (`srcX = 95 - x`): `apps/web_demo` maps MuJoCo `(x, y, z) -> (-y, +z, +x)` (det=-1),
   *     so horizontal flip aligns FOMO `normX < 0` with MuJoCo LEFT (`+Y_body`, `tof.clearLeft`).
   */
  public captureVisorFrame(): Uint8Array {
    this.syncVisorCameras(this.lastSimPos, this.lastSimYaw);

    const prevTarget = this.renderer.getRenderTarget();
    const prevTorsoCadVis = this.cadSkinTorso ? this.cadSkinTorso.visible : false;
    const prevTorsoMechaVis = this.mechaTorsoGroup ? this.mechaTorsoGroup.visible : false;
    const prevCustomVis = this.customModelGroup ? this.customModelGroup.visible : false;
    const prevTofVis = this.tofVisualGroup ? this.tofVisualGroup.visible : false;
    const prevElevVis = this.elevationDots ? this.elevationDots.visible : false;

    try {
      if (this.cadSkinTorso) this.cadSkinTorso.visible = false;
      if (this.mechaTorsoGroup) this.mechaTorsoGroup.visible = false;
      if (this.customModelGroup) this.customModelGroup.visible = false;
      if (this.tofVisualGroup) this.tofVisualGroup.visible = false;
      if (this.elevationDots) this.elevationDots.visible = false;

      this.renderer.setRenderTarget(this.visorRenderTarget);
      this.renderer.render(this.scene, this.visorCamera);
      this.renderer.readRenderTargetPixels(this.visorRenderTarget, 0, 0, 96, 96, this.visorReadBuf);
    } finally {
      this.renderer.setRenderTarget(prevTarget);
      if (this.cadSkinTorso) this.cadSkinTorso.visible = prevTorsoCadVis;
      if (this.mechaTorsoGroup) this.mechaTorsoGroup.visible = prevTorsoMechaVis;
      if (this.customModelGroup) this.customModelGroup.visible = prevCustomVis;
      if (this.tofVisualGroup) this.tofVisualGroup.visible = prevTofVis;
      if (this.elevationDots) this.elevationDots.visible = prevElevVis;
    }

    const src = this.visorReadBuf;
    const dst = this.visorRgbaBuf;
    for (let y = 0; y < 96; y++) {
      const srcRow = (95 - y) * 96;
      const dstRow = y * 96;
      for (let x = 0; x < 96; x++) {
        const sOff = (srcRow + (95 - x)) * 4;
        const dOff = (dstRow + x) * 4;
        dst[dOff] = src[sOff];
        dst[dOff + 1] = src[sOff + 1];
        dst[dOff + 2] = src[sOff + 2];
        dst[dOff + 3] = 255;
      }
    }
    return dst;
  }

  public render(simPos?: [number, number, number] | Float64Array | number[], simYaw: number = 0): void {
    const nowMs = performance.now();
    const dt = Math.min(0.05, Math.max(0.001, (nowMs - this.lastRenderMs) * 0.001));
    this.lastRenderMs = nowMs;
    this.updateVisorLeds(nowMs);
    this.updateFootstepFx(dt);

    if (simPos) {
      this.lastSimPos[0] = simPos[0];
      this.lastSimPos[1] = simPos[1];
      this.lastSimPos[2] = simPos[2];
    }
    this.lastSimYaw = simYaw;

    if (this.fpvMode) {
      this.syncVisorCameras(simPos, simYaw);
      const prevTorsoCadVis = this.cadSkinTorso ? this.cadSkinTorso.visible : false;
      const prevTorsoMechaVis = this.mechaTorsoGroup ? this.mechaTorsoGroup.visible : false;
      const prevCustomVis = this.customModelGroup ? this.customModelGroup.visible : false;
      try {
        if (this.cadSkinTorso) this.cadSkinTorso.visible = false;
        if (this.mechaTorsoGroup) this.mechaTorsoGroup.visible = false;
        if (this.customModelGroup) this.customModelGroup.visible = false;
        this.renderer.render(this.scene, this.mainFpvCamera);
      } finally {
        if (this.cadSkinTorso) this.cadSkinTorso.visible = prevTorsoCadVis;
        if (this.mechaTorsoGroup) this.mechaTorsoGroup.visible = prevTorsoMechaVis;
        if (this.customModelGroup) this.customModelGroup.visible = prevCustomVis;
      }
    } else {
      this.controls.update();
      this.clampOrbitCameraAboveTerrain();
      this.renderer.render(this.scene, this.camera);
    }

    // FPV Spider Cam Viewport Rendering (cam_rgb_wide with full 3D torso orientation)
    if (this.fpvRenderer && simPos) {
      if (!this.fpvMode) {
        this.syncVisorCameras(simPos, simYaw);
      }
      const prevTorsoCadVis = this.cadSkinTorso ? this.cadSkinTorso.visible : false;
      const prevTorsoMechaVis = this.mechaTorsoGroup ? this.mechaTorsoGroup.visible : false;
      const prevCustomVis = this.customModelGroup ? this.customModelGroup.visible : false;
      try {
        if (this.cadSkinTorso) this.cadSkinTorso.visible = false;
        if (this.mechaTorsoGroup) this.mechaTorsoGroup.visible = false;
        if (this.customModelGroup) this.customModelGroup.visible = false;
        this.fpvRenderer.render(this.scene, this.fpvCamera);
      } finally {
        if (this.cadSkinTorso) this.cadSkinTorso.visible = prevTorsoCadVis;
        if (this.mechaTorsoGroup) this.mechaTorsoGroup.visible = prevTorsoMechaVis;
        if (this.customModelGroup) this.customModelGroup.visible = prevCustomVis;
      }
    }

    // Animate target halo pulsing
    if (this.targetHalo) {
      const pulse = 1.0 + 0.15 * Math.sin(performance.now() * 0.005);
      this.targetHalo.scale.set(pulse, pulse, 1.0);
    }

    // Termal Kurtarma Hedeflerinin (FLIR Beacon) Nabız Işığı Animasyonu
    if (this.thermalTargets.length > 0) {
      this.envLibrary.updateThermalPulses(this.thermalTargets, performance.now() * 0.001);
    }
  }

  private onWindowResize(): void {
    this.camera.aspect = window.innerWidth / window.innerHeight;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(window.innerWidth, window.innerHeight);
  }

  public dispose(): void {
    window.removeEventListener('resize', this.boundResizeHandler);
    this.controls.dispose();

    if (this.scene.environment && typeof (this.scene.environment as THREE.Texture).dispose === 'function') {
      (this.scene.environment as THREE.Texture).dispose();
      this.scene.environment = null;
    }

    for (const entry of this.cadSkinCache.values()) {
      this.disposeObjectTree(entry.group);
    }
    this.cadSkinCache.clear();
    this.cadSkinGroup = null;
    this.cadSkinTorso = null;
    this.cadSkinLegs = [];

    for (const st of this.stoneVariations) {
      this.disposeObjectTree(st);
    }
    this.stoneVariations = [];
    for (const tpl of this.blenderMeshTemplates.values()) {
      this.disposeObjectTree(tpl);
    }
    this.blenderMeshTemplates.clear();
    this.disposeObjectTree(this.astarPathGroup);
    this.envLibrary.setExternalAssets({});

    this.disposeObjectTree(this.scene);
    this.renderer.dispose();
    if (this.fpvRenderer) {
      this.fpvRenderer.dispose();
      this.fpvRenderer = null;
    }
  }
}
