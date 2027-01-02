import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { configureDarkGlassMaterial, createDiagLedMaterial, createVisorLedMaterial, updateDiagLedMaterials, updateVisorLedMaterials } from './visor_leds';

interface PartMeta {
  label: string;
  cat: string;
  vec: [number, number, number];
  blockedBy: string[];
  fixed?: boolean;
  step?: number;
  order?: number;
  group?: string;
}

interface LegKin {
  yawPivot: [number, number, number];
  yawAxis: [number, number, number];
  hipPivot: [number, number, number];
  pitchAxis: [number, number, number];
  kneePivot: [number, number, number];
  defaultHipDeg: number;
  defaultKneeDeg: number;
  sideSign: number;
}

interface PartState {
  key: string;
  meta: PartMeta;
  obj: THREE.Object3D;
  origPos: THREE.Vector3;
  origQuat: THREE.Quaternion;
  removed: boolean;
  anim: number; // 0 = installed, 1 = removed
  targetAnim: number;
  meshes: THREE.Mesh[];
  origMaterials: Map<THREE.Mesh, THREE.Material | THREE.Material[]>;
}

const viewport = document.getElementById('viewport')!;
const toastEl = document.getElementById('toast')!;
const tooltipEl = document.getElementById('tooltip')!;
const countsEl = document.getElementById('counts')!;
const benchListEl = document.getElementById('bench-list')!;
const btnRemove = document.getElementById('mode-remove')!;
const btnInstall = document.getElementById('mode-install')!;
const btnXray = document.getElementById('btn-xray')!;
const btnNextStep = document.getElementById('btn-next-step')!;
const btnStripAll = document.getElementById('btn-strip-all')!;
const btnResetAll = document.getElementById('btn-reset-all')!;
const slYaw = document.getElementById('sl-yaw') as HTMLInputElement;
const slHip = document.getElementById('sl-hip') as HTMLInputElement;
const slKnee = document.getElementById('sl-knee') as HTMLInputElement;
const valYaw = document.getElementById('val-yaw')!;
const valHip = document.getElementById('val-hip')!;
const valKnee = document.getElementById('val-knee')!;
const btnSweep = document.getElementById('btn-sweep')!;
const btnPoseReset = document.getElementById('btn-pose-reset')!;

const modalEl = document.getElementById('inspect-modal')!;
const modalTitleEl = document.getElementById('modal-title')!;
const modalSubEl = document.getElementById('modal-sub')!;
const modalViewport = document.getElementById('modal-viewport')!;
const tabSolo = document.getElementById('tab-solo')!;
const tabFit = document.getElementById('tab-fit')!;
const modalClose = document.getElementById('modal-close')!;
const btnReplayFit = document.getElementById('btn-replay-fit')!;

let mode: 'remove' | 'install' = 'remove';
let xrayOn = false;
let autoSweep = false;
let sweepT = 0;
let deltaYawDeg = 0;
let absHipDeg = 32;
let absKneeDeg = -100;
let deltaHipDeg = 0;
let deltaKneeDeg = 0;
const kinematics = new Map<string, LegKin>();
let toastTimer: number | null = null;
let hoveredKey: string | null = null;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1117);

const camera = new THREE.PerspectiveCamera(45, viewport.clientWidth / viewport.clientHeight, 0.05, 100);
camera.position.set(2.8, 2.2, 3.0);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(viewport.clientWidth, viewport.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
viewport.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0.1, 0);

scene.add(new THREE.AmbientLight(0xdce6f2, 0.9));
const keyLight = new THREE.DirectionalLight(0xfff8ed, 2.0);
keyLight.position.set(4, 6, 4);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x9bc4ff, 1.1);
fillLight.position.set(-4, 3, -3);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0xffcb8c, 0.7);
rimLight.position.set(0, -4, 3);
scene.add(rimLight);

const grid = new THREE.GridHelper(6, 24, 0x30363d, 0x1f242c);
grid.position.y = -0.5;
scene.add(grid);

const parts = new Map<string, PartState>();
const meshToKey = new Map<THREE.Object3D, string>();

function showToast(msg: string, ok = false): void {
  toastEl.textContent = msg;
  toastEl.className = ok ? 'show ok' : 'show';
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toastEl.className = ok ? 'ok' : '';
  }, 2600);
}

function getBlockingInstalled(key: string): PartState[] {
  const st = parts.get(key);
  if (!st) return [];
  const blockers: PartState[] = [];
  for (const bKey of st.meta.blockedBy) {
    const b = parts.get(bKey);
    if (b && !b.removed) blockers.push(b);
  }
  return blockers;
}

function getDependentRemovedNeedsInstall(key: string): PartState[] {
  // Check if a part that is required BEFORE installing `key` is still missing?
  // When installing back in reverse: if `key` is blockedBy B during removal (meaning B covers key),
  // you can install `key` ONLY after what `key` sits ON is installed! (Base chassis_lower is always installed.)
  // And you cannot install `B` if inner parts underneath B aren't installed? No, you CAN close a lid early in real life,
  // or warn if you want! Keep install permissive unless base is missing; actually let's warn if user closes lid while inner parts are still out!
  const st = parts.get(key);
  if (!st) return [];
  const missingUnder: PartState[] = [];
  for (const other of parts.values()) {
    if (other.removed && other.key !== key && other.meta.blockedBy.includes(key)) {
      missingUnder.push(other);
    }
  }
  return missingUnder;
}

function setPartRemoved(key: string, remove: boolean): boolean {
  const st = parts.get(key);
  if (!st) return false;
  if (st.meta.fixed) {
    showToast(`${st.meta.label} ana şasedir, sökülemez.`);
    return false;
  }
  if (remove) {
    const blockers = getBlockingInstalled(key);
    if (blockers.length > 0) {
      const names = blockers.map((b) => b.meta.label).join(', ');
      showToast(`Sökülemez! Önce şunu sök: ${names}`);
      flashPart(blockers[0].key, 0xf85149);
      return false;
    }
    st.removed = true;
    st.targetAnim = 1;
    showToast(`Söküldü: ${st.meta.label}`, true);
  } else {
    const under = getDependentRemovedNeedsInstall(key);
    if (under.length > 0) {
      const names = under.slice(0, 2).map((u) => u.meta.label).join(', ');
      showToast(`Önce altındaki parçaları tak: ${names}`);
      return false;
    }
    st.removed = false;
    st.targetAnim = 0;
    showToast(`Takıldı: ${st.meta.label}`, true);
  }
  refreshSidebar();
  return true;
}

function flashPart(key: string, hex: number): void {
  const st = parts.get(key);
  if (!st) return;
  for (const m of st.meshes) {
    const mat = (m.material as THREE.MeshStandardMaterial).clone();
    mat.emissive.setHex(hex);
    mat.emissiveIntensity = 0.7;
    m.material = mat;
  }
  window.setTimeout(() => restorePartMaterial(key), 650);
}

function restorePartMaterial(key: string): void {
  const st = parts.get(key);
  if (!st) return;
  for (const m of st.meshes) {
    if (m.name.startsWith('visor_led_') && visorLedMats.has(m.name)) {
      m.material = visorLedMats.get(m.name)!;
      continue;
    }
    if (m.name.startsWith('diag_led_') && diagLedMats.has(m.name)) {
      m.material = diagLedMats.get(m.name)!;
      continue;
    }
    const orig = st.origMaterials.get(m);
    if (orig) {
      const cloned = Array.isArray(orig) ? orig.map((o) => o.clone()) : orig.clone();
      applyXrayToMat(key, cloned);
      m.material = cloned;
    }
  }
}

function applyXrayToMat(key: string, mat: THREE.Material | THREE.Material[]): void {
  const isShell = key === 'chassis_lower' || key === 'chassis_top';
  const list = Array.isArray(mat) ? mat : [mat];
  for (const m of list) {
    if (xrayOn && isShell) {
      m.transparent = true;
      m.opacity = 0.22;
      m.depthWrite = false;
    } else {
      m.transparent = false;
      m.opacity = 1.0;
      m.depthWrite = true;
    }
  }
}

function applyHover(key: string | null): void {
  if (hoveredKey && hoveredKey !== key) {
    restorePartMaterial(hoveredKey);
  }
  hoveredKey = key;
  if (!key) {
    tooltipEl.textContent = 'Tıkla: Sök/Tak · WASD: Gez · Q/E: Yukarı/Aşağı · Oklar: 360° Döndür · R: Kamerayı Sıfırla';
    return;
  }
  const st = parts.get(key)!;
  const blockers = getBlockingInstalled(key);
  const status = st.meta.fixed
    ? 'Ana Şase (Sabit)'
    : st.removed
      ? 'Tezgahta (Sökülü — Takmak için tıkla)'
      : blockers.length > 0
        ? `Kilitli — Önce sök: ${blockers.map((b) => b.meta.label).join(', ')}`
        : 'Sökülmeye Hazır (Tıkla)';
  tooltipEl.textContent = `${st.meta.label} [${st.meta.cat}] — ${status}`;

  for (const m of st.meshes) {
    if (m.name.startsWith('visor_led_') || m.name.startsWith('diag_led_') || m.name === 'visor_pod_glass') continue;
    const base = st.origMaterials.get(m);
    if (!base) continue;
    const mat = (Array.isArray(base) ? base[0] : base).clone() as THREE.MeshStandardMaterial;
    applyXrayToMat(key, mat);
    mat.emissive.setHex(blockers.length > 0 && !st.removed ? 0xd29922 : 0x388bfd);
    mat.emissiveIntensity = 0.45;
    m.material = mat;
  }
}

function refreshSidebar(): void {
  const all = Array.from(parts.values()).sort((a, b) => (a.meta.order ?? 999) - (b.meta.order ?? 999));
  const installedCount = all.filter((p) => !p.removed).length;
  const removedList = all.filter((p) => p.removed);
  countsEl.textContent = `${installedCount} / ${all.length} parça robot üstünde · ${removedList.length} parça tezgahta`;

  const nextReadyKey = all.find((p) => p.removed && getDependentRemovedNeedsInstall(p.key).length === 0)?.key ?? null;

  benchListEl.innerHTML = '';
  const groups = new Map<string, PartState[]>();
  for (const st of all) {
    const g = st.meta.group ?? st.meta.cat;
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g)!.push(st);
  }

  for (const [gName, items] of groups.entries()) {
    const gDone = items.filter((p) => !p.removed).length;
    const head = document.createElement('div');
    head.className = 'bench-group-head';
    head.innerHTML = `<span>${gName}</span><span>${gDone}/${items.length}</span>`;
    benchListEl.appendChild(head);

    for (const st of items) {
      const div = document.createElement('div');
      const isNext = st.key === nextReadyKey;
      div.className = st.removed ? (isNext ? 'bench-item next-ready' : 'bench-item') : 'bench-item installed';
      const tag = st.meta.fixed ? 'ŞASE' : st.removed ? (isNext ? 'SIRADAKİ' : 'TAK') : 'TAKILI';
      div.innerHTML = `<span>${st.meta.label}</span><span class="bench-actions"><button class="inspect-btn" title="360° İncele &amp; Giriş Animasyonu">İncele</button><span class="tag">${tag}</span></span>`;
      const inspBtn = div.querySelector('.inspect-btn') as HTMLButtonElement;
      inspBtn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        openInspector(st.key, 'fit');
      });
      div.addEventListener('click', () => {
        if (st.removed) {
          setPartRemoved(st.key, false);
        } else {
          setPartRemoved(st.key, true);
        }
      });
      div.addEventListener('mouseenter', () => applyHover(st.key));
      div.addEventListener('mouseleave', () => applyHover(null));
      benchListEl.appendChild(div);
    }
  }
}

const visorLedMats = new Map<string, THREE.MeshStandardMaterial>();
const diagLedMats = new Map<string, THREE.MeshStandardMaterial>();
const visorStartMs = performance.now();

async function init(): Promise<void> {
  const v = Date.now();
  const raw = await fetch(`/assets/hexapod_cad/hexapod_mechanic_manifest.json?v=${v}`).then((r) => r.json() as Promise<Record<string, any>>);
  const kinObj = (raw._kinematics ?? {}) as Record<string, LegKin>;
  for (const [lk, kv] of Object.entries(kinObj)) kinematics.set(lk, kv);

  const gltf = await new GLTFLoader().loadAsync(`/assets/hexapod_cad/hexapod_mechanic_parts.glb?v=${v}`);
  scene.add(gltf.scene);

  for (const [key, meta] of Object.entries(raw)) {
    if (key.startsWith('_')) continue;
    const obj = gltf.scene.getObjectByName(key);
    if (!obj) continue;
    const meshes: THREE.Mesh[] = [];
    const origMaterials = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
    obj.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const m = child as THREE.Mesh;
        if (m.name === 'visor_pod_glass') {
          const glassMat = (m.material as THREE.MeshStandardMaterial).clone();
          configureDarkGlassMaterial(glassMat);
          m.material = glassMat;
          m.renderOrder = 2;
          m.castShadow = false;
        } else if (m.name.startsWith('visor_led_')) {
          const ledMat = createVisorLedMaterial();
          m.material = ledMat;
          m.renderOrder = 3;
          m.castShadow = false;
          visorLedMats.set(m.name, ledMat);
        } else if (m.name.startsWith('diag_led_')) {
          const dMat = createDiagLedMaterial(m.name === 'diag_led_warn');
          m.material = dMat;
          m.castShadow = false;
          diagLedMats.set(m.name, dMat);
        } else if (
          !key.startsWith('elec_') &&
          !key.startsWith('brass_inserts_') &&
          !Array.isArray(m.material) &&
          (m.material as THREE.MeshStandardMaterial).isMeshStandardMaterial
        ) {
          const stdMat = m.material as THREE.MeshStandardMaterial;
          const c = stdMat.color;
          if (c && c.r > 0.65 && c.g > 0.42 && c.b < 0.30) {
            const darkRing = stdMat.clone();
            darkRing.color.setHex(0x222730);
            darkRing.metalness = 0.52;
            darkRing.roughness = 0.34;
            m.material = darkRing;
          }
        }
        meshes.push(m);
        origMaterials.set(m, m.material);
        meshToKey.set(m, key);
      }
    });
    parts.set(key, {
      key,
      meta: meta as PartMeta,
      obj,
      origPos: obj.position.clone(),
      origQuat: obj.quaternion.clone(),
      removed: false,
      anim: 0,
      targetAnim: 0,
      meshes,
      origMaterials,
    });
  }

  refreshSidebar();
  showToast('Hazır! Sökmek istediğin parçaya tıkla.', true);
}

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let downPos = { x: 0, y: 0 };

renderer.domElement.addEventListener('pointerdown', (e) => {
  downPos = { x: e.clientX, y: e.clientY };
});

renderer.domElement.addEventListener('pointermove', (e) => {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hitList = Array.from(meshToKey.keys()).filter((m) => {
    const k = meshToKey.get(m)!;
    const st = parts.get(k);
    return st && (mode === 'remove' ? !st.removed : st.removed);
  });
  const hits = raycaster.intersectObjects(hitList, false);
  applyHover(hits.length > 0 ? meshToKey.get(hits[0].object) ?? null : null);
});

renderer.domElement.addEventListener('pointerup', (e) => {
  if (e.button !== 0) return;
  if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hitList = Array.from(meshToKey.keys()).filter((m) => {
    const k = meshToKey.get(m)!;
    const st = parts.get(k);
    return st && (mode === 'remove' ? !st.removed : st.removed);
  });
  const hits = raycaster.intersectObjects(hitList, false);
  if (hits.length > 0) {
    const key = meshToKey.get(hits[0].object);
    if (key) setPartRemoved(key, mode === 'remove');
  }
});

btnRemove.addEventListener('click', () => {
  mode = 'remove';
  btnRemove.className = 'btn active-remove';
  btnInstall.className = 'btn';
});

btnInstall.addEventListener('click', () => {
  mode = 'install';
  btnInstall.className = 'btn active-install';
  btnRemove.className = 'btn';
});

btnXray.addEventListener('click', () => {
  xrayOn = !xrayOn;
  btnXray.className = xrayOn ? 'btn active-xray' : 'btn';
  for (const key of parts.keys()) restorePartMaterial(key);
});

btnNextStep.addEventListener('click', () => {
  const all = Array.from(parts.values()).sort((a, b) => (a.meta.order ?? 999) - (b.meta.order ?? 999));
  const next = all.find((p) => p.removed && getDependentRemovedNeedsInstall(p.key).length === 0);
  if (!next) {
    showToast('Tüm parçalar zaten montajlı!', true);
    return;
  }
  setPartRemoved(next.key, false);
});

btnStripAll.addEventListener('click', () => {
  // Topological disassembly waves
  let progress = true;
  while (progress) {
    progress = false;
    for (const st of parts.values()) {
      if (!st.removed && !st.meta.fixed && getBlockingInstalled(st.key).length === 0) {
        st.removed = true;
        st.targetAnim = 1;
        progress = true;
      }
    }
  }
  refreshSidebar();
  showToast('Tüm parçalar fiziksel söküm sırasına göre ayrıldı!', true);
});

btnResetAll.addEventListener('click', () => {
  for (const st of parts.values()) {
    st.removed = false;
    st.targetAnim = 0;
  }
  refreshSidebar();
  showToast('Tüm parçalar yerine takıldı.', true);
});

window.addEventListener('resize', () => {
  camera.aspect = viewport.clientWidth / viewport.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(viewport.clientWidth, viewport.clientHeight);
});

const pressedKeys = new Set<string>();
window.addEventListener('keydown', (e) => {
  const k = e.key.toLowerCase();
  pressedKeys.add(k);
  if (k === 'r') {
    camera.position.set(2.8, 2.2, 3.0);
    controls.target.set(0, 0.1, 0);
    controls.update();
  }
});
window.addEventListener('keyup', (e) => {
  pressedKeys.delete(e.key.toLowerCase());
});

const _fwd = new THREE.Vector3();
const _right = new THREE.Vector3();
const _offset = new THREE.Vector3();
const _sph = new THREE.Spherical();

function updateKeyboardNav(): void {
  if (pressedKeys.size === 0) return;
  const moveSpeed = 0.045;
  const rotSpeed = 0.032;

  camera.getWorldDirection(_fwd);
  _fwd.y = 0;
  if (_fwd.lengthSq() > 1e-6) _fwd.normalize();
  _right.crossVectors(_fwd, camera.up).normalize();

  const delta = new THREE.Vector3();
  if (pressedKeys.has('w')) delta.addScaledVector(_fwd, moveSpeed);
  if (pressedKeys.has('s')) delta.addScaledVector(_fwd, -moveSpeed);
  if (pressedKeys.has('d')) delta.addScaledVector(_right, moveSpeed);
  if (pressedKeys.has('a')) delta.addScaledVector(_right, -moveSpeed);
  if (pressedKeys.has('e')) delta.y += moveSpeed;
  if (pressedKeys.has('q')) delta.y -= moveSpeed;

  if (delta.lengthSq() > 0) {
    camera.position.add(delta);
    controls.target.add(delta);
  }

  let dTheta = 0;
  let dPhi = 0;
  if (pressedKeys.has('arrowleft')) dTheta += rotSpeed;
  if (pressedKeys.has('arrowright')) dTheta -= rotSpeed;
  if (pressedKeys.has('arrowup')) dPhi -= rotSpeed;
  if (pressedKeys.has('arrowdown')) dPhi += rotSpeed;

  if (dTheta !== 0 || dPhi !== 0) {
    _offset.copy(camera.position).sub(controls.target);
    _sph.setFromVector3(_offset);
    _sph.theta += dTheta;
    _sph.phi = Math.max(0.08, Math.min(Math.PI - 0.08, _sph.phi + dPhi));
    _offset.setFromSpherical(_sph);
    camera.position.copy(controls.target).add(_offset);
  }
}

const _mYaw = new THREE.Matrix4();
const _mHip = new THREE.Matrix4();
const _mKnee = new THREE.Matrix4();
const _mTot = new THREE.Matrix4();
const _mT1 = new THREE.Matrix4();
const _mR = new THREE.Matrix4();
const _mT2 = new THREE.Matrix4();
const _vAxis = new THREE.Vector3();
const _vPos = new THREE.Vector3();
const _qRot = new THREE.Quaternion();
const _vScale = new THREE.Vector3();

function makePivotRot(pivot: [number, number, number], axis: [number, number, number], deg: number, out: THREE.Matrix4): THREE.Matrix4 {
  if (Math.abs(deg) < 1e-4) return out.identity();
  _vAxis.set(axis[0], axis[1], axis[2]).normalize();
  _mT1.makeTranslation(pivot[0], pivot[1], pivot[2]);
  _mR.makeRotationAxis(_vAxis, THREE.MathUtils.degToRad(deg));
  _mT2.makeTranslation(-pivot[0], -pivot[1], -pivot[2]);
  return out.multiplyMatrices(_mT1, _mR).multiply(_mT2);
}

slYaw.addEventListener('input', () => { autoSweep = false; btnSweep.className = 'btn'; deltaYawDeg = Number(slYaw.value); valYaw.textContent = `${deltaYawDeg}°`; });
slHip.addEventListener('input', () => { autoSweep = false; btnSweep.className = 'btn'; absHipDeg = Number(slHip.value); deltaHipDeg = 32 - absHipDeg; valHip.textContent = `${absHipDeg}°`; });
slKnee.addEventListener('input', () => { autoSweep = false; btnSweep.className = 'btn'; absKneeDeg = Number(slKnee.value); deltaKneeDeg = -100 - absKneeDeg; valKnee.textContent = `${absKneeDeg}°`; });

btnSweep.addEventListener('click', () => {
  autoSweep = !autoSweep;
  btnSweep.className = autoSweep ? 'btn active-xray' : 'btn';
});

btnPoseReset.addEventListener('click', () => {
  autoSweep = false;
  btnSweep.className = 'btn';
  deltaYawDeg = 0; absHipDeg = 32; absKneeDeg = -100; deltaHipDeg = 0; deltaKneeDeg = 0;
  slYaw.value = '0'; slHip.value = '32'; slKnee.value = '-100';
  valYaw.textContent = '0°'; valHip.textContent = '32°'; valKnee.textContent = '-100°';
});

const modalScene = new THREE.Scene();
modalScene.background = new THREE.Color(0x0b0f16);
const modalCam = new THREE.PerspectiveCamera(42, 1.4, 0.02, 50);
const modalRenderer = new THREE.WebGLRenderer({ antialias: true });
modalRenderer.toneMapping = THREE.ACESFilmicToneMapping;
modalRenderer.toneMappingExposure = 1.2;
modalViewport.appendChild(modalRenderer.domElement);
const modalControls = new OrbitControls(modalCam, modalRenderer.domElement);
modalControls.enableDamping = true;
modalScene.add(new THREE.AmbientLight(0xdce6f2, 1.0));
const mKey = new THREE.DirectionalLight(0xfff8ed, 2.0);
mKey.position.set(3, 5, 4);
modalScene.add(mKey);
const mFill = new THREE.DirectionalLight(0x9bc4ff, 1.1);
mFill.position.set(-3, 2, -3);
modalScene.add(mFill);
const modalContent = new THREE.Group();
modalScene.add(modalContent);

let inspectKey: string | null = null;
let inspectTab: 'solo' | 'fit' = 'fit';
let inspectAnimT = 0;
let inspectMovingObj: THREE.Object3D | null = null;
let inspectMovingBase = new THREE.Vector3();
let inspectVec = new THREE.Vector3();

function getHostKey(key: string): string {
  if (key === 'elec_waveshare_bus') return 'bus_bridge';
  if (key.startsWith('elec_') || key === 'bus_bridge') return 'brain_tray';
  if (key.endsWith('_femur_spine')) return `${key.slice(0, 2)}_femur_l`;
  if (key.endsWith('_tpu_foot')) return `${key.slice(0, 2)}_tibia_l`;
  if (key.endsWith('_tibia_l') || key.endsWith('_tibia_r')) return `${key.slice(0, 2)}_knee_servo`;
  if (key.endsWith('_femur_l') || key.endsWith('_femur_r')) return `${key.slice(0, 2)}_hip_servo`;
  return 'chassis_lower';
}

function buildInspectorScene(): void {
  while (modalContent.children.length > 0) modalContent.remove(modalContent.children[0]);
  inspectMovingObj = null;
  if (!inspectKey) return;
  const st = parts.get(inspectKey);
  if (!st) return;

  const clone = st.obj.clone(true);
  clone.position.copy(st.origPos);
  clone.quaternion.copy(st.origQuat);
  clone.visible = true;
  clone.traverse((c) => {
    if ((c as THREE.Mesh).isMesh) {
      const m = c as THREE.Mesh;
      const orig = st.origMaterials.get(m);
      m.material = ((Array.isArray(orig) ? orig[0] : orig) ?? m.material).clone();
      (m.material as THREE.MeshStandardMaterial).transparent = false;
      (m.material as THREE.MeshStandardMaterial).opacity = 1.0;
    }
  });
  modalContent.add(clone);
  inspectMovingObj = clone;
  inspectMovingBase.copy(clone.position);

  const [vx, vy, vz] = st.meta.vec;
  inspectVec.set(vx, vy, vz);
  if (inspectVec.lengthSq() < 1e-4) inspectVec.set(0, 0.5, 0);

  if (inspectTab === 'fit') {
    const hostKey = getHostKey(inspectKey);
    const hostSt = parts.get(hostKey);
    if (hostSt && hostKey !== inspectKey) {
      const hostClone = hostSt.obj.clone(true);
      hostClone.position.copy(hostSt.origPos);
      hostClone.quaternion.copy(hostSt.origQuat);
      hostClone.visible = true;
      hostClone.traverse((c) => {
        if ((c as THREE.Mesh).isMesh) {
          const m = c as THREE.Mesh;
          const mat = (m.material as THREE.MeshStandardMaterial).clone();
          mat.transparent = true;
          mat.opacity = 0.28;
          mat.depthWrite = false;
          m.material = mat;
        }
      });
      modalContent.add(hostClone);
    }
  }

  const box = new THREE.Box3().setFromObject(clone);
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  const dist = Math.max(0.45, size * (inspectTab === 'fit' ? 1.9 : 1.4));
  modalControls.target.copy(center);
  modalCam.position.copy(center).add(new THREE.Vector3(dist * 0.75, dist * 0.55, dist * 0.75));
  modalControls.update();
  inspectAnimT = 0;

  const w = modalViewport.clientWidth || 800;
  const h = modalViewport.clientHeight || 480;
  modalCam.aspect = w / h;
  modalCam.updateProjectionMatrix();
  modalRenderer.setSize(w, h);
}

function openInspector(key: string, tab: 'solo' | 'fit'): void {
  const st = parts.get(key);
  if (!st) return;
  inspectKey = key;
  inspectTab = tab;
  tabSolo.className = tab === 'solo' ? 'btn active-xray' : 'btn';
  tabFit.className = tab === 'fit' ? 'btn active-xray' : 'btn';
  modalTitleEl.textContent = st.meta.label;
  const blockers = st.meta.blockedBy.length > 0
    ? `Kilitleyenler: ${st.meta.blockedBy.map((b) => parts.get(b)?.meta.label ?? b).join(', ')}`
    : 'Doğrudan takılıp sökülebilir parça';
  modalSubEl.textContent = `${st.meta.cat} · ${blockers}`;
  modalEl.className = 'open';
  buildInspectorScene();
}

tabSolo.addEventListener('click', () => { if (inspectKey) openInspector(inspectKey, 'solo'); });
tabFit.addEventListener('click', () => { if (inspectKey) openInspector(inspectKey, 'fit'); });
btnReplayFit.addEventListener('click', () => { inspectAnimT = 0; });
modalClose.addEventListener('click', () => { modalEl.className = ''; inspectKey = null; });
modalEl.addEventListener('click', (e) => { if (e.target === modalEl) { modalEl.className = ''; inspectKey = null; } });

function animate(): void {
  requestAnimationFrame(animate);
  updateKeyboardNav();
  if (inspectKey && modalEl.className === 'open') {
    if (inspectMovingObj) {
      if (inspectTab === 'fit') {
        inspectAnimT = (inspectAnimT + 0.012) % 1.35;
        const p = Math.max(0, 1 - Math.min(1, inspectAnimT));
        const ease = p * p * (3 - 2 * p);
        inspectMovingObj.position.copy(inspectMovingBase).addScaledVector(inspectVec, ease);
      } else {
        inspectMovingObj.position.copy(inspectMovingBase);
      }
    }
    modalControls.update();
    modalRenderer.render(modalScene, modalCam);
  }

  if (autoSweep) {
    sweepT += 0.025;
    deltaYawDeg = Math.round(10 + 20 * Math.sin(sweepT));        // -10..+30 deg
    absHipDeg = Math.round(1 + 31 * Math.sin(sweepT * 1.3));     // -30..+32 deg
    absKneeDeg = Math.round(-74 + 34 * Math.sin(sweepT * 1.7));  // -108..-40 deg (0.00 mm3!)
    deltaHipDeg = 32 - absHipDeg;
    deltaKneeDeg = -100 - absKneeDeg;
    slYaw.value = String(deltaYawDeg); valYaw.textContent = `${deltaYawDeg}°`;
    slHip.value = String(absHipDeg); valHip.textContent = `${absHipDeg}°`;
    slKnee.value = String(absKneeDeg); valKnee.textContent = `${absKneeDeg}°`;
  }

  for (const st of parts.values()) {
    if (Math.abs(st.anim - st.targetAnim) > 0.002) {
      st.anim += (st.targetAnim - st.anim) * 0.14;
    } else {
      st.anim = st.targetAnim;
    }

    const legPrefix = st.key.slice(0, 2);
    const kin = kinematics.get(legPrefix);
    _mTot.identity();
    if (kin && st.anim < 0.01 && (deltaYawDeg !== 0 || deltaHipDeg !== 0 || deltaKneeDeg !== 0)) {
      const sub = st.key.slice(3);
      // Three.js +Y_three = +Z_cad: +yaw slider (+outward / -inward toward visor) -> -deltaYawDeg * sideSign
      makePivotRot(kin.yawPivot, kin.yawAxis, -deltaYawDeg * kin.sideSign, _mYaw);
      makePivotRot(kin.hipPivot, kin.pitchAxis, deltaHipDeg, _mHip);
      makePivotRot(kin.kneePivot, kin.pitchAxis, deltaKneeDeg, _mKnee);
      if (sub.startsWith('coxa') || sub === 'hip_servo') {
        _mTot.copy(_mYaw);
      } else if (sub.startsWith('femur') || sub === 'knee_servo') {
        _mTot.multiplyMatrices(_mYaw, _mHip);
      } else if (sub.startsWith('tibia') || sub.startsWith('tpu_foot')) {
        _mTot.multiplyMatrices(_mYaw, _mHip).multiply(_mKnee);
      }
    }

    _mTot.decompose(_vPos, _qRot, _vScale);
    const [vx, vy, vz] = st.meta.vec;
    st.obj.position.copy(st.origPos).applyMatrix4(_mTot).add(new THREE.Vector3(vx * st.anim, vy * st.anim, vz * st.anim));
    st.obj.quaternion.copy(_qRot).multiply(st.origQuat);

    st.obj.visible = st.anim < 0.98 || mode === 'install';
    if (mode === 'install' && st.removed) {
      for (const m of st.meshes) {
        const mat = (m.material as THREE.MeshStandardMaterial);
        mat.transparent = true;
        mat.opacity = 0.32;
      }
    }
  }
  updateVisorLedMaterials(visorLedMats, performance.now(), visorStartMs, autoSweep ? 0.5 : 0.0, 'idle');
  updateDiagLedMaterials(diagLedMats, performance.now(), visorStartMs, 'idle');
  controls.update();
  renderer.render(scene, camera);
}

init();
animate();
