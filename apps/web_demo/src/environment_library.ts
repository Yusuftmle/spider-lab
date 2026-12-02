/**
 * USAR Modüler Çevre, Parkur ve 3D Varlık Kütüphanesi (USAR Modular Environment & Asset Library)
 *
 * NIST Standardı Kentsel Arama-Kurtarma (USAR) parkurları, endüstriyel moloz nesneleri,
 * itilebilir variller, çelik kirişler ve termal kurtarma hedeflerini Three.js ve MuJoCo
 * 2.5D ToF algı motoru için modüler olarak üretir ve yönetir.
 */

import * as THREE from 'three';
import type { UsarTerrainCourse } from './terrain';

export type UsarObstacleKind =
  | 'barrel'
  | 'i_beam'
  | 'rubble_block'
  | 'concrete_slab'
  | 'brick'
  | 'pebble'
  | 'seesaw'
  | 'thermal_capsule'
  | 'k_rail_segment'
  | 'pipe_cluster'
  | 'hazard_cone'
  | 'tunnel'
  | 'zone_marker';

export interface UsarAssetDefinition {
  kind: UsarObstacleKind;
  name: string;
  simPos: [number, number, number]; // [simX, simY, simZ] (MuJoCo eksenleri: X=ileri, Y=sol, Z=yukarı)
  simRotYaw?: number;               // Radyan (Z ekseni)
  simRotPitch?: number;             // Radyan (Y ekseni - eğimli bloklar için)
  simRotRoll?: number;              // Radyan (X ekseni - yan eğimli bloklar için)
  size?: [number, number, number];  // Genişlik, Derinlik, Yükseklik veya yarıçap
  colorVariant?: string;            // Örn: 'yellow', 'rust', 'toxic', 'concrete'
  thermalSignature?: number;        // 0.0 (soğuk) -> 1.0 (aşırı sıcak/canlı termal izi)
  collidable?: boolean;             // 3D çarpışma ve görsel/ToF raycast kutusu oluşturulsun mu?
  dynamic?: boolean;                // MuJoCo <freejoint> ile fiziksel devrilebilir/itilebilir dinamik cisim
  massKg?: number;                  // Dinamik cisim kütlesi (kg)
  hingeAxis?: 'pitch' | 'roll';     // Tahterevalli menteşe ekseni ('pitch'=ileri/geri, 'roll'=sağ/sol)
  wingLen?: number;                 // Tünel giriş/çıkış huni kanat uzunluğu (varsayılan 0.24 m; 0 ise kanatsız)
  userData?: Record<string, unknown>;
}

export interface UsarEnvironmentPreset {
  id: string;
  title: string;
  badge: string;
  description: string;
  recommendedSkill: string;
  defaultRobotSpawn: [number, number, number];
  defaultTargetWaypoint: { x: number; y: number };
  assets: UsarAssetDefinition[];
  hasPit?: boolean;
  pitConfig?: { cx: number; cy: number; hx: number; hy: number; bottomZ: number };
}

export interface ExternalEnvAssets {
  concreteDebrisMat?: THREE.MeshStandardMaterial;
  crackedConcreteMat?: THREE.MeshStandardMaterial;
  stoneVariations?: THREE.Object3D[];
  barrierModel?: THREE.Object3D | null;
  pipeTemplates?: Map<string, THREE.Object3D>;
}

export class UsarEnvironmentLibrary {
  private static instance: UsarEnvironmentLibrary | null = null;

  // Paylaşılan Procedural Materyaller & GPU Scratch Tamponları
  private materials: Map<string, THREE.Material> = new Map();
  private externalAssets: ExternalEnvAssets = {};
  private unitPebbleGeo: THREE.DodecahedronGeometry | null = null;
  private readonly pebbleTmpGroupMat = new THREE.Matrix4();
  private readonly pebbleTmpLocalMat = new THREE.Matrix4();
  private readonly pebbleTmpPos = new THREE.Vector3();
  private readonly pebbleTmpQuat = new THREE.Quaternion();
  private readonly pebbleTmpScale = new THREE.Vector3();
  private readonly pebbleTmpEuler = new THREE.Euler();
  private readonly pebbleTmpColor = new THREE.Color();

  // Kayıtlı Parkurlar
  private presets: Map<string, UsarEnvironmentPreset> = new Map();

  private constructor() {
    this.initDefaultMaterials();
    this.registerDefaultPresets();
  }

  public static getInstance(): UsarEnvironmentLibrary {
    if (!UsarEnvironmentLibrary.instance) {
      UsarEnvironmentLibrary.instance = new UsarEnvironmentLibrary();
    }
    return UsarEnvironmentLibrary.instance;
  }

  /**
   * Renderer tarafından asenkron yüklenen temiz 3D varlık referanslarını (mat bitişli) bağlar.
   */
  public setExternalAssets(assets: ExternalEnvAssets): void {
    this.externalAssets = assets;
  }

  private markNoRaycast(obj: THREE.Object3D): void {
    obj.traverse((child) => {
      child.userData.noRaycast = true;
    });
  }

  private hashString(s: string): number {
    let h = 2166136261;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  /**
   * MuJoCo (X=ileri, Y=sol, Z=yukarı) ve Three.js (-Y, Z, X) arasında birebir 3D roll/pitch/yaw dönüşümü.
   */
  private computeOrientationQuats(spec: UsarAssetDefinition): {
    qMj: THREE.Quaternion;
    qThree: THREE.Quaternion;
    hasRot: boolean;
  } {
    const roll = spec.simRotRoll ?? 0;
    const pitch = spec.simRotPitch ?? 0;
    const yaw = spec.simRotYaw ?? 0;
    const hasRot = Math.abs(roll) > 1e-4 || Math.abs(pitch) > 1e-4 || Math.abs(yaw) > 1e-4;
    if (!hasRot) {
      return { qMj: new THREE.Quaternion(), qThree: new THREE.Quaternion(), hasRot: false };
    }
    const qMj = new THREE.Quaternion().setFromEuler(new THREE.Euler(roll, pitch, yaw, 'ZYX'));
    // Yansıma T: (X, Y, Z)_mj -> (-Y, Z, X)_three (det = -1) eksenel dönüşüm: qThree = (qy, -qz, -qx, qw)
    const qThree = new THREE.Quaternion(qMj.y, -qMj.z, -qMj.x, qMj.w);
    return { qMj, qThree, hasRot: true };
  }

  private initDefaultMaterials(): void {
    // 1. Sarı Sanayi Tehlike Varili (HazMat / Flammable)
    this.materials.set(
      'barrel_yellow',
      new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        metalness: 0.65,
        roughness: 0.35,
      })
    );

    // 2. Paslı Sanayi Varili (Corroded Oil Drum)
    this.materials.set(
      'barrel_rust',
      new THREE.MeshStandardMaterial({
        color: 0xb45309,
        metalness: 0.40,
        roughness: 0.80,
      })
    );

    // 3. Zehirli Atık Yeşil Varili (Toxic Waste)
    this.materials.set(
      'barrel_toxic',
      new THREE.MeshStandardMaterial({
        color: 0x10b981,
        metalness: 0.55,
        roughness: 0.40,
        emissive: 0x064e3b,
        emissiveIntensity: 0.35,
      })
    );

    // 4. Çelik I-Beam & Yapısal Profil (Clean Satin Studio Steel)
    this.materials.set(
      'steel_beam',
      new THREE.MeshStandardMaterial({
        color: 0x475569,
        metalness: 0.72,
        roughness: 0.38,
        side: THREE.DoubleSide,
      })
    );

    this.materials.set(
      'steel_dark',
      new THREE.MeshStandardMaterial({
        color: 0x151d2a,
        metalness: 0.80,
        roughness: 0.36,
      })
    );

    this.materials.set(
      'steel_trim',
      new THREE.MeshStandardMaterial({
        color: 0x526175,
        metalness: 0.70,
        roughness: 0.40,
      })
    );

    this.materials.set(
      'ribbed_steel',
      new THREE.MeshStandardMaterial({
        color: 0x263142,
        metalness: 0.72,
        roughness: 0.42,
        side: THREE.DoubleSide,
      })
    );

    // 5. Paslı İnşaat Demiri (Rebar / Donatı)
    this.materials.set(
      'rebar_rust',
      new THREE.MeshStandardMaterial({
        color: 0x7c2d12,
        metalness: 0.62,
        roughness: 0.68,
      })
    );

    // 6. Mimari Mat Beton Zemin / Basamak Plakası (Dokudan Arındırılmış Stüdyo Mat)
    this.materials.set(
      'concrete_slab',
      new THREE.MeshStandardMaterial({
        color: 0x707e8f,
        metalness: 0.08,
        roughness: 0.78,
        side: THREE.DoubleSide,
      })
    );

    // 6a. Yüksek Prekast Beton Duvar (Labirent & Menfez Duvarları)
    this.materials.set(
      'concrete_wall',
      new THREE.MeshStandardMaterial({
        color: 0x475569,
        metalness: 0.10,
        roughness: 0.80,
        side: THREE.DoubleSide,
      })
    );

    // 6b. Kalıp Taşı / İnşaat Tuğlası (Terracotta Brick - Mat)
    this.materials.set(
      'brick_terracotta',
      new THREE.MeshStandardMaterial({
        color: 0xb0532c,
        metalness: 0.05,
        roughness: 0.82,
      })
    );

    // 6c. Kalıp Taşı / Beton Parke Taşı (Concrete Paving Brick - Mat)
    this.materials.set(
      'brick_concrete',
      new THREE.MeshStandardMaterial({
        color: 0x627082,
        metalness: 0.06,
        roughness: 0.84,
      })
    );

    // 6d. Çakıl Taşı / Doğal Moloz Taşı (3 Doğal Mat Ton)
    this.materials.set(
      'pebble_stone',
      new THREE.MeshStandardMaterial({
        color: 0x525f70,
        metalness: 0.08,
        roughness: 0.86,
      })
    );
    this.materials.set(
      'pebble_stone_0',
      new THREE.MeshStandardMaterial({
        color: 0x525f70,
        metalness: 0.08,
        roughness: 0.86,
      })
    );
    this.materials.set(
      'pebble_stone_1',
      new THREE.MeshStandardMaterial({
        color: 0x677487,
        metalness: 0.06,
        roughness: 0.84,
      })
    );
    this.materials.set(
      'pebble_stone_2',
      new THREE.MeshStandardMaterial({
        color: 0x424d5c,
        metalness: 0.08,
        roughness: 0.88,
      })
    );
    this.materials.set(
      'pebble_stone_instanced',
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        metalness: 0.07,
        roughness: 0.86,
      })
    );
    this.materials.set(
      'trench_void',
      new THREE.MeshBasicMaterial({
        color: 0x05080f,
      })
    );

    // 7. Yüksek Görünürlüklü Mat Kehribar İkaz Şeridi (Şerit Desensiz, Göz Yormayan)
    this.materials.set(
      'hazard_chevron',
      new THREE.MeshStandardMaterial({
        color: 0xd99b1e,
        metalness: 0.18,
        roughness: 0.45,
      })
    );

    this.materials.set(
      'hazard_nosing',
      new THREE.MeshStandardMaterial({
        color: 0xd99b1e,
        metalness: 0.18,
        roughness: 0.45,
      })
    );

    // 8. Menfez İçi Sıcak LED Aydınlatma Şeridi
    this.materials.set(
      'tunnel_led_amber',
      new THREE.MeshStandardMaterial({
        color: 0xfef3c7,
        emissive: 0xf59e0b,
        emissiveIntensity: 2.2,
        roughness: 0.25,
      })
    );

    // 9. Termal Kurtarma Kapsülü (Thermal Heat Beacon - FLIR Görünür)
    this.materials.set(
      'thermal_core',
      new THREE.MeshStandardMaterial({
        color: 0xef4444,
        emissive: 0xff3b30,
        emissiveIntensity: 1.9,
        metalness: 0.2,
        roughness: 0.2,
      })
    );

    // 10. Termal Kapsül Cam Kafesi
    this.materials.set(
      'capsule_glass',
      new THREE.MeshPhysicalMaterial({
        color: 0xffedd5,
        transmission: 0.82,
        opacity: 0.88,
        transparent: true,
        roughness: 0.15,
        ior: 1.5,
      })
    );

    // 11. Görünmez ToF Çarpışma Proxy Materyali
    this.materials.set(
      'collider_invisible',
      new THREE.MeshBasicMaterial({
        colorWrite: false,
        depthWrite: false,
        transparent: true,
        opacity: 0,
      })
    );
  }

  // =========================================================================
  // 3D PROCEDURAL NESNE ÜRETİCİLERİ (PROCEDURAL ASSET FACTORY)
  // =========================================================================

  /**
   * Endüstriyel Çelik Varil (Barrel) Üretir (Yivli gövde, güçlendirilmiş halkalar ve kapak).
   */
  public createBarrelMesh(spec: UsarAssetDefinition): THREE.Group {
    const group = new THREE.Group();
    group.name = spec.dynamic ? `dyn_${spec.name}` : (spec.name || 'industrial_barrel');

    const radius = spec.size?.[0] ?? 0.22;
    const height = spec.size?.[2] ?? 0.75;
    const matKey = spec.colorVariant ? `barrel_${spec.colorVariant}` : 'barrel_yellow';
    const mat = this.materials.get(matKey) || this.materials.get('barrel_yellow')!;
    const yOff = spec.dynamic ? 0 : height / 2;

    // Ana Silindir Gövde
    const bodyGeom = new THREE.CylinderGeometry(radius, radius, height, 20, 4);
    const bodyMesh = new THREE.Mesh(bodyGeom, mat);
    bodyMesh.castShadow = true;
    bodyMesh.receiveShadow = true;
    bodyMesh.position.y = yOff;
    group.add(bodyMesh);

    // Varil Çemberleri (2 adet güçlendirme yivi)
    const ringMat = this.materials.get('steel_beam')!;
    const ringGeom = new THREE.TorusGeometry(radius + 0.006, 0.009, 8, 24);
    ringGeom.rotateX(Math.PI / 2);

    const ring1 = new THREE.Mesh(ringGeom, ringMat);
    ring1.position.y = spec.dynamic ? -height * 0.16 : height * 0.34;
    this.markNoRaycast(ring1);
    group.add(ring1);

    const ring2 = new THREE.Mesh(ringGeom, ringMat);
    ring2.position.y = spec.dynamic ? height * 0.16 : height * 0.66;
    this.markNoRaycast(ring2);
    group.add(ring2);

    // Tehlike / Kimyasal İkaz Şeridi
    const stripeGeom = new THREE.CylinderGeometry(radius + 0.0015, radius + 0.0015, height * 0.18, 20);
    const stripeMat = this.materials.get('hazard_nosing')!;
    const stripe = new THREE.Mesh(stripeGeom, stripeMat);
    stripe.position.y = yOff;
    this.markNoRaycast(stripe);
    group.add(stripe);

    // Koordinat Dönüşümü: Dinamik cisimlerde MuJoCo CoM tam silindir merkezindedir
    const [sx, sy, sz] = spec.simPos;
    group.position.set(-sy, spec.dynamic ? sz + height / 2 : sz, sx);
    const { qThree, hasRot } = this.computeOrientationQuats(spec);
    if (hasRot) {
      group.quaternion.copy(qThree);
    }

    group.userData = {
      ...spec,
      type: 'barrel',
      isThermal: (spec.thermalSignature ?? 0) > 0.3,
    };

    return group;
  }

  /**
   * Çelik Profil / I-Beam Kiriş (Eğilmiş, çökmüş bina çelik iskeleti + üst geçit güvenlik desteği)
   */
  public createIBeamMesh(spec: UsarAssetDefinition): THREE.Group {
    const group = new THREE.Group();
    group.name = spec.name || 'steel_i_beam';

    const length = spec.size?.[0] ?? 1.80; // Kiriş boyu (Three Z)
    const width = spec.size?.[1] ?? 0.18;  // Başlık genişliği (Three X)
    const height = spec.size?.[2] ?? 0.22; // Gövde yüksekliği (Three Y)
    const thickness = Math.min(0.018, height * 0.28);

    const shape = new THREE.Shape();
    const w2 = width / 2;
    const h2 = height / 2;

    // I-Beam Kesiti (H-kesit)
    shape.moveTo(-w2, -h2);
    shape.lineTo(w2, -h2);
    shape.lineTo(w2, -h2 + thickness);
    shape.lineTo(thickness / 2, -h2 + thickness);
    shape.lineTo(thickness / 2, h2 - thickness);
    shape.lineTo(w2, h2 - thickness);
    shape.lineTo(w2, h2);
    shape.lineTo(-w2, h2);
    shape.lineTo(-w2, h2 - thickness);
    shape.lineTo(-thickness / 2, h2 - thickness);
    shape.lineTo(-thickness / 2, -h2 + thickness);
    shape.lineTo(-w2, -h2 + thickness);
    shape.closePath();

    const extrudeSettings: THREE.ExtrudeGeometryOptions = {
      steps: 1,
      depth: length,
      bevelEnabled: true,
      bevelThickness: 0.002,
      bevelSize: 0.002,
      bevelSegments: 2,
    };

    const geom = new THREE.ExtrudeGeometry(shape, extrudeSettings);
    geom.center();

    const mat = this.materials.get('ribbed_steel') || this.materials.get('steel_beam')!;
    const mesh = new THREE.Mesh(geom, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);

    // Kiriş uç cıvatalı bağlantı plakaları (End Gussets - No Raycast)
    const darkSteel = this.materials.get('steel_dark')!;
    const plateGeo = new THREE.BoxGeometry(0.014, height + 0.006, length + 0.006);
    for (const side of [-1, 1]) {
      const endPlate = new THREE.Mesh(plateGeo, darkSteel);
      endPlate.position.set(side * (width / 2 - 0.004), 0, 0);
      endPlate.castShadow = true;
      this.markNoRaycast(endPlate);
      group.add(endPlate);
    }

    const [sx, sy, sz] = spec.simPos;
    // Üstten geçen kirişler (low_beam_1 gibi) için tehlike ikaz bandı ve yan destek ayakları
    if (sz >= 0.09) {
      const chevMat = this.materials.get('hazard_chevron')!;
      const stripGeo = new THREE.BoxGeometry(width + 0.006, height * 0.34, length + 0.008);
      const warnBand = new THREE.Mesh(stripGeo, chevMat);
      warnBand.position.set(0, -height * 0.31, 0);
      this.markNoRaycast(warnBand);
      group.add(warnBand);

      // Zemin bağlantı çelik dikmeleri (Havada asılı görünümü ortadan kaldırır, koridor dışından destekler; fizik + ToF ile 1:1)
      const stanchionH = sz + height / 2;
      const stGeo = new THREE.BoxGeometry(0.026, stanchionH, length * 0.72);
      const footGeo = new THREE.BoxGeometry(0.056, 0.014, length * 0.90);
      for (const side of [-1, 1]) {
        const stX = side * (width / 2 - 0.014);
        const st = new THREE.Mesh(stGeo, darkSteel);
        st.position.set(stX, -height / 2 - sz / 2, 0);
        st.castShadow = true;
        st.receiveShadow = true;
        group.add(st);

        const pad = new THREE.Mesh(footGeo, darkSteel);
        pad.position.set(stX, -height / 2 - sz + 0.007, 0);
        pad.receiveShadow = true;
        group.add(pad);
      }
    }

    group.position.set(-sy, sz + height / 2, sx);
    const { qThree, hasRot } = this.computeOrientationQuats(spec);
    if (hasRot) {
      group.quaternion.copy(qThree);
    }

    group.userData = { ...spec, type: 'i_beam' };
    return group;
  }

  /**
   * Beton Zemin Basamağı / Duvar Plakası (PBR Beton + Tehlike Şeridi + Çelik Yan Profil)
   */
  public createConcreteSlabMesh(spec: UsarAssetDefinition): THREE.Group {
    const group = new THREE.Group();
    group.name = spec.name || 'concrete_slab';

    const dx = spec.size?.[0] ?? 0.60; // Three Z
    const dy = spec.size?.[1] ?? 1.80; // Three X
    const dz = spec.size?.[2] ?? 0.08; // Three Y

    const isTallWall = dz >= 0.18;
    const isClimbStep = dz < 0.14;

    const boxGeom = new THREE.BoxGeometry(dy, dz, dx);
    const boxMat = (isTallWall ? this.materials.get('concrete_wall') : this.materials.get('concrete_slab'))!;
    const block = new THREE.Mesh(boxGeom, boxMat);
    block.castShadow = true;
    block.receiveShadow = true;
    group.add(block);

    const chevMat = this.materials.get('hazard_chevron')!;
    const darkSteel = this.materials.get('steel_dark')!;
    const trimSteel = this.materials.get('steel_trim')!;
    const ribbedSteel = this.materials.get('ribbed_steel')!;

    if (isClimbStep && dy >= 0.25 && dx >= 0.18) {
      // 1. Ön ve arka kenarlarda mat kehribar ikaz burunları (Hazard Nosings)
      const noseD = Math.min(0.020, dx * 0.16);
      const noseH = Math.min(0.005, dz * 0.28);
      const noseGeo = new THREE.BoxGeometry(dy - 0.012, noseH, noseD);
      for (const zSide of [-1, 1]) {
        const nose = new THREE.Mesh(noseGeo, chevMat);
        nose.position.set(0, dz / 2 - noseH / 2 + 0.0007, zSide * (dx / 2 - noseD / 2 + 0.0005));
        nose.castShadow = true;
        nose.receiveShadow = true;
        this.markNoRaycast(nose);
        group.add(nose);
      }

      // 2. Üst yüzeyde satin koyu çelik yürüme plakası (Anti-Slip Tread Deck)
      const treadW = dy - 0.06;
      const treadD = Math.max(0.05, dx - noseD * 2 - 0.018);
      const treadGeo = new THREE.BoxGeometry(treadW, 0.0018, treadD);
      const tread = new THREE.Mesh(treadGeo, ribbedSteel);
      tread.position.set(0, dz / 2 + 0.0009, 0);
      tread.receiveShadow = true;
      this.markNoRaycast(tread);
      group.add(tread);

      // 3. Sol ve sağ galvanizli çelik yan limon kirişleri (Steel Side Stringers)
      const trimGeo = new THREE.BoxGeometry(0.008, dz + 0.002, dx + 0.002);
      for (const xSide of [-1, 1]) {
        const trim = new THREE.Mesh(trimGeo, trimSteel);
        trim.position.set(xSide * (dy / 2 - 0.002), 0, 0);
        trim.castShadow = true;
        this.markNoRaycast(trim);
        group.add(trim);
      }
    } else if (isClimbStep && dy >= 0.10 && dx >= 0.10) {
      // NIST Stepfield / Çapraz İki Parçalı Basamak Sütun Başlığı
      const capPad = new THREE.Mesh(new THREE.BoxGeometry(dy - 0.016, 0.002, dx - 0.016), ribbedSteel);
      capPad.position.set(0, dz / 2 + 0.001, 0);
      capPad.receiveShadow = true;
      this.markNoRaycast(capPad);
      group.add(capPad);
    } else if (isTallWall) {
      // 1. Zemin ankraj çelik tekmelik plakası (Base Kickplate)
      const kickH = 0.022;
      const kickGeo = new THREE.BoxGeometry(dy + 0.006, kickH, dx + 0.006);
      const kick = new THREE.Mesh(kickGeo, darkSteel);
      kick.position.set(0, -dz / 2 + kickH / 2, 0);
      kick.receiveShadow = true;
      this.markNoRaycast(kick);
      group.add(kick);

      // 2. Duvar tepesinde mat kehribar güvenlik başlığı
      const capH = 0.014;
      const capGeo = new THREE.BoxGeometry(dy + 0.004, capH, dx + 0.004);
      const cap = new THREE.Mesh(capGeo, chevMat);
      cap.position.set(0, dz / 2 - capH / 2 + 0.001, 0);
      cap.castShadow = true;
      this.markNoRaycast(cap);
      group.add(cap);

      // 3. Modüler prekast duvar derz dikmeleri (Steel Panel Mullions)
      const alongZ = dx >= dy;
      const span = alongZ ? dx : dy;
      const nCols = Math.max(2, Math.round(span / 0.48) + 1);
      const colH = dz - kickH - capH;
      const colGeo = alongZ
        ? new THREE.BoxGeometry(dy + 0.008, colH, 0.016)
        : new THREE.BoxGeometry(0.016, colH, dx + 0.008);
      for (let i = 0; i < nCols; i++) {
        const frac = nCols === 1 ? 0 : i / (nCols - 1) - 0.5;
        const pos = frac * Math.max(0.02, span - 0.024);
        const mullion = new THREE.Mesh(colGeo, trimSteel);
        mullion.position.set(alongZ ? 0 : pos, -dz / 2 + kickH + colH / 2, alongZ ? pos : 0);
        mullion.castShadow = true;
        mullion.receiveShadow = true;
        this.markNoRaycast(mullion);
        group.add(mullion);
      }
    }

    const [sx, sy, sz] = spec.simPos;
    group.position.set(-sy, sz + dz / 2, sx);
    const { qThree, hasRot } = this.computeOrientationQuats(spec);
    if (hasRot) {
      group.quaternion.copy(qThree);
    }

    group.userData = { ...spec, type: 'concrete_slab' };
    return group;
  }

  /**
   * Kırık Moloz Bloğu (Donatı Demirleri Fırlamış + Kırık Beton Katmanlı NIST Parçası)
   */
  public createRubbleBlockMesh(spec: UsarAssetDefinition): THREE.Group {
    const group = new THREE.Group();
    group.name = spec.dynamic ? `dyn_${spec.name}` : (spec.name || 'rubble_block');

    const dx = spec.size?.[0] ?? 0.24;
    const dy = spec.size?.[1] ?? 0.24;
    const dz = spec.size?.[2] ?? 0.08;

    // Ana Kırık Beton Plaka (MuJoCo ile birebir 1-e-1: dy, dz, dx)
    const boxGeom = new THREE.BoxGeometry(dy, dz, dx);
    const boxMat = this.materials.get('concrete_slab')!;
    const block = new THREE.Mesh(boxGeom, boxMat);
    block.castShadow = true;
    block.receiveShadow = true;
    group.add(block);

    // Kırık üst katman & kenar beton kırpıntısı (fiziksel üst yüzeyi +dz/2 aşmaz, ayak gömülmesi/havada parça olmaz)
    const spallMat = this.materials.get('concrete_wall')!;
    const spallH = Math.min(0.012, dz * 0.16);
    const spallGeo = new THREE.BoxGeometry(dy * 0.50, spallH, dx * 0.46);
    const spall = new THREE.Mesh(spallGeo, spallMat);
    spall.position.set(-dy * 0.14, dz * 0.5 - spallH * 0.5, dx * 0.10);
    spall.rotation.set(0, 0.14, 0);
    spall.castShadow = true;
    this.markNoRaycast(spall);
    group.add(spall);

    // Küçük moloz bloklarında (< 0.35m) blok sınırları içinde gömülü donatı detayı
    if (dx <= 0.35 && dy <= 0.35) {
      const crumbR = Math.min(dx, dy, dz) * 0.14;
      const crumbGeo = new THREE.DodecahedronGeometry(crumbR, 0);
      for (const [cx, cz] of [
        [dy * 0.42, -dx * 0.24],
        [-dy * 0.40, dx * 0.28],
      ]) {
        const crumb = new THREE.Mesh(crumbGeo, spallMat);
        crumb.position.set(cx, -dz * 0.5 + crumbR, cz);
        crumb.castShadow = true;
        this.markNoRaycast(crumb);
        group.add(crumb);
      }

      const rebarMat = this.materials.get('rebar_rust')!;
      const rebarLen = Math.min(0.14, dx * 0.65);
      const rebarGeom = new THREE.CylinderGeometry(0.004, 0.004, rebarLen, 6);
      rebarGeom.rotateX(Math.PI / 2);

      const rebar1 = new THREE.Mesh(rebarGeom, rebarMat);
      rebar1.position.set(dy * 0.22, dz * 0.36, 0.01);
      rebar1.rotation.y = 0.22;
      this.markNoRaycast(rebar1);
      group.add(rebar1);

      const rebar2 = new THREE.Mesh(rebarGeom, rebarMat);
      rebar2.position.set(-dy * 0.18, dz * 0.32, dx * 0.10);
      rebar2.rotation.y = -0.30;
      this.markNoRaycast(rebar2);
      group.add(rebar2);
    }

    const [sx, sy, sz] = spec.simPos;
    group.position.set(-sy, sz + dz / 2, sx);
    const { qThree, hasRot } = this.computeOrientationQuats(spec);
    if (hasRot) {
      group.quaternion.copy(qThree);
    }

    group.userData = { ...spec, type: 'rubble_block' };
    return group;
  }

  /**
   * Kalıp Taşı / İnşaat Moloz Tuğlası (Paving Brick / Masonry Stone)
   */
  public createBrickMesh(spec: UsarAssetDefinition): THREE.Group {
    const group = new THREE.Group();
    group.name = spec.dynamic ? `dyn_${spec.name}` : (spec.name || 'brick');

    const dx = spec.size?.[0] ?? 0.16;
    const dy = spec.size?.[1] ?? 0.10;
    const dz = spec.size?.[2] ?? 0.032;

    const boxGeom = new THREE.BoxGeometry(dy, dz, dx);
    const matKey = spec.colorVariant === 'concrete' ? 'brick_concrete' : 'brick_terracotta';
    const boxMat = this.materials.get(matKey) || this.materials.get('brick_terracotta')!;
    const block = new THREE.Mesh(boxGeom, boxMat);
    block.castShadow = true;
    block.receiveShadow = true;
    group.add(block);

    // Tuğla üst yüzeyinde delik/harç girinti detayı (Masonry Cores - No Raycast)
    if (dy >= 0.045 && dx >= 0.07) {
      const holeMat = this.materials.get('steel_dark')!;
      const holeGeo = new THREE.CylinderGeometry(Math.min(dx, dy) * 0.13, Math.min(dx, dy) * 0.13, 0.002, 8);
      for (const zOff of [-dx * 0.22, dx * 0.22]) {
        const hole = new THREE.Mesh(holeGeo, holeMat);
        hole.position.set(0, dz / 2 + 0.0005, zOff);
        this.markNoRaycast(hole);
        group.add(hole);
      }
    }

    const [sx, sy, sz] = spec.simPos;
    group.position.set(-sy, sz + dz / 2, sx);
    const { qThree, hasRot } = this.computeOrientationQuats(spec);
    if (hasRot) {
      group.quaternion.copy(qThree);
    }

    group.userData = { ...spec, type: 'brick' };
    return group;
  }

  /**
   * Gerçek Menteşeli Dinamik Tahterevalli & Yalpalama Köprüsü (MuJoCo 1-DOF Hinge Joint)
   * Pitch ekseninde robot yürüyüşüyle öne/arkaya yatar; Roll ekseninde sağ/sol devrilme dengesini sınar.
   */
  public createSeesawMeshes(spec: UsarAssetDefinition): {
    standGroup: THREE.Group;
    deckGroup: THREE.Group;
  } {
    const dx = spec.size?.[0] ?? 0.64;     // Uzunluk (Three Z)
    const dy = spec.size?.[1] ?? 0.58;     // Genişlik (Three X)
    const pivotZ = spec.size?.[2] ?? 0.056; // Mil yüksekliği
    const deckThick = 0.018;
    const axis = spec.hingeAxis ?? 'pitch';
    const [sx, sy, sz] = spec.simPos;

    const darkSteel = this.materials.get('steel_dark')!;
    const trimSteel = this.materials.get('steel_trim')!;
    const ribbedSteel = this.materials.get('ribbed_steel')!;
    const amber = this.materials.get('hazard_nosing')!;

    // 1. Statik Zemin Sehpası & Rulman Dikmeleri
    const standGroup = new THREE.Group();
    standGroup.name = `${spec.name}_stand`;
    standGroup.position.set(-sy, sz, sx);

    if (axis === 'roll') {
      const base = new THREE.Mesh(new THREE.BoxGeometry(dy * 0.62, 0.008, dx * 0.94), darkSteel);
      base.position.y = 0.004;
      base.receiveShadow = true;
      standGroup.add(base);

      const spineH = Math.max(0.012, pivotZ - deckThick * 0.65);
      const spine = new THREE.Mesh(new THREE.BoxGeometry(0.026, spineH, dx * 0.92), trimSteel);
      spine.position.y = spineH / 2 + 0.004;
      spine.castShadow = true;
      standGroup.add(spine);

      const axle = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.009, dx * 0.98, 12), amber);
      axle.rotation.x = Math.PI / 2;
      axle.position.y = pivotZ - 0.009;
      standGroup.add(axle);
    } else {
      const base = new THREE.Mesh(new THREE.BoxGeometry(dy + 0.05, 0.008, 0.14), darkSteel);
      base.position.y = 0.004;
      base.receiveShadow = true;
      standGroup.add(base);

      // Merkez destek takozu: robotun tahterevalli altına girip sıkışmasını engeller (MuJoCo ile 1:1)
      const pedH = Math.max(0.014, pivotZ - 0.014);
      const ped = new THREE.Mesh(new THREE.BoxGeometry(dy * 0.90, pedH, dx * 0.56), trimSteel);
      ped.position.y = pedH / 2 + 0.004;
      ped.castShadow = true;
      ped.receiveShadow = true;
      standGroup.add(ped);

      const stGeo = new THREE.BoxGeometry(0.022, pivotZ + 0.012, 0.045);
      for (const xSide of [-1, 1]) {
        const st = new THREE.Mesh(stGeo, trimSteel);
        st.position.set(xSide * (dy / 2 + 0.018), (pivotZ + 0.012) / 2, 0);
        st.castShadow = true;
        standGroup.add(st);
      }

      const axle = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.009, dy + 0.05, 12), amber);
      axle.rotation.z = Math.PI / 2;
      axle.position.y = pivotZ;
      standGroup.add(axle);
    }
    this.markNoRaycast(standGroup);

    // 2. Dinamik Menteşeli Çelik Köprü Güvertesi (MuJoCo <body name="dyn_..."> ile 1:1 senkron)
    const deckGroup = new THREE.Group();
    deckGroup.name = `dyn_${spec.name}`;
    deckGroup.position.set(-sy, sz + pivotZ, sx);

    const deck = new THREE.Mesh(new THREE.BoxGeometry(dy, deckThick, dx), ribbedSteel);
    deck.castShadow = true;
    deck.receiveShadow = true;
    deckGroup.add(deck);

    // Ön/arka ve yan kehribar ikaz rayları
    const railGeo = new THREE.BoxGeometry(dy + 0.004, 0.006, 0.022);
    for (const zSide of [-1, 1]) {
      const rail = new THREE.Mesh(railGeo, amber);
      rail.position.set(0, deckThick / 2 + 0.001, zSide * (dx / 2 - 0.012));
      this.markNoRaycast(rail);
      deckGroup.add(rail);
    }

    const sideBorderGeo = new THREE.BoxGeometry(0.014, deckThick + 0.004, dx - 0.044);
    for (const xSide of [-1, 1]) {
      const sb = new THREE.Mesh(sideBorderGeo, darkSteel);
      sb.position.set(xSide * (dy / 2 - 0.005), 0.001, 0);
      this.markNoRaycast(sb);
      deckGroup.add(sb);
    }

    deckGroup.userData = { ...spec, type: 'seesaw' };
    return { standGroup, deckGroup };
  }

  /**
   * Çakıl Taşı / Doğal Moloz Taşı (Poly Haven Photogrammetry Kaya + Hafif ToF Proxy)
   */
  public createPebbleMesh(spec: UsarAssetDefinition): THREE.Group {
    const group = new THREE.Group();
    group.name = spec.name || 'pebble';

    const r = spec.size?.[0] ?? 0.026;
    const h = this.hashString(spec.name || 'pebble');
    const pebbleMat = this.materials.get(`pebble_stone_${h % 3}`) || this.materials.get('pebble_stone')!;
    const stones = this.externalAssets.stoneVariations;

    if (stones && stones.length > 0) {
      const src = stones[h % stones.length];
      const stoneMesh = src.clone();
      const nw = (src.userData?.nativeWidth as number) || 1.0;
      const nh = (src.userData?.nativeHeight as number) || 1.0;
      const jx = 0.90 + ((h >>> 4) % 27) / 100;
      const jz = 0.90 + ((h >>> 10) % 27) / 100;
      const scaleX = (2.10 * r * jx) / nw;
      const scaleZ = (2.10 * r * jz) / nw;
      const scaleY = (1.96 * r) / nh;
      stoneMesh.scale.set(scaleX, scaleY, scaleZ);
      // Tabanı y=-r'ye yerleştir (group y=sz+r olduğu için tepe noktası MuJoCo sz+2r ile 1:1 hizalanır)
      stoneMesh.position.y = -r;
      stoneMesh.rotation.y = ((h % 360) * Math.PI) / 180;
      stoneMesh.traverse((c) => {
        if ((c as THREE.Mesh).isMesh) {
          (c as THREE.Mesh).material = pebbleMat;
          c.castShadow = true;
          c.receiveShadow = true;
        }
      });
      this.markNoRaycast(stoneMesh);
      group.add(stoneMesh);
    } else {
      const geom = new THREE.DodecahedronGeometry(r, 1);
      const mesh = new THREE.Mesh(geom, pebbleMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);
    }

    const [sx, sy, sz] = spec.simPos;
    group.position.set(-sy, sz + r, sx);
    const { qThree, hasRot } = this.computeOrientationQuats(spec);
    if (hasRot) {
      group.quaternion.copy(qThree);
    }

    group.userData = { ...spec, type: 'pebble' };
    return group;
  }

  /**
   * USAR Alçak Menfez Tüneli (PBR Beton Duvarlar + Çelik Portal Kemerleri + İkaz Lintel + İç LED)
   */
  public createTunnelMesh(spec: UsarAssetDefinition): THREE.Group {
    const group = new THREE.Group();
    group.name = spec.name || 'usar_tunnel';

    const length = spec.size?.[0] ?? 1.40;
    const innerWidth = spec.size?.[1] ?? 1.55;
    const clearHeight = spec.size?.[2] ?? 0.24;
    const wallThick = 0.08;
    const roofThick = 0.05;

    const wallMat = this.materials.get('concrete_wall')!;
    const roofMat = this.materials.get('ribbed_steel')!;
    const chevMat = this.materials.get('hazard_chevron')!;
    const darkSteel = this.materials.get('steel_dark')!;
    const trimSteel = this.materials.get('steel_trim')!;
    const ledMat = this.materials.get('tunnel_led_amber')!;

    const [sx, sy, sz] = spec.simPos;
    const visHalfW = innerWidth / 2 + 0.008;
    const visClearH = clearHeight + 0.005;
    const totalHeight = visClearH + roofThick;

    // 1. Sol & Sağ Beton Menfez Duvarları
    const wallGeo = new THREE.BoxGeometry(wallThick, totalHeight, length);

    const leftWall = new THREE.Mesh(wallGeo, wallMat);
    leftWall.position.set(-(visHalfW + wallThick / 2), totalHeight / 2, 0);
    leftWall.castShadow = true;
    leftWall.receiveShadow = true;
    group.add(leftWall);

    const rightWall = new THREE.Mesh(wallGeo, wallMat);
    rightWall.position.set(visHalfW + wallThick / 2, totalHeight / 2, 0);
    rightWall.castShadow = true;
    rightWall.receiveShadow = true;
    group.add(rightWall);

    // 2. Endüstriyel Çelik Tavan Plakası
    const roofW = visHalfW * 2 + 2 * wallThick;
    const roofGeo = new THREE.BoxGeometry(roofW, roofThick, length);
    const roof = new THREE.Mesh(roofGeo, roofMat);
    roof.position.set(0, visClearH + roofThick / 2, 0);
    roof.castShadow = true;
    roof.receiveShadow = true;
    group.add(roof);

    // 3. Dış Yapısal Çelik H-Profil Kemer Kaburgaları (3 adet - MuJoCo + ToF Raycast ile 1:1)
    const ribThickness = 0.028;
    const ribOut = 0.022;
    const colGeo = new THREE.BoxGeometry(ribOut, totalHeight + ribOut, ribThickness);
    const beamGeo = new THREE.BoxGeometry(roofW + ribOut * 2, ribOut, ribThickness);
    for (const zRib of [-length * 0.43, 0, length * 0.43]) {
      for (const xSide of [-1, 1]) {
        const col = new THREE.Mesh(colGeo, darkSteel);
        col.position.set(xSide * (visHalfW + wallThick + ribOut / 2 - 0.002), (totalHeight + ribOut) / 2, zRib);
        col.castShadow = true;
        group.add(col);
      }
      const cross = new THREE.Mesh(beamGeo, darkSteel);
      cross.position.set(0, totalHeight + ribOut / 2 - 0.002, zRib);
      cross.castShadow = true;
      group.add(cross);
    }

    // 4. Giriş & Çıkış Alçak Tavan İkaz Alınlıkları
    const lintelW = visHalfW * 2 + wallThick * 1.5;
    const lintelH = roofThick * 0.88;
    const lintelGeo = new THREE.BoxGeometry(lintelW, lintelH, 0.014);
    for (const zSide of [-1, 1]) {
      const lintel = new THREE.Mesh(lintelGeo, chevMat);
      lintel.position.set(0, visClearH + roofThick * 0.52, zSide * (length / 2 + 0.006));
      lintel.castShadow = true;
      this.markNoRaycast(lintel);
      group.add(lintel);
    }

    // 5. İç Tünel Kehribar LED Aydınlatma Şeritleri + Işık (No Raycast)
    const ledGeo = new THREE.BoxGeometry(0.008, 0.008, length * 0.86);
    for (const xSide of [-1, 1]) {
      const ledStrip = new THREE.Mesh(ledGeo, ledMat);
      ledStrip.position.set(xSide * (visHalfW - 0.004), visClearH - 0.009, 0);
      this.markNoRaycast(ledStrip);
      group.add(ledStrip);
    }
    const interiorLight = new THREE.PointLight(0xffb347, 0.85, 1.4, 2.0);
    interiorLight.position.set(0, visClearH - 0.025, 0);
    this.markNoRaycast(interiorLight);
    group.add(interiorLight);

    // 6. Kılavuz Giriş & Çıkış Kanatları (Funnel Chamfers: 30 derece açılı)
    const wingLen = spec.wingLen ?? 0.24;
    if (wingLen > 0.005) {
      const wingAngle = 0.5236; // 30 derece radyan
      const wingGeo = new THREE.BoxGeometry(wallThick, totalHeight, wingLen);
      const wingCapGeo = new THREE.BoxGeometry(wallThick + 0.004, 0.014, wingLen + 0.004);

      const wingSpecs = [
        { x: -(visHalfW + wallThick / 2 + (wingLen / 2) * Math.sin(wingAngle)), z: -(length / 2 + (wingLen / 2) * Math.cos(wingAngle)), rotY: wingAngle },
        { x: visHalfW + wallThick / 2 + (wingLen / 2) * Math.sin(wingAngle), z: -(length / 2 + (wingLen / 2) * Math.cos(wingAngle)), rotY: -wingAngle },
        { x: -(visHalfW + wallThick / 2 + (wingLen / 2) * Math.sin(wingAngle)), z: length / 2 + (wingLen / 2) * Math.cos(wingAngle), rotY: -wingAngle },
        { x: visHalfW + wallThick / 2 + (wingLen / 2) * Math.sin(wingAngle), z: length / 2 + (wingLen / 2) * Math.cos(wingAngle), rotY: wingAngle },
      ];
      for (const ws of wingSpecs) {
        const wing = new THREE.Mesh(wingGeo, wallMat);
        wing.position.set(ws.x, totalHeight / 2, ws.z);
        wing.rotation.y = ws.rotY;
        wing.castShadow = true;
        wing.receiveShadow = true;
        group.add(wing);

        const wingCap = new THREE.Mesh(wingCapGeo, chevMat);
        wingCap.position.set(ws.x, totalHeight - 0.006, ws.z);
        wingCap.rotation.y = ws.rotY;
        this.markNoRaycast(wingCap);
        group.add(wingCap);
      }
    }

    // 4 köşe dikey çelik koruma tamponu (No Raycast)
    const bumperGeo = new THREE.CylinderGeometry(wallThick * 0.48, wallThick * 0.48, totalHeight + 0.006, 12);
    for (const xSide of [-1, 1]) {
      for (const zSide of [-1, 1]) {
        const bumper = new THREE.Mesh(bumperGeo, trimSteel);
        bumper.position.set(xSide * (visHalfW + wallThick / 2), totalHeight / 2, zSide * (length / 2));
        bumper.castShadow = true;
        this.markNoRaycast(bumper);
        group.add(bumper);
      }
    }

    group.position.set(-sy, sz, sx);
    if (spec.simRotYaw) {
      group.rotation.y = -spec.simRotYaw;
    }

    group.userData = { ...spec, type: 'tunnel', clearHeight };
    return group;
  }

  /**
   * Özel Bölge Zemin İşaretçisi (Threat / Righting Alanları İçin Holografik Çerçeve)
   */
  public createZoneMarkerMesh(spec: UsarAssetDefinition): THREE.Group {
    const group = new THREE.Group();
    group.name = spec.name || 'zone_marker';

    const dx = spec.size?.[0] ?? 1.2;
    const dy = spec.size?.[1] ?? 1.8;
    const color = spec.colorVariant === 'threat' ? 0xf59e0b : 0xec4899;

    const planeGeo = new THREE.PlaneGeometry(dy, dx);
    const planeMat = new THREE.MeshBasicMaterial({
      color: color,
      transparent: true,
      opacity: 0.22,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(planeGeo, planeMat);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.y = 0.005;
    group.add(mesh);

    const edges = new THREE.EdgesGeometry(planeGeo);
    const lineMat = new THREE.LineBasicMaterial({ color: color });
    const line = new THREE.LineSegments(edges, lineMat);
    line.rotation.x = -Math.PI / 2;
    line.position.y = 0.006;
    group.add(line);

    const [sx, sy, sz] = spec.simPos;
    group.position.set(-sy, sz, sx);
    group.userData = { ...spec, type: 'zone_marker' };
    return group;
  }

  /**
   * Termal Arama-Kurtarma Hedef Kapsülü (FLIR Sinyal Feneri + Roll-Cage + Radar Halkası)
   */
  public createThermalRescueCapsule(spec: UsarAssetDefinition): THREE.Group {
    const group = new THREE.Group();
    group.name = spec.name || 'thermal_victim_beacon';

    const radius = spec.size?.[0] ?? 0.16;
    const height = spec.size?.[2] ?? 0.35;

    const darkSteel = this.materials.get('steel_dark')!;
    const trimSteel = this.materials.get('steel_trim')!;
    const chevMat = this.materials.get('hazard_chevron')!;

    // 1. Sekizgen Endüstriyel Kaide + Sarı-Siyah Yakalı Taban
    const baseGeo = new THREE.CylinderGeometry(radius * 1.15, radius * 1.28, 0.032, 8);
    const bottomCap = new THREE.Mesh(baseGeo, darkSteel);
    bottomCap.position.y = 0.016;
    bottomCap.castShadow = true;
    bottomCap.receiveShadow = true;
    group.add(bottomCap);

    const collarGeo = new THREE.CylinderGeometry(radius * 1.08, radius * 1.12, 0.010, 8);
    const collar = new THREE.Mesh(collarGeo, chevMat);
    collar.position.y = 0.035;
    group.add(collar);

    // 2. 4 Dikey Koruyucu Kafes Direği
    const strutGeo = new THREE.CylinderGeometry(0.005, 0.005, height - 0.036, 6);
    for (let i = 0; i < 4; i++) {
      const ang = (i * Math.PI) / 2 + Math.PI / 4;
      const strut = new THREE.Mesh(strutGeo, trimSteel);
      strut.position.set(Math.cos(ang) * radius * 0.94, height / 2, Math.sin(ang) * radius * 0.94);
      strut.castShadow = true;
      group.add(strut);
    }

    // 3. Parıldayan İç Termal Çekirdek & Yarı Saydam Cam Muhafaza
    const coreGeom = new THREE.SphereGeometry(radius * 0.56, 16, 16);
    const coreMat = this.materials.get('thermal_core')!;
    const core = new THREE.Mesh(coreGeom, coreMat);
    core.position.y = height * 0.52;
    group.add(core);

    const glassGeo = new THREE.CylinderGeometry(radius * 0.80, radius * 0.80, height * 0.66, 16);
    const glassMat = this.materials.get('capsule_glass')!;
    const glass = new THREE.Mesh(glassGeo, glassMat);
    glass.position.y = height * 0.52;
    group.add(glass);

    // 4. Tepe Kapağı ve Telemetri Anteni
    const topGeo = new THREE.CylinderGeometry(radius * 1.05, radius * 1.12, 0.026, 8);
    const topCap = new THREE.Mesh(topGeo, darkSteel);
    topCap.position.y = height - 0.013;
    topCap.castShadow = true;
    group.add(topCap);

    const antGeo = new THREE.CylinderGeometry(0.002, 0.003, 0.08, 6);
    const ant = new THREE.Mesh(antGeo, trimSteel);
    ant.position.y = height + 0.04;
    group.add(ant);

    const tipGeo = new THREE.SphereGeometry(0.007, 8, 8);
    const tip = new THREE.Mesh(tipGeo, coreMat);
    tip.position.y = height + 0.082;
    group.add(tip);

    // 5. Nabız Gibi Yanıp Sönen Acil Durum Işığı + Zemin Radar Halkası
    const beaconLight = new THREE.PointLight(0xff3344, 2.4, 3.5, 1.8);
    beaconLight.position.y = height * 0.55 + 0.04;
    group.add(beaconLight);

    const radarGeo = new THREE.RingGeometry(radius * 1.15, radius * 1.45, 32);
    const radarMat = new THREE.MeshBasicMaterial({
      color: 0xff4d4d,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
    });
    const radarRing = new THREE.Mesh(radarGeo, radarMat);
    radarRing.rotation.x = -Math.PI / 2;
    radarRing.position.y = 0.006;
    group.add(radarRing);

    const [sx, sy, sz] = spec.simPos;
    group.position.set(-sy, sz, sx);
    if (spec.simRotYaw) {
      group.rotation.y = -spec.simRotYaw;
    }

    group.userData = {
      ...spec,
      type: 'thermal_capsule',
      isThermal: true,
      thermalSignature: spec.thermalSignature ?? 0.95,
      lightRef: beaconLight,
      coreRef: core,
      radarRingRef: radarRing,
    };

    return group;
  }

  // =========================================================================
  // PARKUR VE SENARYO YÖNETİMİ (PRESETS)
  // =========================================================================

  /**
   * Zone 1 (0.45m -> 1.43m) için 3 katmanlı gerçekçi USAR enkaz & denge parkuru üretir:
   *  - Katman 1: Birbirine geçmiş yoğun taban kaya kümeleri (~66 büyük çakıl, Ø 4–6.4 cm)
   *  - Katman 2: Sağ/sol asimetrik sırtlar oluşturan 2. kat yığılmış kayalar (28 kaya, tepe 4.2–5.2 cm)
   *  - Katman 3: Çift eksende eğimli (roll/pitch 9°–16°) 12 tuğla + çapraz üst üste tuğla + 3 demirli beton enkaz bloğu
   */
  private buildGravelBed(): UsarAssetDefinition[] {
    const out: UsarAssetDefinition[] = [];
    const roundMm = (v: number) => Number(v.toFixed(3));
    const prng = (seed: number) => {
      let x = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b) >>> 0;
      x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
      return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
    };

    // --- KATMAN 1: Birbirine kenetli 66 büyük taban çakılı (11 X-sırası × 6 Y-hattı) ---
    const cols = 11;
    const rows = 6;
    let idx = 0;
    for (let ix = 0; ix < cols; ix++) {
      const edgeRamp = ix === 0 || ix === cols - 1;
      for (let iy = 0; iy < rows; iy++) {
        idx++;
        const u1 = prng(idx * 17 + 3);
        const u2 = prng(idx * 31 + 7);
        const u3 = prng(idx * 53 + 11);
        const u4 = prng(idx * 79 + 19);
        const baseX = 0.48 + (ix / (cols - 1)) * 0.90;
        const baseY = -0.30 + (iy / (rows - 1)) * 0.60;
        const sx = roundMm(Math.max(0.45, Math.min(1.43, baseX + (u1 - 0.5) * 0.056)));
        const sy = roundMm(Math.max(-0.34, Math.min(0.34, baseY + (u2 - 0.5) * 0.068)));
        const r = roundMm(edgeRamp ? 0.015 + u3 * 0.008 : 0.020 + u3 * 0.012); // 20..32 mm yarıçap (4..6.4 cm çap)
        const embedFrac = edgeRamp ? 0.64 : 0.45;
        const sz = roundMm(-r * embedFrac);
        out.push({
          kind: 'pebble',
          name: `rubble_base_${idx}`,
          simPos: [sx, sy, sz],
          size: [r, r, roundMm(r * 2)],
          simRotYaw: Number((u4 * Math.PI * 2).toFixed(2)),
          collidable: true,
        });
      }
    }

    // --- KATMAN 2: Taban kümelerinin üstüne bindirilmiş 28 üst kaya (sağ/sol devrilme-denge sırtları) ---
    const ridges = [
      { cx: 0.72, cy: 0.14, rx: 0.16, ry: 0.16, count: 9, seedOff: 1000 },   // Sol bacakları yükselten tepe
      { cx: 0.96, cy: -0.15, rx: 0.16, ry: 0.16, count: 10, seedOff: 2000 }, // Sağ bacakları yükselten ters tepe
      { cx: 1.19, cy: 0.06, rx: 0.16, ry: 0.22, count: 9, seedOff: 3000 },   // Çapraz merkez kaya sırtı
    ];
    let topIdx = 0;
    for (const ridge of ridges) {
      for (let k = 0; k < ridge.count; k++) {
        topIdx++;
        const s = ridge.seedOff + k * 29;
        const u1 = prng(s + 1);
        const u2 = prng(s + 5);
        const u3 = prng(s + 9);
        const u4 = prng(s + 13);
        const sx = roundMm(ridge.cx + (u1 - 0.5) * ridge.rx);
        const sy = roundMm(ridge.cy + (u2 - 0.5) * ridge.ry);
        const r = roundMm(0.013 + u3 * 0.007); // 13..20 mm yarıçap
        // Tepe noktası sz + 2r <= 0.052 m (hem üst üste binmiş küme, hem tırmanılabilir zirve)
        const sz = roundMm(Math.min(0.051 - 2 * r, 0.012 + u4 * 0.011));
        out.push({
          kind: 'pebble',
          name: `rubble_top_${topIdx}`,
          simPos: [sx, sy, sz],
          size: [r, r, roundMm(r * 2)],
          simRotYaw: Number((u1 * Math.PI * 2).toFixed(2)),
          collidable: true,
        });
      }
    }

    // --- KATMAN 3: Taşların arasına ve üstüne eğimli oturtulmuş 12 Tuğla + 3 Donatılı Moloz Bloğu ---
    const mixedRubbleBlocks: UsarAssetDefinition[] = [
      // Tabana yakın taşların arasında çapraz/eğimli tuğlalar (9° - 15° roll/pitch)
      { kind: 'brick', name: 'rubble_brick_1', simPos: [0.58, 0.15, 0.005], size: [0.12, 0.075, 0.024], simRotYaw: 0.38, simRotRoll: 0.19, simRotPitch: -0.14, collidable: true },
      { kind: 'brick', name: 'rubble_brick_2', simPos: [0.64, -0.17, 0.006], size: [0.11, 0.070, 0.024], simRotYaw: -0.52, simRotRoll: -0.22, simRotPitch: 0.15, colorVariant: 'concrete', collidable: true },
      { kind: 'brick', name: 'rubble_brick_3', simPos: [0.76, -0.02, 0.008], size: [0.13, 0.080, 0.025], simRotYaw: 0.24, simRotRoll: 0.21, simRotPitch: 0.12, collidable: true },
      { kind: 'brick', name: 'rubble_brick_4', simPos: [0.85, 0.22, 0.007], size: [0.12, 0.075, 0.024], simRotYaw: -0.34, simRotRoll: -0.18, simRotPitch: -0.16, colorVariant: 'concrete', collidable: true },
      { kind: 'brick', name: 'rubble_brick_5', simPos: [0.92, -0.20, 0.006], size: [0.12, 0.075, 0.024], simRotYaw: 0.62, simRotRoll: 0.16, simRotPitch: 0.19, collidable: true },
      { kind: 'brick', name: 'rubble_brick_6', simPos: [1.04, 0.16, 0.009], size: [0.13, 0.078, 0.024], simRotYaw: -0.45, simRotRoll: -0.23, simRotPitch: 0.14, colorVariant: 'concrete', collidable: true },
      { kind: 'brick', name: 'rubble_brick_7', simPos: [1.10, -0.06, 0.007], size: [0.12, 0.075, 0.025], simRotYaw: 0.18, simRotRoll: 0.17, simRotPitch: -0.18, collidable: true },
      { kind: 'brick', name: 'rubble_brick_8', simPos: [1.22, -0.21, 0.005], size: [0.11, 0.070, 0.023], simRotYaw: -0.64, simRotRoll: -0.18, simRotPitch: 0.13, colorVariant: 'concrete', collidable: true },
      { kind: 'brick', name: 'rubble_brick_9', simPos: [1.28, 0.14, 0.006], size: [0.12, 0.074, 0.024], simRotYaw: 0.44, simRotRoll: 0.16, simRotPitch: -0.15, collidable: true },
      { kind: 'brick', name: 'rubble_brick_10', simPos: [1.34, -0.03, 0.003], size: [0.11, 0.072, 0.020], simRotYaw: -0.26, simRotRoll: -0.14, simRotPitch: 0.11, colorVariant: 'concrete', collidable: true },

      // Çarpraz ÜST ÜSTE YIĞILMIŞ 2 adet ikinci kat tuğla (ayak basıldığında rampa & basamak sürprizi)
      { kind: 'brick', name: 'rubble_brick_stack_1', simPos: [0.77, 0.01, 0.022], size: [0.12, 0.072, 0.020], simRotYaw: -0.78, simRotRoll: -0.18, simRotPitch: 0.16, collidable: true },
      { kind: 'brick', name: 'rubble_brick_stack_2', simPos: [1.11, -0.04, 0.022], size: [0.12, 0.072, 0.020], simRotYaw: 0.92, simRotRoll: 0.19, simRotPitch: -0.15, colorVariant: 'concrete', collidable: true },

      // Donatı demirli 3 adet eğik beton enkaz plakası (rubble_block)
      { kind: 'rubble_block', name: 'zone1_slab_1', simPos: [0.68, -0.04, 0.008], size: [0.15, 0.12, 0.022], simRotYaw: 0.30, simRotRoll: 0.18, simRotPitch: -0.14, collidable: true },
      { kind: 'rubble_block', name: 'zone1_slab_2', simPos: [0.98, 0.08, 0.010], size: [0.16, 0.12, 0.024], simRotYaw: -0.42, simRotRoll: -0.20, simRotPitch: 0.15, collidable: true },
      { kind: 'rubble_block', name: 'zone1_slab_3', simPos: [1.24, 0.02, 0.008], size: [0.15, 0.11, 0.022], simRotYaw: 0.48, simRotRoll: 0.17, simRotPitch: 0.16, collidable: true },
    ];

    out.push(...mixedRubbleBlocks);
    return out;
  }

  /**
   * Tüm diğer parkurlarda yeniden kullanılabilir 2 katmanlı yoğun çakıl / moloz kümesi üreteci.
   * Taban taşlar baseZ yüzeyine gömülüdür, 2. kat taşlar üstlerine binerek asimetrik denge kabartısı oluşturur.
   */
  private buildRubblePatch(opts: {
    prefix: string;
    xMin: number;
    xMax: number;
    yMin: number;
    yMax: number;
    cols: number;
    rows: number;
    topCount: number;
    baseZ?: number;
    rMin?: number;
    rMax?: number;
    maxRelief?: number;
    seed: number;
  }): UsarAssetDefinition[] {
    const out: UsarAssetDefinition[] = [];
    const roundMm = (v: number) => Number(v.toFixed(3));
    const prng = (s: number) => {
      let x = Math.imul(s ^ 0x9e3779b9, 0x85ebca6b) >>> 0;
      x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
      return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
    };

    const baseZ = opts.baseZ ?? 0.0;
    const rMin = opts.rMin ?? 0.015;
    const rMax = opts.rMax ?? 0.026;
    const maxRelief = opts.maxRelief ?? 0.044;
    const spanX = Math.max(0.04, opts.xMax - opts.xMin);
    const spanY = Math.max(0.04, opts.yMax - opts.yMin);
    const jX = spanX / Math.max(2, opts.cols) * 0.45;
    const jY = spanY / Math.max(2, opts.rows) * 0.45;

    let idx = 0;
    for (let ix = 0; ix < opts.cols; ix++) {
      for (let iy = 0; iy < opts.rows; iy++) {
        idx++;
        const s = opts.seed + idx * 19;
        const bx = opts.cols === 1 ? (opts.xMin + opts.xMax) * 0.5 : opts.xMin + (ix / (opts.cols - 1)) * spanX;
        const by = opts.rows === 1 ? (opts.yMin + opts.yMax) * 0.5 : opts.yMin + (iy / (opts.rows - 1)) * spanY;
        const sx = roundMm(Math.max(opts.xMin, Math.min(opts.xMax, bx + (prng(s + 1) - 0.5) * jX)));
        const sy = roundMm(Math.max(opts.yMin, Math.min(opts.yMax, by + (prng(s + 3) - 0.5) * jY)));
        const r = roundMm(rMin + prng(s + 5) * (rMax - rMin));
        const sz = roundMm(baseZ > 0.005 ? baseZ + 0.001 : baseZ - r * 0.52);
        out.push({
          kind: 'pebble',
          name: `${opts.prefix}_b${idx}`,
          simPos: [sx, sy, sz],
          size: [r, r, roundMm(r * 2)],
          simRotYaw: Number((prng(s + 7) * Math.PI * 2).toFixed(2)),
          collidable: true,
        });
      }
    }

    const innerMarginX = spanX * 0.12;
    const innerMarginY = spanY * 0.12;
    for (let k = 1; k <= opts.topCount; k++) {
      const s = opts.seed + 5000 + k * 37;
      const sx = roundMm(opts.xMin + innerMarginX + prng(s + 1) * Math.max(0.02, spanX - 2 * innerMarginX));
      const sy = roundMm(opts.yMin + innerMarginY + prng(s + 3) * Math.max(0.02, spanY - 2 * innerMarginY));
      const r = roundMm(rMin * 0.85 + prng(s + 5) * (rMax * 0.72 - rMin * 0.85));
      const minZ = baseZ + Math.max(0.004, rMin * 0.55);
      const maxTopZ = baseZ + maxRelief - 2 * r;
      const sz = roundMm(Math.min(maxTopZ, minZ + prng(s + 7) * Math.max(0.002, maxTopZ - minZ)));
      out.push({
        kind: 'pebble',
        name: `${opts.prefix}_t${k}`,
        simPos: [sx, sy, sz],
        size: [r, r, roundMm(r * 2)],
        simRotYaw: Number((prng(s + 9) * Math.PI * 2).toFixed(2)),
        collidable: true,
      });
    }

    return out;
  }

  /**
   * NIST ASTM E2804 Asimetrik Dama Tahtası Basamak Alanı (Staggered Stepfield Columns)
   */
  private buildStepfield(
    prefix: string,
    xStart: number,
    yCenter: number,
    cols: number,
    rows: number,
    baseZ: number = 0.0
  ): UsarAssetDefinition[] {
    const out: UsarAssetDefinition[] = [];
    const roundMm = (v: number) => Number(v.toFixed(3));
    const stepX = 0.145;
    const stepY = 0.175;
    const heights = [0.018, 0.044, 0.026, 0.056, 0.034, 0.050];

    for (let ix = 0; ix < cols; ix++) {
      for (let iy = 0; iy < rows; iy++) {
        const idx = ix * rows + iy;
        const cx = roundMm(xStart + ix * stepX);
        const cy = roundMm(yCenter + (iy - (rows - 1) / 2) * stepY);
        const hRaw = heights[(ix * 3 + iy * 5) % heights.length];
        // İlk kolon yumuşak tırmanış girişi (1.8 - 3.0 cm)
        const dz = roundMm(ix === 0 ? Math.min(0.028, hRaw) : hRaw);
        out.push({
          kind: 'concrete_slab',
          name: `${prefix}_sf_${idx}`,
          simPos: [cx, cy, baseZ],
          size: [0.140, 0.170, dz],
          collidable: true,
        });
      }
    }
    return out;
  }

  /**
   * NIST ASTM E2803 Karşılıklı Yanal Eğimli Çapraz Rampalar (±10° Side-Camber Crossing Ramps)
   */
  private buildCrossingRamps(
    prefix: string,
    xStart: number,
    pairs: number,
    baseZ: number = 0.0
  ): UsarAssetDefinition[] {
    const out: UsarAssetDefinition[] = [];
    const roundMm = (v: number) => Number(v.toFixed(3));
    const spacingX = 0.45;
    for (let p = 0; p < pairs; p++) {
      const sx = roundMm(xStart + p * spacingX);
      const sign = p % 2 === 0 ? 1 : -1;
      const roll = 0.175; // ~10.0° yan kamber eğimi
      // Sol rampa (y = +0.20)
      out.push({
        kind: 'concrete_slab',
        name: `${prefix}_ramp_${p}_l`,
        simPos: [sx, 0.20, roundMm(baseZ + 0.008)],
        size: [0.40, 0.36, 0.022],
        simRotRoll: sign * roll,
        simRotPitch: -0.05,
        collidable: true,
      });
      // Sağ zıt kamberli rampa (y = -0.20)
      out.push({
        kind: 'concrete_slab',
        name: `${prefix}_ramp_${p}_r`,
        simPos: [sx, -0.20, roundMm(baseZ + 0.008)],
        size: [0.40, 0.36, 0.022],
        simRotRoll: -sign * roll,
        simRotPitch: 0.05,
        collidable: true,
      });
    }
    return out;
  }

  private registerDefaultPresets(): void {
    // -----------------------------------------------------------------------
    // PRESET 0: 1:1 CAD HEXAPOD TAM PARKUR (3 Katmanlı Enkaz + Dinamik Tuğla + Menfez + Köprü)
    // -----------------------------------------------------------------------
    this.presets.set('mini_spider_gauntlet', {
      id: 'mini_spider_gauntlet',
      title: '1:1 CAD Hexapod Full USAR Course',
      badge: '1:1 CAD // GAUNTLET',
      description: 'Scaled for 1:1 CAD Hexapod (39.4cm normal / 31.7cm folded): 3-tier stacked rubble & loose shifting bricks, 40cm tunnel, stairs, and trench bridge.',
      recommendedSkill: 'walk',
      defaultRobotSpawn: [0.0, 0.0, 0.062],
      defaultTargetWaypoint: { x: 5.75, y: 0.0 },
      hasPit: true,
      pitConfig: { cx: 4.14, cy: 0.0, hx: 0.040, hy: 0.45, bottomZ: -0.06 },
      assets: [
        // ZONE 1: 3 Katmanlı Yoğun Enkaz, Üst Üste Çakıl & Eğimli Tuğla + 3 Dinamik Kayan Tuğla (x: 0.45m -> 1.43m)
        ...this.buildGravelBed(),
        { kind: 'brick', name: 'zone1_dyn_brick_1', simPos: [0.66, 0.14, 0.052], size: [0.11, 0.068, 0.022], simRotYaw: 0.48, dynamic: true, massKg: 0.11, collidable: true },
        { kind: 'brick', name: 'zone1_dyn_brick_2', simPos: [0.98, -0.15, 0.054], size: [0.11, 0.068, 0.022], simRotYaw: -0.62, colorVariant: 'concrete', dynamic: true, massKg: 0.11, collidable: true },
        { kind: 'brick', name: 'zone1_dyn_brick_3', simPos: [1.26, 0.08, 0.054], size: [0.11, 0.068, 0.022], simRotYaw: 0.32, dynamic: true, massKg: 0.11, collidable: true },

        // ZONE 2: 40cm Squeeze Tunnel (x: 1.70m -> 2.70m)
        { kind: 'tunnel', name: 'mini_culvert', simPos: [2.20, 0.0, 0.0], size: [1.00, 0.40, 0.17], collidable: true },

        // ZONE 3: 1:1 CAD Stairs & Trench Bridge (25.6cm tread + 4mm temiz aralık, 84cm width)
        { kind: 'concrete_slab', name: 'stair_up_1', simPos: [3.08, 0.0, 0.0], size: [0.256, 0.84, 0.024], collidable: true },
        { kind: 'concrete_slab', name: 'stair_up_2', simPos: [3.34, 0.0, 0.0], size: [0.256, 0.84, 0.048], collidable: true },
        { kind: 'concrete_slab', name: 'stair_up_3', simPos: [3.60, 0.0, 0.0], size: [0.256, 0.84, 0.072], collidable: true },
        { kind: 'concrete_slab', name: 'platform_floor_1', simPos: [3.92, 0.0, 0.0], size: [0.356, 0.88, 0.096], collidable: true },
        { kind: 'concrete_slab', name: 'platform_floor_2', simPos: [4.36, 0.0, 0.0], size: [0.356, 0.88, 0.096], collidable: true },
        { kind: 'concrete_slab', name: 'stair_down_1', simPos: [4.68, 0.0, 0.0], size: [0.256, 0.84, 0.072], collidable: true },
        { kind: 'concrete_slab', name: 'stair_down_2', simPos: [4.94, 0.0, 0.0], size: [0.256, 0.84, 0.048], collidable: true },
        { kind: 'concrete_slab', name: 'stair_down_3', simPos: [5.20, 0.0, 0.0], size: [0.256, 0.84, 0.024], collidable: true },

        // ZONE 4: Termal Kurtarma Hedefi (x = 5.75m)
        { kind: 'thermal_capsule', name: 'master_survivor_beacon', simPos: [5.75, 0.0, 0.0], size: [0.10, 0.10, 0.22], thermalSignature: 1.0, collidable: true },
      ],
    });

    // -----------------------------------------------------------------------
    // PRESET 1: Narrow Corridor & S-Maze (Çift Eğilme Kirişi + S-Şikan + Menteşeli Tahterevalli + Menfez)
    // -----------------------------------------------------------------------
    this.presets.set('narrow_squeeze_maze', {
      id: 'narrow_squeeze_maze',
      title: 'Narrow Corridor & S-Maze',
      badge: 'TOF SQUEEZE // S1',
      description: 'Dual low steel beams (14.8 & 14.2 cm) over tilted floor slabs, 19 cm S-chicane with rubble, real 1-DOF hinged seesaw bridge, and 42 cm exit tunnel.',
      recommendedSkill: 'walk',
      defaultRobotSpawn: [0.0, 0.0, 0.062],
      defaultTargetWaypoint: { x: 5.45, y: 0.0 },
      hasPit: false,
      assets: [
        // 1. Dar Koridor (40cm iç genişlik) + çift alçak kiriş altında engebeli eğimli eşikler + 2 dinamik tuğla
        { kind: 'concrete_slab', name: 'maze_w1_l', simPos: [1.05, 0.24, 0.0], size: [0.95, 0.08, 0.22], collidable: true },
        { kind: 'concrete_slab', name: 'maze_w1_r', simPos: [1.05, -0.24, 0.0], size: [0.95, 0.08, 0.22], collidable: true },
        { kind: 'concrete_slab', name: 'maze_crouch_sill_1', simPos: [0.78, 0.05, 0.0], size: [0.11, 0.24, 0.016], simRotRoll: 0.10, collidable: true },
        { kind: 'concrete_slab', name: 'maze_crouch_sill_2', simPos: [1.26, -0.05, 0.0], size: [0.11, 0.24, 0.016], simRotRoll: -0.10, collidable: true },
        ...this.buildRubblePatch({ prefix: 'maze_cor1', xMin: 0.64, xMax: 1.44, yMin: -0.13, yMax: 0.13, cols: 4, rows: 2, topCount: 0, rMin: 0.011, rMax: 0.015, maxRelief: 0.018, seed: 1100 }),
        { kind: 'brick', name: 'maze_cor_dyn_1', simPos: [0.98, 0.06, 0.022], size: [0.10, 0.06, 0.016], simRotYaw: 0.35, dynamic: true, massKg: 0.09, collidable: true },
        { kind: 'brick', name: 'maze_cor_dyn_2', simPos: [1.38, -0.06, 0.022], size: [0.10, 0.06, 0.016], simRotYaw: -0.28, colorVariant: 'concrete', dynamic: true, massKg: 0.09, collidable: true },
        { kind: 'i_beam', name: 'low_beam_1', simPos: [0.85, 0.0, 0.148], size: [0.12, 0.396, 0.055], simRotYaw: 0.0, collidable: true },
        { kind: 'i_beam', name: 'low_beam_2', simPos: [1.32, 0.0, 0.142], size: [0.12, 0.396, 0.055], simRotYaw: 0.0, collidable: true },

        // 2. Dar S-Şikan (19cm düz boşluk, 40.7cm diyagonal aralık) + taş yığını
        { kind: 'concrete_slab', name: 'chicane_1', simPos: [1.84, 0.145, 0.0], size: [0.28, 0.10, 0.22], collidable: true },
        { kind: 'concrete_slab', name: 'chicane_2', simPos: [2.48, -0.145, 0.0], size: [0.28, 0.10, 0.22], collidable: true },
        ...this.buildRubblePatch({ prefix: 'maze_apex', xMin: 2.04, xMax: 2.30, yMin: -0.14, yMax: 0.14, cols: 3, rows: 3, topCount: 4, rMin: 0.014, rMax: 0.022, maxRelief: 0.038, seed: 1200 }),
        { kind: 'brick', name: 'maze_apex_brick_1', simPos: [2.08, -0.08, 0.008], size: [0.11, 0.068, 0.020], simRotYaw: 0.42, simRotRoll: 0.14, simRotPitch: -0.12, collidable: true },
        { kind: 'brick', name: 'maze_apex_brick_2', simPos: [2.26, 0.08, 0.008], size: [0.11, 0.068, 0.020], simRotYaw: -0.36, simRotRoll: -0.14, simRotPitch: 0.12, colorVariant: 'concrete', collidable: true },

        // 3. Gerçek 1-DOF Menteşeli Denge Tahterevallisi (x: 3.05m -> 3.69m boyunca öne/arkaya yatar)
        { kind: 'seesaw', name: 'maze_pitch_seesaw', simPos: [3.16, 0.0, 0.0], size: [0.64, 0.56, 0.056], hingeAxis: 'pitch', collidable: true },

        // 4. 42cm Alçak Menfez Tüneli & Çıkış Enkazı
        { kind: 'tunnel', name: 'squeeze_exit_tunnel', simPos: [4.18, 0.0, 0.0], size: [0.90, 0.42, 0.17], collidable: true },
        ...this.buildRubblePatch({ prefix: 'maze_tun', xMin: 3.88, xMax: 4.52, yMin: -0.13, yMax: 0.13, cols: 3, rows: 2, topCount: 0, rMin: 0.012, rMax: 0.017, maxRelief: 0.020, seed: 1300 }),
        { kind: 'brick', name: 'maze_debris_1', simPos: [4.06, 0.06, 0.006], size: [0.11, 0.065, 0.016], simRotYaw: 0.28, simRotRoll: 0.10, collidable: true },
        { kind: 'brick', name: 'maze_debris_2', simPos: [4.38, -0.06, 0.006], size: [0.11, 0.065, 0.016], simRotYaw: -0.32, simRotPitch: 0.10, colorVariant: 'concrete', collidable: true },
        ...this.buildRubblePatch({ prefix: 'maze_exit', xMin: 4.92, xMax: 5.20, yMin: -0.22, yMax: 0.22, cols: 3, rows: 3, topCount: 4, rMin: 0.014, rMax: 0.022, maxRelief: 0.038, seed: 1400 }),
        { kind: 'rubble_block', name: 'maze_exit_slab', simPos: [5.04, -0.06, 0.010], size: [0.14, 0.11, 0.020], simRotYaw: -0.40, simRotRoll: -0.14, simRotPitch: 0.12, collidable: true },
        { kind: 'thermal_capsule', name: 'maze_survivor_beacon', simPos: [5.45, 0.0, 0.0], size: [0.10, 0.10, 0.22], thermalSignature: 0.98, collidable: true },
      ],
    });

    // -----------------------------------------------------------------------
    // PRESET 2: NIST Stepfield & Asymmetric Step Climb (24 Sütunlu Dama Tahtası + Kademeli Merdiven + Roll Köprüsü)
    // -----------------------------------------------------------------------
    this.presets.set('micro_rubble_climb', {
      id: 'micro_rubble_climb',
      title: 'NIST Stepfield & Asymmetric Climb',
      badge: 'NIST STEPFIELD // R2',
      description: 'NIST 24-column checkerboard stepfield, split-offset asymmetric stairs, 11cm collapsed masonry deck with shifting bricks, and real roll-wobble balance bridge.',
      recommendedSkill: 'walk',
      defaultRobotSpawn: [0.0, 0.0, 0.062],
      defaultTargetWaypoint: { x: 5.40, y: 0.0 },
      hasPit: false,
      assets: [
        // 1. NIST ASTM E2804 6x4 = 24 Sütunlu Asimetrik Dama Tahtası Basamak Alanı (x: 0.50 -> 1.24)
        ...this.buildStepfield('climb', 0.52, 0.0, 6, 4, 0.0),

        // 2. Bölünmüş Asimetrik Merdivenler (Sol & Sağ yarım basamaklar farklı yükseklikte + üst tuğlalar)
        { kind: 'concrete_slab', name: 'climb_step_1_l', simPos: [1.62, 0.22, 0.0], size: [0.28, 0.42, 0.026], collidable: true },
        { kind: 'concrete_slab', name: 'climb_step_1_r', simPos: [1.62, -0.22, 0.0], size: [0.28, 0.42, 0.036], collidable: true },
        { kind: 'concrete_slab', name: 'climb_step_2_l', simPos: [1.92, 0.22, 0.0], size: [0.28, 0.42, 0.064], collidable: true },
        { kind: 'concrete_slab', name: 'climb_step_2_r', simPos: [1.92, -0.22, 0.0], size: [0.28, 0.42, 0.056], collidable: true },
        { kind: 'concrete_slab', name: 'climb_step_3_l', simPos: [2.22, 0.22, 0.0], size: [0.28, 0.42, 0.086], collidable: true },
        { kind: 'concrete_slab', name: 'climb_step_3_r', simPos: [2.22, -0.22, 0.0], size: [0.28, 0.42, 0.094], collidable: true },

        // 3. Zirve Platformu (z = 11.0 cm) + üstüne yığılmış kayalar, eğik donatılı enkaz & düşebilir 2 dinamik tuğla
        { kind: 'concrete_slab', name: 'climb_plateau', simPos: [2.68, 0.0, 0.0], size: [0.64, 0.88, 0.110], collidable: true },
        ...this.buildRubblePatch({ prefix: 'plateau', xMin: 2.44, xMax: 2.92, yMin: -0.28, yMax: 0.28, baseZ: 0.110, cols: 4, rows: 3, topCount: 4, rMin: 0.011, rMax: 0.016, maxRelief: 0.030, seed: 2200 }),
        { kind: 'rubble_block', name: 'plateau_rubble', simPos: [2.66, 0.06, 0.110], size: [0.16, 0.13, 0.022], simRotYaw: 0.35, simRotRoll: 0.15, simRotPitch: -0.12, collidable: true },
        { kind: 'brick', name: 'plateau_dyn_brick_1', simPos: [2.56, -0.14, 0.114], size: [0.11, 0.068, 0.018], simRotYaw: -0.45, dynamic: true, massKg: 0.10, collidable: true },
        { kind: 'brick', name: 'plateau_dyn_brick_2', simPos: [2.82, 0.12, 0.114], size: [0.11, 0.068, 0.018], simRotYaw: 0.52, colorVariant: 'concrete', dynamic: true, massKg: 0.10, collidable: true },

        // 4. Kademeli İniş Merdivenleri -> Roll-Yalpalama Menteşeli Köprü -> Enkaz Finiş
        { kind: 'concrete_slab', name: 'descend_step_1_l', simPos: [3.14, 0.22, 0.0], size: [0.28, 0.42, 0.080], collidable: true },
        { kind: 'concrete_slab', name: 'descend_step_1_r', simPos: [3.14, -0.22, 0.0], size: [0.28, 0.42, 0.088], collidable: true },
        { kind: 'concrete_slab', name: 'descend_step_2', simPos: [3.44, 0.0, 0.0], size: [0.28, 0.84, 0.052], collidable: true },
        { kind: 'concrete_slab', name: 'descend_step_3', simPos: [3.74, 0.0, 0.0], size: [0.28, 0.84, 0.024], collidable: true },

        // Gerçek 1-DOF Yan-Yalpalama Menteşeli Denge Köprüsü (Roll Seesaw: ±9° sağa/sola yatar)
        { kind: 'seesaw', name: 'climb_roll_bridge', simPos: [4.26, 0.0, 0.0], size: [0.64, 0.56, 0.052], hingeAxis: 'roll', collidable: true },

        ...this.buildRubblePatch({ prefix: 'climb_end', xMin: 4.72, xMax: 5.10, yMin: -0.24, yMax: 0.24, cols: 4, rows: 3, topCount: 4, rMin: 0.014, rMax: 0.022, maxRelief: 0.038, seed: 2300 }),
        { kind: 'rubble_block', name: 'end_rubble_1', simPos: [4.90, -0.04, 0.007], size: [0.16, 0.13, 0.024], simRotYaw: -0.40, simRotRoll: -0.18, simRotPitch: 0.14, collidable: true },
        { kind: 'thermal_capsule', name: 'climb_survivor_beacon', simPos: [5.40, 0.0, 0.0], size: [0.10, 0.10, 0.22], thermalSignature: 1.0, collidable: true },
      ],
    });

    // -----------------------------------------------------------------------
    // PRESET 3: Flip & Recovery Arena (NIST Çapraz Rampalar + Dinamik Tuğla/Enkaz Çukuru + Menteşeli Tahterevalli)
    // -----------------------------------------------------------------------
    this.presets.set('inverted_recovery_arena', {
      id: 'inverted_recovery_arena',
      title: 'Devrilme, Çapraz Rampa & Enkaz Arenası',
      badge: 'RECOVERY // A3',
      description: 'NIST ±10° çapraz kamberli rampalar, 6 dinamik kayan tuğla çukuru, çapraz I-Beam ve 1-DOF menteşeli tahterevalli + [B] darbe topu.',
      recommendedSkill: 'walk',
      defaultRobotSpawn: [0.0, 0.0, 0.062],
      defaultTargetWaypoint: { x: 5.20, y: 0.0 },
      hasPit: false,
      assets: [
        // 1. NIST ASTM E2803 Zıt Kamberli ±10° Çapraz Denge Rampaları (x: 0.58 -> 1.66)
        ...this.buildCrossingRamps('rec', 0.66, 3, 0.0),

        // 2. Çelik I-Beam Kirişler Arası Dinamik Çöküntü Çukuru (6 kayan tuğla + kayalar)
        { kind: 'i_beam', name: 'arena_beam_1', simPos: [2.36, 0.42, 0.0], size: [0.96, 0.09, 0.09], simRotYaw: 0.18, collidable: true },
        { kind: 'i_beam', name: 'arena_beam_2', simPos: [2.46, -0.42, 0.0], size: [0.96, 0.09, 0.09], simRotYaw: -0.18, collidable: true },
        ...this.buildRubblePatch({ prefix: 'rec_mid', xMin: 2.02, xMax: 2.66, yMin: -0.14, yMax: 0.14, cols: 4, rows: 3, topCount: 5, rMin: 0.015, rMax: 0.022, maxRelief: 0.042, seed: 3200 }),
        { kind: 'brick', name: 'rec_dyn_brick_1', simPos: [2.02, -0.07, 0.046], size: [0.11, 0.068, 0.020], simRotYaw: 0.30, dynamic: true, massKg: 0.11, collidable: true },
        { kind: 'brick', name: 'rec_dyn_brick_2', simPos: [2.16,  0.07, 0.046], size: [0.11, 0.068, 0.020], simRotYaw: -0.35, colorVariant: 'concrete', dynamic: true, massKg: 0.11, collidable: true },
        { kind: 'brick', name: 'rec_dyn_brick_3', simPos: [2.30, -0.07, 0.046], size: [0.11, 0.068, 0.020], simRotYaw: 0.25, dynamic: true, massKg: 0.11, collidable: true },
        { kind: 'brick', name: 'rec_dyn_brick_4', simPos: [2.44,  0.07, 0.046], size: [0.11, 0.068, 0.020], simRotYaw: -0.32, colorVariant: 'concrete', dynamic: true, massKg: 0.11, collidable: true },
        { kind: 'brick', name: 'rec_dyn_brick_5', simPos: [2.58, -0.07, 0.046], size: [0.11, 0.068, 0.020], simRotYaw: 0.40, dynamic: true, massKg: 0.11, collidable: true },
        { kind: 'brick', name: 'rec_dyn_brick_6', simPos: [2.72,  0.07, 0.046], size: [0.11, 0.068, 0.020], simRotYaw: -0.18, colorVariant: 'concrete', dynamic: true, massKg: 0.11, collidable: true },

        // Üzerinden aşılacak çapraz alçak çelik I-Beam
        { kind: 'i_beam', name: 'arena_step_beam', simPos: [3.16, 0.0, 0.0], size: [0.68, 0.075, 0.036], simRotYaw: 0.28, collidable: true },

        // 3. Menteşeli Dinamik Pitch Tahterevallisi (x = 3.74) + Çıkış Enkaz Sırtı
        { kind: 'seesaw', name: 'arena_pitch_seesaw', simPos: [3.74, 0.0, 0.0], size: [0.64, 0.56, 0.056], hingeAxis: 'pitch', collidable: true },
        ...this.buildRubblePatch({ prefix: 'rec_end', xMin: 4.32, xMax: 4.86, yMin: -0.26, yMax: 0.26, cols: 4, rows: 4, topCount: 6, rMin: 0.015, rMax: 0.024, maxRelief: 0.044, seed: 3300 }),
        { kind: 'rubble_block', name: 'arena_end_slab', simPos: [4.58, 0.02, 0.008], size: [0.16, 0.12, 0.024], simRotYaw: -0.30, simRotRoll: 0.16, simRotPitch: 0.15, collidable: true },
        { kind: 'thermal_capsule', name: 'arena_survivor_signal', simPos: [5.20, 0.0, 0.0], size: [0.10, 0.10, 0.22], thermalSignature: 1.0, collidable: true },
      ],
    });

    // -----------------------------------------------------------------------
    // PRESET 4: Çıkışsız Kapalı Sığınak (3 Odalı Mühürlü Labirent + İç İki Basamak + Kiriş + Dinamik Tuğlalar)
    // -----------------------------------------------------------------------
    this.presets.set('zero_exit_labyrinth', {
      id: 'zero_exit_labyrinth',
      title: 'Çıkışsız Çok Odalı Sığınak',
      badge: 'NO-EXIT // L1',
      description: 'Genişletilmiş 3 odalı mühürlü sığınak: iç 2 kademeli beton güverte, alçak çelik tavan kirişi, 3 kör cep, dinamik tuğlalar ve yoğun enkaz.',
      recommendedSkill: 'walk',
      defaultRobotSpawn: [0.0, 0.0, 0.062],
      defaultTargetWaypoint: { x: 2.60, y: 0.0 },
      hasPit: false,
      assets: [
        // Dış mühürlü sığınak duvarları (x: -1.05..+1.75, y: -1.20..+1.20 — 2mm temiz köşe birleşimi)
        { kind: 'concrete_slab', name: 'zero_wall_west', simPos: [-1.05, 0.00, 0.0], size: [0.10, 2.50, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'zero_wall_east', simPos: [1.75, 0.00, 0.0], size: [0.10, 2.50, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'zero_wall_north', simPos: [0.35, 1.20, 0.0], size: [2.696, 0.10, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'zero_wall_south', simPos: [0.35, -1.20, 0.0], size: [2.696, 0.10, 0.30], collidable: true },

        // Merkez U-Çıkmaz Kafesi + kör yan duvarlar (tüm geçitler ≥ 47 cm, 0mm köşe çakışması)
        { kind: 'concrete_slab', name: 'zero_u_back', simPos: [0.55, 0.00, 0.0], size: [0.10, 1.10, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'zero_u_north', simPos: [0.23, 0.50, 0.0], size: [0.536, 0.10, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'zero_u_south', simPos: [0.23, -0.50, 0.0], size: [0.536, 0.10, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'zero_baffle_sw', simPos: [-0.36, -0.60, 0.0], size: [0.10, 1.096, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'zero_ne_alcove_w', simPos: [1.18, 0.72, 0.0], size: [0.10, 0.856, 0.30], collidable: true },

        // Kuzey devriye koridorunda alçak tavan çelik kirişi (y: +0.55..+1.15 -> 60 cm genişlik)
        { kind: 'i_beam', name: 'zero_north_beam', simPos: [0.32, 0.85, 0.152], size: [0.14, 0.596, 0.055], simRotYaw: 0.0, collidable: true },
        ...this.buildRubblePatch({ prefix: 'zero_nf', xMin: 0.14, xMax: 0.52, yMin: 0.72, yMax: 0.98, cols: 3, rows: 2, topCount: 0, rMin: 0.011, rMax: 0.015, maxRelief: 0.018, seed: 4100 }),

        // U-cebi içi enkaz + 2 dinamik kayan tuğla
        ...this.buildRubblePatch({ prefix: 'zero_u', xMin: 0.18, xMax: 0.44, yMin: -0.26, yMax: 0.26, cols: 3, rows: 3, topCount: 3, rMin: 0.013, rMax: 0.020, maxRelief: 0.036, seed: 4200 }),
        { kind: 'brick', name: 'zero_dyn_brick_1', simPos: [0.38, 0.15, 0.039], size: [0.11, 0.068, 0.018], simRotYaw: 0.42, dynamic: true, massKg: 0.10, collidable: true },
        { kind: 'brick', name: 'zero_dyn_brick_2', simPos: [0.38, -0.14, 0.039], size: [0.11, 0.068, 0.018], simRotYaw: -0.35, colorVariant: 'concrete', dynamic: true, massKg: 0.10, collidable: true },

        // Doğu odasında 2 kademeli iç sığınak basamağı & enkaz
        { kind: 'concrete_slab', name: 'zero_east_deck_1', simPos: [0.89, -0.15, 0.0], size: [0.34, 0.30, 0.024], collidable: true },
        { kind: 'concrete_slab', name: 'zero_east_deck_2', simPos: [0.89, -0.48, 0.0], size: [0.34, 0.32, 0.046], collidable: true },
        ...this.buildRubblePatch({ prefix: 'zero_east', xMin: 1.30, xMax: 1.58, yMin: -0.82, yMax: 0.18, cols: 3, rows: 5, topCount: 4, rMin: 0.013, rMax: 0.021, maxRelief: 0.036, seed: 4300 }),

        // Batı odası enkazı
        ...this.buildRubblePatch({ prefix: 'zero_west', xMin: -0.82, xMax: -0.52, yMin: -0.35, yMax: 0.25, cols: 2, rows: 3, topCount: 3, rMin: 0.013, rMax: 0.020, maxRelief: 0.034, seed: 4400 }),
        { kind: 'thermal_capsule', name: 'zero_target_outside', simPos: [2.60, 0.0, 0.0], size: [0.10, 0.10, 0.22], thermalSignature: 1.0, collidable: true },
      ],
    });

    // -----------------------------------------------------------------------
    // PRESET 5: Çift Tuzaklı 4 Aşamalı Afet Labirenti (U-Tuzak -> Kuzey Alçak Menfez -> Çapraz Rampa -> 2. Tuzak -> Güney Çıkış)
    // -----------------------------------------------------------------------
    this.presets.set('dead_end_u_maze', {
      id: 'dead_end_u_maze',
      title: 'Çift Tuzaklı 4 Aşamalı Afet Labirenti',
      badge: 'A* MAZE // L2',
      description: 'İlk U-çıkmazı aştıktan sonra kuzey alçak menfez tünelinden süzülüp ±10° çapraz rampaları ve 2. tuzak duvarını aşan tam A* afet kaçış labirenti.',
      recommendedSkill: 'walk',
      defaultRobotSpawn: [0.0, 0.0, 0.062],
      defaultTargetWaypoint: { x: 3.55, y: 0.0 },
      hasPit: false,
      assets: [
        // Dış labirent koridoru (x: -0.95..+3.80, y: -1.32..+1.32 — temiz köşe birleşimi)
        { kind: 'concrete_slab', name: 'u_wall_west', simPos: [-0.95, 0.00, 0.0], size: [0.10, 2.74, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'u_wall_north', simPos: [1.45, 1.32, 0.0], size: [4.696, 0.10, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'u_wall_south', simPos: [1.45, -1.32, 0.0], size: [4.696, 0.10, 0.30], collidable: true },

        // Aşama 1: Giriş U-çıkmaz kafesi + güney kanat mührü (y: -0.55..-1.27 kapalı)
        { kind: 'concrete_slab', name: 'u_pocket_back', simPos: [0.55, 0.00, 0.0], size: [0.10, 1.10, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'u_pocket_north', simPos: [0.23, 0.50, 0.0], size: [0.536, 0.10, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'u_pocket_south', simPos: [0.23, -0.50, 0.0], size: [0.536, 0.10, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'u_south_flank_seal', simPos: [0.55, -0.91, 0.0], size: [0.10, 0.716, 0.30], collidable: true },
        ...this.buildRubblePatch({ prefix: 'umaze_u', xMin: 0.20, xMax: 0.44, yMin: -0.28, yMax: 0.28, cols: 3, rows: 3, topCount: 3, rMin: 0.013, rMax: 0.020, maxRelief: 0.036, seed: 5100 }),
        { kind: 'brick', name: 'umaze_u_dyn_1', simPos: [0.38, 0.15, 0.042], size: [0.11, 0.068, 0.018], simRotYaw: 0.36, dynamic: true, massKg: 0.10, collidable: true },
        { kind: 'brick', name: 'umaze_u_dyn_2', simPos: [0.36, -0.14, 0.042], size: [0.11, 0.068, 0.018], simRotYaw: -0.44, colorVariant: 'concrete', dynamic: true, massKg: 0.10, collidable: true },

        // Aşama 2: Kuzey kaçış koridorunda GERÇEK Alçak Menfez Tüneli (y = +0.91, kanatsız temiz sığma)
        { kind: 'tunnel', name: 'u_north_culvert', simPos: [0.70, 0.91, 0.0], size: [0.84, 0.42, 0.168], wingLen: 0.0, collidable: true },
        ...this.buildRubblePatch({ prefix: 'umaze_nf', xMin: 0.38, xMax: 1.02, yMin: 0.78, yMax: 1.04, cols: 4, rows: 2, topCount: 0, rMin: 0.011, rMax: 0.015, maxRelief: 0.018, seed: 5200 }),

        // Aşama 3: Merkez Salon NIST ±10° Çapraz Kamberli Rampalar + İKİNCİ Doğu Tuzak Duvarı (x = 2.45)
        ...this.buildCrossingRamps('umaze', 1.54, 1, 0.0),
        { kind: 'concrete_slab', name: 'u_east_decoy_back', simPos: [2.45, 0.35, 0.0], size: [0.10, 1.84, 0.30], collidable: true },
        { kind: 'concrete_slab', name: 'u_east_decoy_south', simPos: [2.09, -0.52, 0.0], size: [0.616, 0.10, 0.30], collidable: true },
        ...this.buildRubblePatch({ prefix: 'umaze_hall', xMin: 0.90, xMax: 1.32, yMin: -0.56, yMax: 0.24, cols: 3, rows: 4, topCount: 4, rMin: 0.014, rMax: 0.022, maxRelief: 0.042, seed: 5300 }),

        // Aşama 4: Güney-Doğu Gizli Çıkış Eşiği (y: -0.57..-1.27, 70 cm açık kapı) & Enkaz Finiş
        { kind: 'concrete_slab', name: 'u_south_sill', simPos: [2.45, -0.92, 0.0], size: [0.16, 0.62, 0.026], collidable: true },
        { kind: 'brick', name: 'umaze_sill_brick_1', simPos: [2.45, -0.74, 0.026], size: [0.11, 0.070, 0.016], simRotYaw: 0.30, simRotRoll: 0.12, collidable: true },
        { kind: 'brick', name: 'umaze_sill_brick_2', simPos: [2.45, -1.10, 0.026], size: [0.11, 0.070, 0.016], simRotYaw: -0.28, simRotRoll: -0.12, colorVariant: 'concrete', collidable: true },
        ...this.buildRubblePatch({ prefix: 'umaze_fin', xMin: 2.74, xMax: 3.16, yMin: -0.36, yMax: 0.18, cols: 4, rows: 3, topCount: 4, rMin: 0.013, rMax: 0.021, maxRelief: 0.038, seed: 5400 }),
        { kind: 'thermal_capsule', name: 'u_maze_survivor', simPos: [3.55, 0.0, 0.0], size: [0.10, 0.10, 0.22], thermalSignature: 1.0, collidable: true },
      ],
    });

    // -----------------------------------------------------------------------
    // PRESET 6: Parkour Showcase (28cm Sub-Width Slit + 11.2cm Low Beams + 95mm Sheer Wall)
    // -----------------------------------------------------------------------
    this.presets.set('parkour_showcase', {
      id: 'parkour_showcase',
      title: 'Two-Brain Parkour & Extreme Squeeze Showcase',
      badge: 'PARKOUR // TEST',
      description: 'Sub-width 28 cm squeeze slit, 11.2 cm ultra-low dual overhang beams, and 95 mm sheer vertical wall mantle under +-2.94 Nm STS3215 torque limits.',
      recommendedSkill: 'walk',
      defaultRobotSpawn: [0.0, 0.0, 0.062],
      defaultTargetWaypoint: { x: 5.35, y: 0.0 },
      hasPit: false,
      assets: [
        // Zone 1: 28 cm Inner-Width Tight Slit (x: 0.75 -> 1.55)
        { kind: 'concrete_slab', name: 'pk_slit_l', simPos: [1.15, 0.18, 0.0], size: [0.80, 0.08, 0.22], collidable: true },
        { kind: 'concrete_slab', name: 'pk_slit_r', simPos: [1.15, -0.18, 0.0], size: [0.80, 0.08, 0.22], collidable: true },

        // Zone 2: 14.0 cm Low Overhang Dual I-Beams (x: 2.05 -> 2.65)
        { kind: 'i_beam', name: 'pk_low_beam_1', simPos: [2.20, 0.0, 0.140], size: [0.16, 0.80, 0.055], simRotYaw: 0.0, collidable: true },
        { kind: 'i_beam', name: 'pk_low_beam_2', simPos: [2.52, 0.0, 0.140], size: [0.16, 0.80, 0.055], simRotYaw: 0.0, collidable: true },

        // Zone 3: 95 mm Sheer Vertical Wall + Step-Down Descent (x: 3.20 -> 4.70)
        { kind: 'concrete_slab', name: 'pk_wall_95mm', simPos: [3.65, 0.0, 0.0], size: [0.90, 0.88, 0.095], collidable: true },
        { kind: 'concrete_slab', name: 'pk_down_1', simPos: [4.28, 0.0, 0.0], size: [0.28, 0.84, 0.055], collidable: true },
        { kind: 'concrete_slab', name: 'pk_down_2', simPos: [4.56, 0.0, 0.0], size: [0.28, 0.84, 0.025], collidable: true },
        { kind: 'thermal_capsule', name: 'pk_survivor_beacon', simPos: [5.35, 0.0, 0.0], size: [0.10, 0.10, 0.22], thermalSignature: 1.0, collidable: true },
      ],
    });

    // -----------------------------------------------------------------------
    // 7. RUBBLE MOUNTAIN SLOPE DESCENT: 24 cm Multi-Tier Enkaz İniş Parkuru
    // -----------------------------------------------------------------------
    this.presets.set('rubble_slope_descent', {
      id: 'rubble_slope_descent',
      title: 'Enkaz Dağ Yamacı İnişi (24cm Cascade)',
      badge: 'BAM v2 // DESCENT',
      description: '24 cm enkaz zirvesinden eğimli ve şaşırtmalı kayalık basamaklar üzerinden minimum darbeyle iniş.',
      recommendedSkill: 'walk',
      defaultRobotSpawn: [0.0, 0.0, 0.302],
      defaultTargetWaypoint: { x: 2.85, y: 0.0 },
      hasPit: false,
      assets: [
        // 24 cm Zirve Platformu (rubble_block -> yüksek sürtünme, temiz kademeler)
        { kind: 'rubble_block', name: 'desc_summit_24cm', simPos: [0.0, 0.0, 0.0], size: [0.90, 1.30, 0.240], collidable: true },
        // Basamak 2: 17.5 cm yan kamberli enkaz bloğu
        { kind: 'rubble_block', name: 'desc_tier2_175mm', simPos: [0.69, 0.0, 0.0], size: [0.44, 1.24, 0.175], simRotRoll: 0.05, collidable: true },
        // Basamak 3: Sol/Sağ şaşırtmalı 11.5 cm ve 9.8 cm kaya kademeleri (merkez boşluklu)
        { kind: 'rubble_block', name: 'desc_tier3_l', simPos: [1.15, 0.29, 0.0], size: [0.42, 0.54, 0.115], simRotRoll: -0.04, simRotPitch: 0.03, collidable: true },
        { kind: 'rubble_block', name: 'desc_tier3_r', simPos: [1.15, -0.29, 0.0], size: [0.42, 0.54, 0.098], simRotRoll: 0.04, simRotPitch: -0.02, collidable: true },
        // Basamak 4: 5.2 cm çıkış eşiği
        { kind: 'rubble_block', name: 'desc_tier4_52mm', simPos: [1.60, 0.0, 0.0], size: [0.42, 1.24, 0.052], simRotRoll: -0.04, collidable: true },
        // Taban enkaz taşları
        { kind: 'brick', name: 'desc_deb_1', simPos: [1.96, 0.14, 0.0], size: [0.14, 0.09, 0.026], simRotYaw: 0.25, collidable: true },
        { kind: 'brick', name: 'desc_deb_2', simPos: [2.14, -0.12, 0.0], size: [0.14, 0.09, 0.024], simRotYaw: -0.32, collidable: true },
        { kind: 'thermal_capsule', name: 'desc_survivor_beacon', simPos: [2.85, 0.0, 0.0], size: [0.10, 0.10, 0.22], thermalSignature: 1.0, collidable: true },
      ],
    });

    // Tüm harita presetlerindeki statik/dinamik tuğla, plaka ve çakıl iç içe geçmelerini otomatik sıfırla
    for (const preset of this.presets.values()) {
      preset.assets = this.resolvePresetOverlaps(preset.assets);
    }
  }

  /**
   * 3D rotated AABB & küre çarpışma denetimi ile tüm haritalardaki iç içe geçmeleri (<1.5mm) engeller.
   */
  private resolvePresetOverlaps(assets: UsarAssetDefinition[]): UsarAssetDefinition[] {
    interface BBox3 {
      minX: number; maxX: number;
      minY: number; maxY: number;
      minZ: number; maxZ: number;
      isSphere?: boolean; cx?: number; cy?: number; cz?: number; r?: number;
    }

    const matTmp = new THREE.Matrix4();
    const rotBoxHalf = (spec: UsarAssetDefinition, dx: number, dy: number, dz: number): [number, number, number] => {
      const { qMj, hasRot } = this.computeOrientationQuats(spec);
      if (!hasRot) return [dx * 0.5, dy * 0.5, dz * 0.5];
      matTmp.makeRotationFromQuaternion(qMj);
      const e = matTmp.elements;
      // Matrix4 elements column-major: col0=(e0,e1,e2), col1=(e4,e5,e6), col2=(e8,e9,e10)
      const hx = dx * 0.5, hy = dy * 0.5, hz = dz * 0.5;
      return [
        Math.abs(e[0]) * hx + Math.abs(e[4]) * hy + Math.abs(e[8]) * hz,
        Math.abs(e[1]) * hx + Math.abs(e[5]) * hy + Math.abs(e[9]) * hz,
        Math.abs(e[2]) * hx + Math.abs(e[6]) * hy + Math.abs(e[10]) * hz,
      ];
    };

    const getAssetBoxes = (spec: UsarAssetDefinition): BBox3[] => {
      if (spec.collidable === false || spec.kind === 'zone_marker' || spec.kind === 'thermal_capsule') return [];
      const [sx, sy, sz] = spec.simPos;
      if (spec.kind === 'pebble') {
        const r = spec.size?.[0] ?? 0.026;
        return [{ minX: sx - r, maxX: sx + r, minY: sy - r, maxY: sy + r, minZ: sz, maxZ: sz + 2 * r, isSphere: true, cx: sx, cy: sy, cz: sz + r, r }];
      }
      if (spec.kind === 'barrel') {
        const r = spec.size?.[0] ?? 0.22;
        const h = spec.size?.[2] ?? 0.75;
        return [{ minX: sx - r, maxX: sx + r, minY: sy - r, maxY: sy + r, minZ: sz, maxZ: sz + h }];
      }
      if (spec.kind === 'seesaw') {
        const dx = spec.size?.[0] ?? 0.64;
        const dy = spec.size?.[1] ?? 0.58;
        const pz = spec.size?.[2] ?? 0.056;
        return [{ minX: sx - dx / 2, maxX: sx + dx / 2, minY: sy - dy / 2, maxY: sy + dy / 2, minZ: sz, maxZ: sz + pz + 0.015 }];
      }
      if (spec.kind === 'tunnel') {
        const length = spec.size?.[0] ?? 1.40;
        const innerWidth = spec.size?.[1] ?? 1.55;
        const clearHeight = spec.size?.[2] ?? 0.24;
        const wallThick = 0.08;
        const roofThick = 0.05;
        const totalH = clearHeight + roofThick;
        const yL = sy + (innerWidth / 2 + wallThick / 2);
        const yR = sy - (innerWidth / 2 + wallThick / 2);
        const outBoxes: BBox3[] = [
          { minX: sx - length / 2, maxX: sx + length / 2, minY: yL - wallThick / 2, maxY: yL + wallThick / 2, minZ: sz, maxZ: sz + totalH },
          { minX: sx - length / 2, maxX: sx + length / 2, minY: yR - wallThick / 2, maxY: yR + wallThick / 2, minZ: sz, maxZ: sz + totalH },
          { minX: sx - length / 2, maxX: sx + length / 2, minY: sy - (innerWidth / 2 + wallThick), maxY: sy + (innerWidth / 2 + wallThick), minZ: sz + clearHeight, maxZ: sz + totalH },
        ];
        const wingLen = spec.wingLen ?? 0.24;
        if (wingLen > 0.005) {
          const wa = 0.5236;
          const dxW = (wingLen / 2) * Math.cos(wa);
          const dyW = (wingLen / 2) * Math.sin(wa);
          const wxExt = (wingLen / 2) * Math.cos(wa) + (wallThick / 2) * Math.sin(wa);
          const wyExt = (wingLen / 2) * Math.sin(wa) + (wallThick / 2) * Math.cos(wa);
          const xIn = sx - length / 2;
          const xOut = sx + length / 2;
          for (const [cxW, cyW] of [
            [xIn - dxW, yL + dyW], [xIn - dxW, yR - dyW],
            [xOut + dxW, yL + dyW], [xOut + dxW, yR - dyW],
          ]) {
            outBoxes.push({ minX: cxW - wxExt, maxX: cxW + wxExt, minY: cyW - wyExt, maxY: cyW + wyExt, minZ: sz, maxZ: sz + totalH });
          }
        }
        return outBoxes;
      }
      const dx = spec.size?.[0] ?? 0.25;
      const dy = spec.size?.[1] ?? 0.25;
      const dz = spec.size?.[2] ?? 0.40;
      const [hx, hy, hz] = rotBoxHalf(spec, dx, dy, dz);
      const cz = sz + dz * 0.5;
      return [{ minX: sx - hx, maxX: sx + hx, minY: sy - hy, maxY: sy + hy, minZ: cz - hz, maxZ: cz + hz }];
    };

    const boxesOverlap = (a: BBox3, b: BBox3, tol = 0.0015): boolean => {
      if (a.maxX - b.minX <= tol || b.maxX - a.minX <= tol) return false;
      if (a.maxY - b.minY <= tol || b.maxY - a.minY <= tol) return false;
      if (a.maxZ - b.minZ <= tol || b.maxZ - a.minZ <= tol) return false;
      if (a.isSphere && b.isSphere && a.r && b.r) {
        const d = Math.hypot((a.cx ?? 0) - (b.cx ?? 0), (a.cy ?? 0) - (b.cy ?? 0), (a.cz ?? 0) - (b.cz ?? 0));
        return d < (a.r + b.r - tol);
      }
      return true;
    };

    const maxOverlapZ = (cand: BBox3[], accepted: BBox3[]): number => {
      let maxZ = -1;
      for (const a of cand) {
        for (const b of accepted) {
          if (boxesOverlap(a, b, 0.0015)) {
            if (b.maxZ > maxZ) maxZ = b.maxZ;
          }
        }
      }
      return maxZ;
    };

    const overlapsAny = (cand: BBox3[], accepted: BBox3[]): boolean => {
      for (const a of cand) {
        for (const b of accepted) {
          if (boxesOverlap(a, b, 0.0015)) return true;
        }
      }
      return false;
    };

    const p1: UsarAssetDefinition[] = [];
    const p2: UsarAssetDefinition[] = [];
    const p3: UsarAssetDefinition[] = [];
    const p4: UsarAssetDefinition[] = [];
    for (const raw of assets) {
      const a: UsarAssetDefinition = {
        ...raw,
        simPos: [raw.simPos[0], raw.simPos[1], raw.simPos[2]],
        size: raw.size ? [raw.size[0], raw.size[1], raw.size[2]] : undefined,
      };
      if (a.kind === 'pebble' && !a.dynamic) p4.push(a);
      else if (a.dynamic) p3.push(a);
      else if (a.kind === 'brick' || a.kind === 'rubble_block') p2.push(a);
      else p1.push(a);
    }

    const out: UsarAssetDefinition[] = [];
    const acceptedBoxes: BBox3[] = [];
    const p1Boxes: BBox3[] = [];

    for (const s of p1) {
      out.push(s);
      const b = getAssetBoxes(s);
      acceptedBoxes.push(...b);
      p1Boxes.push(...b);
    }

    // Helper: lift Z so tilted bottom clears underlying surface
    const liftAbove = (s: UsarAssetDefinition, underMaxZ: number): void => {
      const b0 = getAssetBoxes(s);
      if (b0.length === 0) return;
      const neededLift = (underMaxZ + 0.002) - b0[0].minZ;
      if (neededLift > 0) {
        s.simPos[2] = Number((s.simPos[2] + neededLift).toFixed(3));
      }
    };

    // Priority 2: static bricks & rubble_blocks (destek plakaları üstüne oturt, yatay çakışmada kaydır/yükselt)
    const nudges: Array<[number, number]> = [
      [0, 0], [0.05, 0], [-0.05, 0], [0, 0.06], [0, -0.06],
      [0.06, 0.06], [0.06, -0.06], [-0.06, 0.06], [-0.06, -0.06],
      [0.09, 0], [-0.09, 0], [0, 0.10], [0, -0.10],
    ];
    for (const s of p2) {
      // İlk olarak yapısal zemin/basamak plakalarının üstüne tam oturt
      const p1Top = maxOverlapZ(getAssetBoxes(s), p1Boxes);
      if (p1Top >= 0) {
        liftAbove(s, p1Top);
      }
      if (!overlapsAny(getAssetBoxes(s), acceptedBoxes)) {
        out.push(s);
        acceptedBoxes.push(...getAssetBoxes(s));
        continue;
      }
      // İkinci kat istif veya yatay ayrıştırma
      const origX = s.simPos[0], origY = s.simPos[1], origZ = s.simPos[2];
      let placed = false;
      // İstif tuğlaları veya alçak tuğlalar üst üste oturabiliyorsa yükselt (toplam tepe <= base + 0.048 m)
      const ovZ = maxOverlapZ(getAssetBoxes(s), acceptedBoxes);
      if (ovZ >= 0 && ovZ + (s.size?.[2] ?? 0.02) <= Math.max(0.0, p1Top) + 0.048) {
        liftAbove(s, ovZ);
        if (!overlapsAny(getAssetBoxes(s), acceptedBoxes)) {
          placed = true;
        }
      }
      if (!placed) {
        s.simPos[2] = origZ;
        for (const [dx, dy] of nudges) {
          s.simPos[0] = Number((origX + dx).toFixed(3));
          s.simPos[1] = Number((origY + dy).toFixed(3));
          const under = maxOverlapZ(getAssetBoxes(s), p1Boxes);
          if (under >= 0) liftAbove(s, under);
          else s.simPos[2] = origZ;
          if (!overlapsAny(getAssetBoxes(s), acceptedBoxes)) {
            placed = true;
            break;
          }
        }
      }
      if (placed) {
        out.push(s);
        acceptedBoxes.push(...getAssetBoxes(s));
      }
    }

    // Priority 3: dynamic objects (her zaman alttaki tuğla/kayaların tam üstünde sıfır çakışmayla doğar)
    for (const s of p3) {
      for (let iter = 0; iter < 4; iter++) {
        const ov = maxOverlapZ(getAssetBoxes(s), acceptedBoxes);
        if (ov < 0) break;
        liftAbove(s, ov);
      }
      out.push(s);
      acceptedBoxes.push(...getAssetBoxes(s));
    }

    // Priority 4: static pebbles (yapı/tuğla/kendiyle >1.5mm çakışmayanları koru)
    for (const s of p4) {
      if (!overlapsAny(getAssetBoxes(s), acceptedBoxes)) {
        out.push(s);
        acceptedBoxes.push(...getAssetBoxes(s));
      }
    }

    return out;
  }

  // =========================================================================
  // KAMU API'Sİ (PUBLIC FACADE)
  // =========================================================================

  public getPresets(): UsarEnvironmentPreset[] {
    return Array.from(this.presets.values());
  }

  public getPreset(id: string): UsarEnvironmentPreset | undefined {
    return this.presets.get(id);
  }

  private disposeMaterialTextures(mat: THREE.Material): void {
    const m = mat as any;
    const texKeys = ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'aoMap', 'alphaMap'];
    for (const k of texKeys) {
      if (m[k] && typeof m[k].dispose === 'function') {
        m[k].dispose();
      }
    }
  }

  /**
   * Mevcut parkur geometrilerini ve paylaşılmayan materyalleri GPU belleğinden temizler.
   */
  private disposeGroupResources(group: THREE.Object3D): void {
    const sharedMats = new Set<THREE.Material>(this.materials.values());
    const sharedGeoms = new Set<THREE.BufferGeometry>();
    if (this.unitPebbleGeo) {
      sharedGeoms.add(this.unitPebbleGeo);
    }
    if (this.externalAssets.stoneVariations) {
      for (const s of this.externalAssets.stoneVariations) {
        s.traverse((c) => {
          const g = (c as THREE.Mesh).geometry;
          if (g) sharedGeoms.add(g);
        });
      }
    }

    const disposedGeoms = new Set<THREE.BufferGeometry>();
    const disposedMats = new Set<THREE.Material>();

    group.traverse((child) => {
      const renderObj = child as THREE.Mesh | THREE.Line | THREE.InstancedMesh;
      const geom = renderObj.geometry;
      if (geom && !sharedGeoms.has(geom) && !disposedGeoms.has(geom)) {
        disposedGeoms.add(geom);
        geom.dispose();
      }
      const mat = renderObj.material;
      if (Array.isArray(mat)) {
        for (const m of mat) {
          if (m && !sharedMats.has(m) && !disposedMats.has(m)) {
            disposedMats.add(m);
            this.disposeMaterialTextures(m);
            m.dispose();
          }
        }
      } else if (mat && !sharedMats.has(mat) && !disposedMats.has(mat)) {
        disposedMats.add(mat);
        this.disposeMaterialTextures(mat);
        mat.dispose();
      }
    });
  }

  private addInstancedStaticPebbles(
    staticPebbles: UsarAssetDefinition[],
    targetGroup: THREE.Group
  ): void {
    if (staticPebbles.length === 0) return;

    const stones = this.externalAssets.stoneVariations;
    const instMat = this.materials.get('pebble_stone_instanced') || this.materials.get('pebble_stone')!;
    const pebbleTones = [0x525f70, 0x677487, 0x424d5c];

    if (stones && stones.length > 0) {
      const buckets = new Map<number, UsarAssetDefinition[]>();
      for (const spec of staticPebbles) {
        const h = this.hashString(spec.name || 'pebble');
        const vIdx = h % stones.length;
        let list = buckets.get(vIdx);
        if (!list) {
          list = [];
          buckets.set(vIdx, list);
        }
        list.push(spec);
      }

      for (const [vIdx, items] of buckets) {
        const src = stones[vIdx];
        let srcMesh: THREE.Mesh | null = (src as THREE.Mesh).isMesh ? (src as THREE.Mesh) : null;
        if (!srcMesh) {
          src.traverse((c) => {
            if (!srcMesh && (c as THREE.Mesh).isMesh) srcMesh = c as THREE.Mesh;
          });
        }
        if (!srcMesh) continue;

        const nw = (src.userData?.nativeWidth as number) || 1.0;
        const nh = (src.userData?.nativeHeight as number) || 1.0;
        const inst = new THREE.InstancedMesh(srcMesh.geometry, instMat, items.length);
        inst.name = `instanced_pebbles_var_${vIdx}`;

        for (let idx = 0; idx < items.length; idx++) {
          const spec = items[idx];
          const r = spec.size?.[0] ?? 0.026;
          const h = this.hashString(spec.name || 'pebble');
          const jx = 0.90 + ((h >>> 4) % 27) / 100;
          const jz = 0.90 + ((h >>> 10) % 27) / 100;
          const scaleX = (2.10 * r * jx) / nw;
          const scaleZ = (2.10 * r * jz) / nw;
          const scaleY = (1.96 * r) / nh;
          const rotY = ((h % 360) * Math.PI) / 180;
          const [sx, sy, sz] = spec.simPos;
          const { qThree, hasRot } = this.computeOrientationQuats(spec);

          this.pebbleTmpPos.set(-sy, sz + r, sx);
          if (hasRot) this.pebbleTmpQuat.copy(qThree);
          else this.pebbleTmpQuat.identity();
          this.pebbleTmpScale.set(1, 1, 1);
          this.pebbleTmpGroupMat.compose(this.pebbleTmpPos, this.pebbleTmpQuat, this.pebbleTmpScale);

          this.pebbleTmpPos.set(0, -r, 0);
          this.pebbleTmpEuler.set(0, rotY, 0);
          this.pebbleTmpQuat.setFromEuler(this.pebbleTmpEuler);
          this.pebbleTmpScale.set(scaleX, scaleY, scaleZ);
          this.pebbleTmpLocalMat.compose(this.pebbleTmpPos, this.pebbleTmpQuat, this.pebbleTmpScale);

          this.pebbleTmpGroupMat.multiply(this.pebbleTmpLocalMat);
          inst.setMatrixAt(idx, this.pebbleTmpGroupMat);
          inst.setColorAt(idx, this.pebbleTmpColor.setHex(pebbleTones[h % 3]));
        }

        inst.instanceMatrix.needsUpdate = true;
        if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
        inst.castShadow = true;
        inst.receiveShadow = true;
        this.markNoRaycast(inst);
        targetGroup.add(inst);
      }
      return;
    }

    if (!this.unitPebbleGeo) {
      this.unitPebbleGeo = new THREE.DodecahedronGeometry(1.0, 1);
    }
    const inst = new THREE.InstancedMesh(this.unitPebbleGeo, instMat, staticPebbles.length);
    inst.name = 'instanced_pebbles_fallback';

    for (let idx = 0; idx < staticPebbles.length; idx++) {
      const spec = staticPebbles[idx];
      const r = spec.size?.[0] ?? 0.026;
      const h = this.hashString(spec.name || 'pebble');
      const [sx, sy, sz] = spec.simPos;
      const { qThree, hasRot } = this.computeOrientationQuats(spec);

      this.pebbleTmpPos.set(-sy, sz + r, sx);
      if (hasRot) this.pebbleTmpQuat.copy(qThree);
      else this.pebbleTmpQuat.identity();
      this.pebbleTmpScale.set(r, r, r);
      this.pebbleTmpGroupMat.compose(this.pebbleTmpPos, this.pebbleTmpQuat, this.pebbleTmpScale);

      inst.setMatrixAt(idx, this.pebbleTmpGroupMat);
      inst.setColorAt(idx, this.pebbleTmpColor.setHex(pebbleTones[h % 3]));
    }

    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    inst.castShadow = true;
    inst.receiveShadow = true;
    this.markNoRaycast(inst);
    targetGroup.add(inst);
  }

  /**
   * Seçilen Preset'i Three.js sahnesine ve fizik/ToF çarpışma listelerine enjekte eder.
   */
  public populateEnvironment(
    presetId: string,
    targetGroup: THREE.Group,
    sceneColliders: THREE.Object3D[],
    terrainCourse?: UsarTerrainCourse
  ): {
    targetPos: { x: number; y: number };
    thermalTargets: THREE.Object3D[];
    dynamicObjects: THREE.Object3D[];
  } {
    const preset = this.presets.get(presetId) || this.presets.get('mini_spider_gauntlet')!;

    // Mevcut GPU geometrilerini/materyallerini ve dinamik nesneleri temizle
    this.disposeGroupResources(targetGroup);
    while (targetGroup.children.length > 0) {
      const child = targetGroup.children[0];
      targetGroup.remove(child);
    }

    const thermalTargets: THREE.Object3D[] = [];
    const dynamicObjects: THREE.Object3D[] = [];
    const staticPebbles: UsarAssetDefinition[] = [];

    // Varlıkları Oluştur
    for (const spec of preset.assets) {
      if (spec.kind === 'pebble' && !spec.dynamic) {
        staticPebbles.push(spec);
        if (terrainCourse && spec.collidable !== false) {
          const [sx, sy, sz] = spec.simPos;
          const r = spec.size?.[0] ?? 0.026;
          const topZ = Math.max(0.005, sz + 2.0 * r);
          terrainCourse.addAABBManual?.(sx, sy, topZ, r * 0.72, r * 0.72);
        }
        continue;
      }

      if (spec.kind === 'seesaw') {
        const { standGroup, deckGroup } = this.createSeesawMeshes(spec);
        targetGroup.add(standGroup);
        targetGroup.add(deckGroup);
        dynamicObjects.push(deckGroup);
        if (spec.collidable !== false) {
          deckGroup.traverse((child) => {
            if ((child as THREE.Mesh).isMesh && !child.userData?.noRaycast) {
              sceneColliders.push(child);
            }
          });
          if (terrainCourse) {
            const [sx, sy, sz] = spec.simPos;
            const dx = spec.size?.[0] ?? 0.64;
            const dy = spec.size?.[1] ?? 0.58;
            const pivotZ = spec.size?.[2] ?? 0.056;
            // Üst güverte yüzeyi: pivotZ + deckThick/2 (0.009 m) — ToF ışınları güverte içinden geçmez
            terrainCourse.addAABBManual?.(sx, sy, sz + pivotZ + 0.009, dx / 2, dy / 2);
          }
        }
        continue;
      }

      let obj: THREE.Group | null = null;

      switch (spec.kind) {
        case 'barrel':
          obj = this.createBarrelMesh(spec);
          break;
        case 'i_beam':
          obj = this.createIBeamMesh(spec);
          break;
        case 'concrete_slab':
          obj = this.createConcreteSlabMesh(spec);
          break;
        case 'rubble_block':
          obj = this.createRubbleBlockMesh(spec);
          break;
        case 'brick':
          obj = this.createBrickMesh(spec);
          break;
        case 'pebble':
          obj = this.createPebbleMesh(spec);
          break;
        case 'thermal_capsule':
          obj = this.createThermalRescueCapsule(spec);
          thermalTargets.push(obj);
          break;
        case 'tunnel':
          obj = this.createTunnelMesh(spec);
          break;
        case 'zone_marker':
          obj = this.createZoneMarkerMesh(spec);
          break;
        default:
          break;
      }

      if (obj) {
        targetGroup.add(obj);

        if (spec.dynamic) {
          dynamicObjects.push(obj);
          continue; // Dinamik itilebilir/devrilebilir cisimler statik duvar/yükseklik listesine kilitlenmez
        }

        // 3D Sahne & ToF Raycaster Çarpışma Listesine Ekle (duvar/tünel/kiriş ve >=7.5cm basamak/bloklar ışın keser; alçak enkaz 2.5D gridde okunur)
        const thickZ = spec.size?.[2] ?? 0.04;
        const isLowFloorDebris =
          spec.kind === 'pebble' ||
          ((spec.kind === 'brick' || spec.kind === 'rubble_block' || spec.kind === 'concrete_slab') && thickZ < 0.075);
        if (spec.collidable !== false && spec.kind !== 'thermal_capsule' && !isLowFloorDebris) {
          obj.traverse((child) => {
            if ((child as THREE.Mesh).isMesh && !child.userData?.noRaycast) {
              sceneColliders.push(child);
            }
          });
        }

        // 2.5D ToF Algı Gridine (UsarTerrainCourse) Fiziksel Kutu Olarak Kaydet
        if (terrainCourse && spec.collidable !== false) {
          if (spec.kind === 'tunnel') {
            const [sx, sy, sz] = spec.simPos;
            const length = spec.size?.[0] ?? 1.40;
            const innerWidth = spec.size?.[1] ?? 1.55;
            const clearHeight = spec.size?.[2] ?? 0.24;
            const wallThick = 0.08;
            const roofThick = 0.05;
            const topZ = sz + clearHeight + roofThick;

            const yLeft = sy + (innerWidth / 2 + wallThick / 2);
            const yRight = sy - (innerWidth / 2 + wallThick / 2);

            // Tünelin İÇ KORİDORU DÜZ ZEMİNDİR (z = 0.0). Yan duvarlar + giriş/çıkış huni kanatları kaydedilir!
            terrainCourse.addAABBManual?.(sx, yLeft, topZ, length / 2, wallThick / 2);
            terrainCourse.addAABBManual?.(sx, yRight, topZ, length / 2, wallThick / 2);

            const wingLen = spec.wingLen ?? 0.24;
            if (wingLen > 0.005) {
              const wingAngleRad = 0.5236;
              const dxWing = (wingLen / 2) * Math.cos(wingAngleRad);
              const dyWing = (wingLen / 2) * Math.sin(wingAngleRad);
              const xIn = sx - length / 2;
              const xOut = sx + length / 2;
              terrainCourse.addOBBManual?.(xIn - dxWing, yLeft + dyWing, topZ, wingLen / 2, wallThick / 2, -wingAngleRad);
              terrainCourse.addOBBManual?.(xIn - dxWing, yRight - dyWing, topZ, wingLen / 2, wallThick / 2, wingAngleRad);
              terrainCourse.addOBBManual?.(xOut + dxWing, yLeft + dyWing, topZ, wingLen / 2, wallThick / 2, wingAngleRad);
              terrainCourse.addOBBManual?.(xOut + dxWing, yRight - dyWing, topZ, wingLen / 2, wallThick / 2, -wingAngleRad);
            }
          } else if (spec.kind === 'zone_marker' || spec.kind === 'thermal_capsule') {
            // Zone marker ve thermal_capsule hedef göstergesidir, fiziksel engel değildir
          } else if (spec.kind === 'pebble') {
            const [sx, sy, sz] = spec.simPos;
            const r = spec.size?.[0] ?? 0.026;
            const topZ = Math.max(0.005, sz + 2.0 * r);
            terrainCourse.addAABBManual?.(sx, sy, topZ, r * 0.72, r * 0.72);
          } else {
            const [sx, sy, sz] = spec.simPos;
            const dx = spec.size?.[0] ?? 0.25;
            const dy = spec.size?.[1] ?? 0.25;
            const dz = spec.size?.[2] ?? 0.40;
            const hx = dx / 2;
            const hy = dy / 2;
            const roll = spec.simRotRoll ?? 0;
            const pitch = spec.simRotPitch ?? 0;
            const topZ = (Math.abs(roll) > 1e-4 || Math.abs(pitch) > 1e-4)
              ? Math.max(0.005, sz + dz / 2 + 0.5 * (dx * Math.abs(Math.sin(pitch)) + dy * Math.abs(Math.sin(roll)) + dz * Math.cos(roll) * Math.cos(pitch)))
              : sz + dz;

            // Üstten geçen yüksek çelik tavan kirişleri (i_beam, sz >= 0.09) üst kiriş altından geçilir; yan dikmeler & ayaklar 2.5D gride eklenir
            if (spec.kind === 'i_beam' && sz >= 0.09) {
              const stH = sz + dz / 2;
              const colHx = (dx * 0.72) / 2;
              const padHx = (dx * 0.90) / 2;
              const yaw = spec.simRotYaw ?? 0;
              for (const side of [-1, 1]) {
                const yCol = sy + side * (dy / 2 - 0.014);
                if (Math.abs(yaw) > 0.05) {
                  terrainCourse.addOBBManual?.(sx, yCol, stH, colHx, 0.013, yaw);
                  terrainCourse.addOBBManual?.(sx, yCol, 0.014, padHx, 0.028, yaw);
                } else {
                  terrainCourse.addAABBManual?.(sx, yCol, stH, colHx, 0.013);
                  terrainCourse.addAABBManual?.(sx, yCol, 0.014, padHx, 0.028);
                }
              }
            } else if (spec.simRotYaw && Math.abs(spec.simRotYaw) > 0.05) {
              terrainCourse.addOBBManual?.(sx, sy, topZ, hx, hy, spec.simRotYaw);
            } else {
              terrainCourse.addAABBManual?.(sx, sy, topZ, hx, hy);
            }
          }
        }
      }
    }

    // Statik çakıl/moloz taşlarını InstancedMesh ile tek çizim çağrılarına indirge
    this.addInstancedStaticPebbles(staticPebbles, targetGroup);

    // Hendek / Köprü Boşluğu İçin Endüstriyel Çelik Izgara & Güvenlik Çerçevesi (Salt Görsel)
    if (preset.hasPit && preset.pitConfig) {
      const pit = preset.pitConfig;
      const trenchGroup = new THREE.Group();
      trenchGroup.name = 'usar_trench_visual';

      const pitWidthX = pit.hy * 2;
      const pitDepthZ = pit.hx * 2;
      const darkVoidMat = this.materials.get('trench_void')!;
      const darkVoid = new THREE.Mesh(
        new THREE.BoxGeometry(pitWidthX, 0.004, pitDepthZ),
        darkVoidMat
      );
      darkVoid.position.y = 0.002;
      trenchGroup.add(darkVoid);

      const darkSteel = this.materials.get('steel_dark')!;
      const numBars = 7;
      const barGeo = new THREE.BoxGeometry(0.012, 0.008, pitDepthZ + 0.006);
      for (let i = 0; i < numBars; i++) {
        const frac = i / (numBars - 1) - 0.5;
        const bar = new THREE.Mesh(barGeo, darkSteel);
        bar.position.set(frac * (pitWidthX - 0.08), 0.012, 0);
        trenchGroup.add(bar);
      }

      const chevMat = this.materials.get('hazard_chevron')!;
      const curbGeo = new THREE.BoxGeometry(0.036, 0.096, pitDepthZ);
      for (const side of [-1, 1]) {
        const curb = new THREE.Mesh(curbGeo, chevMat);
        curb.position.set(side * (pit.hy + 0.018), 0.048, 0);
        curb.castShadow = true;
        trenchGroup.add(curb);
      }

      trenchGroup.position.set(-pit.cy, 0, pit.cx);
      this.markNoRaycast(trenchGroup);
      targetGroup.add(trenchGroup);
    }

    targetGroup.updateMatrixWorld(true);

    return {
      targetPos: preset.defaultTargetWaypoint,
      thermalTargets,
      dynamicObjects,
    };
  }

  /**
   * Seçilen USAR preset'indeki tüm engelleri otomatik olarak MuJoCo statik XML geom'larına dönüştürür.
   * Model XML dosyasını kirletmeden çalışma anında (procedural runtime) enjekte edilmesini sağlar.
   */
  public generateMujocoGeomsXml(presetId: string): string {
    const preset = this.presets.get(presetId) || this.presets.get('mini_spider_gauntlet');
    if (!preset) return '';

    const lines: string[] = [
      `    <!-- [Procedural Environment: ${preset.title}] Otomatik Üretilen Katı Fiziksel Sınırlar -->`,
    ];

    for (const spec of preset.assets) {
      if (spec.collidable === false) continue;

      const [sx, sy, sz] = spec.simPos;
      const { qMj, hasRot } = this.computeOrientationQuats(spec);
      const eulerAttr = hasRot
        ? `quat="${qMj.w.toFixed(5)} ${qMj.x.toFixed(5)} ${qMj.y.toFixed(5)} ${qMj.z.toFixed(5)}"`
        : '';

      switch (spec.kind) {
        case 'barrel': {
          const r = spec.size?.[0] ?? 0.22;
          const h = spec.size?.[2] ?? 0.75;
          if (spec.dynamic) {
            const mass = (spec.massKg ?? 0.24).toFixed(3);
            lines.push(
              `    <body name="dyn_${spec.name}" pos="${sx} ${sy} ${(sz + h / 2).toFixed(3)}" ${eulerAttr}>`,
              `      <freejoint name="fj_${spec.name}"/>`,
              `      <geom name="g_${spec.name}" type="cylinder" size="${r} ${(h / 2).toFixed(3)}" mass="${mass}" rgba="0.95 0.75 0.10 1" contype="1" conaffinity="1" friction="1.1 0.01 0.001" solref="0.006 1.0" solimp="0.95 0.99 0.001"/>`,
              `    </body>`
            );
          } else {
            lines.push(
              `    <geom name="g_${spec.name}" type="cylinder" pos="${sx} ${sy} ${(sz + h / 2).toFixed(3)}" size="${r} ${(h / 2).toFixed(3)}" ${eulerAttr} rgba="0.95 0.75 0.10 1" contype="1" conaffinity="1" friction="1.2 0.01 0.001"/>`
            );
          }
          break;
        }
        case 'seesaw': {
          const dx = spec.size?.[0] ?? 0.64;
          const dy = spec.size?.[1] ?? 0.58;
          const pivotZ = spec.size?.[2] ?? 0.056;
          const isRoll = spec.hingeAxis === 'roll';
          const axisStr = isRoll ? '1 0 0' : '0 1 0';
          const rangeStr = isRoll ? '-0.15 0.15' : '-0.11 0.11';
          const stiff = isRoll ? '1.8' : '1.45';
          const damp = isRoll ? '0.55' : '0.65';
          const pedH = Math.max(0.014, pivotZ - 0.014);
          const pedHx = isRoll ? dx * 0.46 : dx * 0.28;
          const pedHy = isRoll ? 0.016 : dy * 0.45;
          lines.push(
            `    <geom name="g_${spec.name}_base" type="box" pos="${sx.toFixed(3)} ${sy.toFixed(3)} ${(sz + pedH / 2 + 0.004).toFixed(3)}" size="${pedHx.toFixed(3)} ${pedHy.toFixed(3)} ${(pedH / 2).toFixed(3)}" rgba="0.15 0.18 0.22 1" contype="1" conaffinity="1" friction="1.0 0.01 0.001"/>`,
            `    <body name="dyn_${spec.name}" pos="${sx.toFixed(3)} ${sy.toFixed(3)} ${(sz + pivotZ).toFixed(3)}">`,
            `      <joint name="j_${spec.name}" type="hinge" axis="${axisStr}" range="${rangeStr}" limited="true" stiffness="${stiff}" damping="${damp}"/>`,
            `      <geom name="g_${spec.name}_deck" type="box" size="${(dx / 2).toFixed(3)} ${(dy / 2).toFixed(3)} 0.009" mass="0.85" rgba="0.22 0.28 0.36 1" contype="1" conaffinity="1" friction="1.5 0.01 0.001" solref="0.006 1.0" solimp="0.95 0.99 0.001"/>`,
            `    </body>`
          );
          break;
        }
        case 'i_beam': {
          const dx = spec.size?.[0] ?? 2.2;
          const dy = spec.size?.[1] ?? 0.18;
          const dz = spec.size?.[2] ?? 0.22;
          lines.push(
            `    <geom name="g_${spec.name}" type="box" pos="${sx} ${sy} ${(sz + dz / 2).toFixed(3)}" size="${(dx / 2).toFixed(3)} ${(dy / 2).toFixed(3)} ${(dz / 2).toFixed(3)}" ${eulerAttr} rgba="0.35 0.40 0.45 1" contype="1" conaffinity="1" friction="1.3 0.01 0.001"/>`
          );
          if (sz >= 0.09) {
            const stanchionH = sz + dz / 2;
            const colHz = stanchionH / 2;
            const colHx = (dx * 0.72) / 2;
            const padHx = (dx * 0.90) / 2;
            const yaw = spec.simRotYaw ?? 0;
            const cosY = Math.cos(yaw);
            const sinY = Math.sin(yaw);
            for (const side of [-1, 1]) {
              const localY = side * (dy / 2 - 0.014);
              const colX = sx - localY * sinY;
              const colY = sy + localY * cosY;
              const tag = side > 0 ? 'l' : 'r';
              lines.push(
                `    <geom name="g_${spec.name}_col_${tag}" type="box" pos="${colX.toFixed(3)} ${colY.toFixed(3)} ${colHz.toFixed(3)}" size="${colHx.toFixed(3)} 0.013 ${colHz.toFixed(3)}" ${eulerAttr} rgba="0.15 0.17 0.20 1" contype="1" conaffinity="1" friction="0.8 0.01 0.001"/>`,
                `    <geom name="g_${spec.name}_pad_${tag}" type="box" pos="${colX.toFixed(3)} ${colY.toFixed(3)} 0.007" size="${padHx.toFixed(3)} 0.028 0.007" ${eulerAttr} rgba="0.15 0.17 0.20 1" contype="1" conaffinity="1" friction="1.2 0.01 0.001"/>`
              );
            }
          }
          break;
        }
        case 'concrete_slab': {
          const dx = spec.size?.[0] ?? 0.60;
          const dy = spec.size?.[1] ?? 1.80;
          const dz = spec.size?.[2] ?? 0.08;
          const slabFriction = dz >= 0.18 ? '0.04 0.002 0.0002' : '1.4 0.01 0.001';
          lines.push(
            `    <geom name="g_${spec.name}" type="box" pos="${sx} ${sy} ${(sz + dz / 2).toFixed(3)}" size="${(dx / 2).toFixed(3)} ${(dy / 2).toFixed(3)} ${(dz / 2).toFixed(3)}" ${eulerAttr} rgba="0.45 0.45 0.48 1" contype="1" conaffinity="1" friction="${slabFriction}"/>`
          );
          break;
        }
        case 'rubble_block': {
          const dx = spec.size?.[0] ?? 0.24;
          const dy = spec.size?.[1] ?? 0.24;
          const dz = spec.size?.[2] ?? 0.08;
          if (spec.dynamic) {
            const mass = (spec.massKg ?? 0.22).toFixed(3);
            lines.push(
              `    <body name="dyn_${spec.name}" pos="${sx} ${sy} ${(sz + dz / 2).toFixed(3)}" ${eulerAttr}>`,
              `      <freejoint name="fj_${spec.name}"/>`,
              `      <geom name="g_${spec.name}" type="box" size="${(dx / 2).toFixed(3)} ${(dy / 2).toFixed(3)} ${(dz / 2).toFixed(3)}" mass="${mass}" rgba="0.55 0.52 0.48 1" contype="1" conaffinity="1" friction="1.4 0.01 0.001" solref="0.006 1.0" solimp="0.95 0.99 0.001"/>`,
              `    </body>`
            );
          } else {
            lines.push(
              `    <geom name="g_${spec.name}" type="box" pos="${sx} ${sy} ${(sz + dz / 2).toFixed(3)}" size="${(dx / 2).toFixed(3)} ${(dy / 2).toFixed(3)} ${(dz / 2).toFixed(3)}" ${eulerAttr} rgba="0.55 0.52 0.48 1" contype="1" conaffinity="1" friction="1.4 0.01 0.001"/>`
            );
          }
          break;
        }
        case 'brick': {
          const dx = spec.size?.[0] ?? 0.16;
          const dy = spec.size?.[1] ?? 0.10;
          const dz = spec.size?.[2] ?? 0.032;
          const rgba = spec.colorVariant === 'concrete' ? '0.52 0.55 0.58 1' : '0.72 0.38 0.25 1';
          if (spec.dynamic) {
            const mass = (spec.massKg ?? 0.11).toFixed(3);
            lines.push(
              `    <body name="dyn_${spec.name}" pos="${sx} ${sy} ${(sz + dz / 2).toFixed(3)}" ${eulerAttr}>`,
              `      <freejoint name="fj_${spec.name}"/>`,
              `      <geom name="g_${spec.name}" type="box" size="${(dx / 2).toFixed(3)} ${(dy / 2).toFixed(3)} ${(dz / 2).toFixed(3)}" mass="${mass}" rgba="${rgba}" contype="1" conaffinity="1" friction="1.3 0.01 0.001" solref="0.006 1.0" solimp="0.95 0.99 0.001"/>`,
              `    </body>`
            );
          } else {
            lines.push(
              `    <geom name="g_${spec.name}" type="box" pos="${sx} ${sy} ${(sz + dz / 2).toFixed(3)}" size="${(dx / 2).toFixed(3)} ${(dy / 2).toFixed(3)} ${(dz / 2).toFixed(3)}" ${eulerAttr} rgba="${rgba}" contype="1" conaffinity="1" friction="1.5 0.01 0.001"/>`
            );
          }
          break;
        }
        case 'pebble': {
          const r = spec.size?.[0] ?? 0.026;
          lines.push(
            `    <geom name="g_${spec.name}" type="sphere" pos="${sx} ${sy} ${(sz + r).toFixed(3)}" size="${r.toFixed(3)}" ${eulerAttr} rgba="0.45 0.48 0.52 1" contype="1" conaffinity="1" friction="1.5 0.01 0.001"/>`
          );
          break;
        }
        case 'thermal_capsule': {
          const r = spec.size?.[0] ?? 0.15;
          const h = spec.size?.[2] ?? 0.32;
          lines.push(
            `    <geom name="g_${spec.name}" type="cylinder" pos="${sx} ${sy} ${(sz + h / 2).toFixed(3)}" size="${(r / 2).toFixed(3)} ${(h / 2).toFixed(3)}" rgba="0.9 0.2 0.2 1" contype="0" conaffinity="0"/>`
          );
          break;
        }
        case 'tunnel': {
          const length = spec.size?.[0] ?? 1.40;
          const innerWidth = spec.size?.[1] ?? 1.55;
          const clearHeight = spec.size?.[2] ?? 0.24;
          const wallThick = 0.08;
          const roofThick = 0.05;
          const totalH = clearHeight + roofThick;

          const yLeft = sy + (innerWidth / 2 + wallThick / 2);
          const yRight = sy - (innerWidth / 2 + wallThick / 2);
          const zWall = sz + totalH / 2;
          const zRoof = sz + clearHeight + roofThick / 2;

          const wingLen = spec.wingLen ?? 0.24;
          const wingAngleRad = 0.5236; // 30 derece
          const dxWing = (wingLen / 2) * Math.cos(wingAngleRad);
          const dyWing = (wingLen / 2) * Math.sin(wingAngleRad);

          const xIn = sx - length / 2;
          const xOut = sx + length / 2;

          lines.push(
            `    <!-- Tünel Sol Duvar, Sağ Duvar, Tavan (POM / Rulman Makaralı Düşük Sürtünmeli Pürüzsüz Duvarlar) -->`,
            `    <geom name="g_${spec.name}_wleft" type="box" pos="${sx.toFixed(3)} ${yLeft.toFixed(3)} ${zWall.toFixed(3)}" size="${(length / 2).toFixed(3)} ${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" rgba="0.45 0.48 0.52 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`,
            `    <geom name="g_${spec.name}_wright" type="box" pos="${sx.toFixed(3)} ${yRight.toFixed(3)} ${zWall.toFixed(3)}" size="${(length / 2).toFixed(3)} ${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" rgba="0.45 0.48 0.52 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`,
            `    <geom name="g_${spec.name}_roof" type="box" pos="${sx.toFixed(3)} ${sy.toFixed(3)} ${zRoof.toFixed(3)}" size="${(length / 2).toFixed(3)} ${((innerWidth + 2 * wallThick) / 2).toFixed(3)} ${(roofThick / 2).toFixed(3)}" rgba="0.35 0.38 0.42 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`,
            `    <!-- Tünel Giriş ve Çıkış Köşe Dikmeleri (Yuvarlak Silindir Postlar - Köşe Takılmasını Önler) -->`,
            `    <geom name="g_${spec.name}_post_in_l" type="cylinder" pos="${xIn.toFixed(3)} ${yLeft.toFixed(3)} ${zWall.toFixed(3)}" size="${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" rgba="0.5 0.5 0.55 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`,
            `    <geom name="g_${spec.name}_post_in_r" type="cylinder" pos="${xIn.toFixed(3)} ${yRight.toFixed(3)} ${zWall.toFixed(3)}" size="${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" rgba="0.5 0.5 0.55 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`,
            `    <geom name="g_${spec.name}_post_out_l" type="cylinder" pos="${xOut.toFixed(3)} ${yLeft.toFixed(3)} ${zWall.toFixed(3)}" size="${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" rgba="0.5 0.5 0.55 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`,
            `    <geom name="g_${spec.name}_post_out_r" type="cylinder" pos="${xOut.toFixed(3)} ${yRight.toFixed(3)} ${zWall.toFixed(3)}" size="${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" rgba="0.5 0.5 0.55 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`
          );
          // Dış Yapısal Çelik H-Profil Kemer Kolonları (3 adet - bacak/ışın içinden geçmeyi önler)
          const ribThick = 0.028;
          const ribOut = 0.022;
          const ribCenterZ = sz + (totalH + ribOut) / 2;
          const ribOffsetY = innerWidth / 2 + 0.008 + wallThick + ribOut / 2 - 0.002;
          const ribPositions = [-length * 0.43, 0, length * 0.43];
          for (let ri = 0; ri < ribPositions.length; ri++) {
            const rx = sx + ribPositions[ri];
            lines.push(
              `    <geom name="g_${spec.name}_rib_l_${ri}" type="box" pos="${rx.toFixed(3)} ${(sy + ribOffsetY).toFixed(3)} ${ribCenterZ.toFixed(3)}" size="${(ribThick / 2).toFixed(3)} ${(ribOut / 2).toFixed(3)} ${((totalH + ribOut) / 2).toFixed(3)}" rgba="0.15 0.17 0.20 1" contype="1" conaffinity="1" friction="0.4 0.01 0.001"/>`,
              `    <geom name="g_${spec.name}_rib_r_${ri}" type="box" pos="${rx.toFixed(3)} ${(sy - ribOffsetY).toFixed(3)} ${ribCenterZ.toFixed(3)}" size="${(ribThick / 2).toFixed(3)} ${(ribOut / 2).toFixed(3)} ${((totalH + ribOut) / 2).toFixed(3)}" rgba="0.15 0.17 0.20 1" contype="1" conaffinity="1" friction="0.4 0.01 0.001"/>`
            );
          }
          if (wingLen > 0.005) {
            lines.push(
              `    <!-- Tünel Huni Kılavuz Kanatları (Funnel Guide Wings - Radian: <compiler angle="radian"/>) -->`,
              `    <geom name="g_${spec.name}_wing_in_l" type="box" pos="${(xIn - dxWing).toFixed(3)} ${(yLeft + dyWing).toFixed(3)} ${zWall.toFixed(3)}" size="${(wingLen / 2).toFixed(3)} ${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" euler="0 0 -0.5236" rgba="0.45 0.48 0.52 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`,
              `    <geom name="g_${spec.name}_wing_in_r" type="box" pos="${(xIn - dxWing).toFixed(3)} ${(yRight - dyWing).toFixed(3)} ${zWall.toFixed(3)}" size="${(wingLen / 2).toFixed(3)} ${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" euler="0 0 0.5236" rgba="0.45 0.48 0.52 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`,
              `    <geom name="g_${spec.name}_wing_out_l" type="box" pos="${(xOut + dxWing).toFixed(3)} ${(yLeft + dyWing).toFixed(3)} ${zWall.toFixed(3)}" size="${(wingLen / 2).toFixed(3)} ${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" euler="0 0 0.5236" rgba="0.45 0.48 0.52 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`,
              `    <geom name="g_${spec.name}_wing_out_r" type="box" pos="${(xOut + dxWing).toFixed(3)} ${(yRight - dyWing).toFixed(3)} ${zWall.toFixed(3)}" size="${(wingLen / 2).toFixed(3)} ${(wallThick / 2).toFixed(3)} ${(totalH / 2).toFixed(3)}" euler="0 0 -0.5236" rgba="0.45 0.48 0.52 1" contype="1" conaffinity="1" friction="0.002 0.001 0.0002"/>`
            );
          }
          break;
        }
        case 'zone_marker':
          // Bölge işaretçisi sadece görseldir, fiziksel çarpışmaya katılmaz
          break;
        default:
          break;
      }
    }

    return lines.join('\n');
  }

  /**
   * Temiz robot MuJoCo XML'ine seçilen parkurun fiziksel çarpışma objelerini ve dinamik ağır darbe topunu enjekte eder.
   */
  public injectEnvironmentIntoXml(baseXml: string, presetId: string): string {
    const geomsXml = this.generateMujocoGeomsXml(presetId);
    const heavyBallXml = `
    <!-- [Dynamic Heavy Cannonball] 0.65 kg Mini-Spider Ölçekli Darbe Topu -->
    <body name="heavy_cannonball" pos="0.45 -0.68 0.045">
      <freejoint name="heavy_cannonball_joint"/>
      <geom name="heavy_cannonball_geom" type="sphere" size="0.045" mass="0.65" rgba="0.16 0.18 0.22 1" friction="1.4 0.01 0.001" solref="0.005 1.0" solimp="0.97 0.995 0.0005" contype="1" conaffinity="1"/>
    </body>`;

    if (!geomsXml) {
      return baseXml.replace('</worldbody>', `${heavyBallXml}\n  </worldbody>`);
    }
    return baseXml.replace('</worldbody>', `${geomsXml}\n${heavyBallXml}\n  </worldbody>`);
  }

  /**
   * Termal Kapsüllerin Nabız ve Zemin Radar Halkası Animasyonunu Günceller
   */
  public updateThermalPulses(thermalTargets: THREE.Object3D[], timeSeconds: number): void {
    for (const target of thermalTargets) {
      const light = target.userData?.lightRef as THREE.PointLight | undefined;
      const core = target.userData?.coreRef as THREE.Mesh | undefined;
      const radarRing = target.userData?.radarRingRef as THREE.Mesh | undefined;
      if (light && core) {
        const pulse = 0.5 + 0.5 * Math.sin(timeSeconds * 6.0);
        light.intensity = 1.2 + pulse * 2.8;

        const mat = core.material as THREE.MeshStandardMaterial;
        if (mat) {
          mat.emissiveIntensity = 1.0 + pulse * 2.0;
        }
      }
      if (radarRing) {
        const wave = (timeSeconds * 0.85) % 1.0;
        const scale = 1.0 + wave * 1.45;
        radarRing.scale.set(scale, scale, 1.0);
        const rMat = radarRing.material as THREE.MeshBasicMaterial;
        if (rMat) {
          rMat.opacity = (1.0 - wave) * 0.72;
        }
      }
    }
  }
}
