import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

interface ExplodePart {
  obj: THREE.Object3D;
  basePos: THREE.Vector3;
  localDelta: THREE.Vector3;
}

interface HotspotSpec {
  id: string;
  title: string;
  desc: string;
}

interface CadCamPreset {
  pos: THREE.Vector3;
  target: THREE.Vector3;
  explode?: number;
}

const HERO_HOTSPOTS: HotspotSpec[] = [
  {
    id: '0',
    title: '01 · 02_VISOR_POD (Front Sensor Cartridge)',
    desc: 'Dual VL53L8CX 8×8 ToF + MLX90640 IR + RGB camera mapped at exact 1:1 CAD raycast coordinates.',
  },
  {
    id: '1',
    title: '02 · 18× Feetech STS3215 (2.94 N·m @ 12V)',
    desc: 'Dual 1 Mbps UART daisy-chain servos modeled with Back-EMF & 2.94 N·m torque limits.',
  },
  {
    id: '2',
    title: '03 · ESP32-S3 + 3S LiPo Core Bay',
    desc: '180×128 mm fanless dust-sealed hull, 1.88 kg assembly mass, low-CoM center battery placement.',
  },
  {
    id: '3',
    title: '04 · 45° Lateral & Overhead ToF Sensors',
    desc: 'Detects 36–40 cm narrow squeeze walls & 14.5 cm low steel beams in real time.',
  },
  {
    id: '4',
    title: '05 · TPU 95A Compliant Claw Boots',
    desc: 'High-friction (μ=1.4) flexible foot tips for rubble grip, 62 mm steps & gap crossing.',
  },
];

class EngineeringDeck {
  private slides: HTMLElement[] = [];
  private navPills: HTMLElement[] = [];
  private currentIdx = 0;
  private notesVisible = false;

  private cadInitialized = false;
  private cadCamera: THREE.PerspectiveCamera | null = null;
  private cadRenderer: THREE.WebGLRenderer | null = null;
  private cadControls: OrbitControls | null = null;
  private cadTargetPos: THREE.Vector3 | null = null;
  private cadTargetLook: THREE.Vector3 | null = null;
  private explodeParts: ExplodePart[] = [];
  private autoSpin = true;
  private simLoaded = false;

  private wwLoadNm = 13.9;
  private hotspotHovered = false;
  private hotspotActiveIdx = 0;

  constructor() {
    this.slides = Array.from(document.querySelectorAll<HTMLElement>('.slide'));
    this.navPills = Array.from(document.querySelectorAll<HTMLElement>('.slide-pill'));
    this.bindNavigation();
    this.bindHeroHotspots();
    this.bindLightbox();
    this.bindManualThumbs();
    this.bindWiredWhiteWidget();
    this.startAnimLoop();
    this.goToSlide(0);
  }

  private prepHiDpiCanvas(canvas: HTMLCanvasElement, fallbackW: number, fallbackH: number): {
    ctx: CanvasRenderingContext2D;
    w: number;
    h: number;
  } | null {
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth > 10 ? canvas.clientWidth : fallbackW;
    const h = canvas.clientHeight > 10 ? canvas.clientHeight : fallbackH;
    const targetW = Math.round(w * dpr);
    const targetH = Math.round(h * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  private bindNavigation(): void {
    document.getElementById('btn-prev')?.addEventListener('click', () => this.prev());
    document.getElementById('btn-next')?.addEventListener('click', () => this.next());
    document.getElementById('btn-notes')?.addEventListener('click', () => this.toggleNotes());
    document.getElementById('btn-reload-sim')?.addEventListener('click', () => {
      const iframe = document.getElementById('sim-frame') as HTMLIFrameElement | null;
      if (iframe) iframe.src = '/index.html?t=' + Date.now();
    });

    this.navPills.forEach((pill, i) => {
      pill.addEventListener('click', () => this.goToSlide(i));
    });

    window.addEventListener('keydown', (e) => {
      const lightbox = document.getElementById('img-lightbox');
      if (e.key === 'Escape' && lightbox?.classList.contains('open')) {
        lightbox.classList.remove('open');
        return;
      }
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;
      if (e.key === 'ArrowRight' || e.key === 'PageDown') {
        e.preventDefault();
        this.next();
      } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
        e.preventDefault();
        this.prev();
      } else if (e.key.toLowerCase() === 'n') {
        this.toggleNotes();
      }
    });
  }

  private bindHeroHotspots(): void {
    const pins = Array.from(document.querySelectorAll<HTMLElement>('.hotspot-pin'));
    const titleEl = document.getElementById('hero-hotspot-title');
    const descEl = document.getElementById('hero-hotspot-desc');

    const activate = (idx: number) => {
      this.hotspotActiveIdx = idx;
      const spec = HERO_HOTSPOTS[idx] || HERO_HOTSPOTS[0];
      pins.forEach((p, i) => p.classList.toggle('active', i === idx));
      if (titleEl) titleEl.textContent = spec.title;
      if (descEl) descEl.textContent = spec.desc;
    };

    pins.forEach((pin, i) => {
      pin.addEventListener('mouseenter', () => {
        this.hotspotHovered = true;
        activate(i);
      });
      pin.addEventListener('mouseleave', () => {
        this.hotspotHovered = false;
      });
      pin.addEventListener('click', (e) => {
        e.stopPropagation();
        this.hotspotHovered = true;
        activate(i);
      });
    });

    window.setInterval(() => {
      if (this.currentIdx === 0 && !this.hotspotHovered && pins.length > 0) {
        activate((this.hotspotActiveIdx + 1) % pins.length);
      }
    }, 3400);
  }

  private bindLightbox(): void {
    const lightbox = document.getElementById('img-lightbox');
    const lbImg = document.getElementById('lightbox-img') as HTMLImageElement | null;
    const lbCap = document.getElementById('lightbox-caption');
    const closeBtn = document.getElementById('lightbox-close');
    if (!lightbox || !lbImg) return;

    const open = (src: string, caption: string) => {
      lbImg.src = src;
      if (lbCap) lbCap.textContent = caption;
      lightbox.classList.add('open');
    };

    document.querySelectorAll<HTMLImageElement>('.zoomable-img').forEach((img) => {
      img.addEventListener('click', () => {
        const cap = img.id === 'manual-main-img'
          ? (document.getElementById('manual-caption')?.textContent || img.dataset.caption || img.alt)
          : (img.dataset.caption || img.alt);
        open(img.src, cap);
      });
    });

    closeBtn?.addEventListener('click', () => lightbox.classList.remove('open'));
    lightbox.addEventListener('click', (e) => {
      if (e.target === lightbox) lightbox.classList.remove('open');
    });
  }

  private animateCounters(slideEl: HTMLElement): void {
    const targets = Array.from(slideEl.querySelectorAll<HTMLElement>('[data-count-to]'));
    for (const el of targets) {
      const endVal = parseFloat(el.dataset.countTo || '0');
      const decimals = parseInt(el.dataset.decimals || '0', 10);
      const suffix = el.dataset.suffix || '';
      const start = performance.now();
      const dur = 520;
      const step = (now: number) => {
        const p = Math.min(1, (now - start) / dur);
        const ease = 1 - Math.pow(1 - p, 3);
        const cur = endVal * ease;
        el.textContent = `${cur.toFixed(decimals)}${suffix}`;
        if (p < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }
  }

  private triggerVerificationRings(): void {
    const rings = Array.from(document.querySelectorAll<SVGCircleElement>('.ring-fg'));
    rings.forEach((r) => {
      r.style.transition = 'none';
      r.style.strokeDashoffset = '213.63';
    });
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        rings.forEach((r) => {
          r.style.transition = 'stroke-dashoffset 1.05s cubic-bezier(0.22, 1, 0.36, 1)';
          r.style.strokeDashoffset = r.dataset.targetOffset || '0';
        });
      });
    });
  }

  private bindWiredWhiteWidget(): void {
    const slider = document.getElementById('ww-load-slider') as HTMLInputElement | null;
    const valEl = document.getElementById('ww-load-val');
    const veffEl = document.getElementById('ww-veff-val');
    const marginEl = document.getElementById('ww-margin-val');
    const veffBarEl = document.getElementById('ww-veff-bar') as HTMLElement | null;
    const marginBarEl = document.getElementById('ww-margin-bar') as HTMLElement | null;
    const presetBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.ww-preset-btn'));

    const update = () => {
      this.wwLoadNm = slider ? parseFloat(slider.value) : 13.9;
      const vEff = Math.max(9.6, 12.0 - 0.012 * this.wwLoadNm);
      const sagPct = ((12.0 - vEff) / 12.0) * 100;
      const perLegReq = Math.max(0.4, this.wwLoadNm / 10.4);
      const margin = 2.94 / perLegReq;

      if (valEl) valEl.textContent = `${this.wwLoadNm.toFixed(1)} N·m`;
      if (veffEl) {
        veffEl.textContent = `${vEff.toFixed(2)} V (-${sagPct.toFixed(1)}%)`;
        veffEl.style.color = vEff >= 11.78 ? '#38bdf8' : vEff >= 11.66 ? '#fbbf24' : '#f87171';
      }
      if (marginEl) {
        marginEl.textContent = `${margin.toFixed(2)}×`;
        marginEl.style.color = margin >= 2.0 ? '#34d399' : margin >= 1.3 ? '#fbbf24' : '#f87171';
      }
      if (veffBarEl) {
        const vPct = Math.max(8, Math.min(100, ((vEff - 9.6) / 2.4) * 100));
        veffBarEl.style.width = `${vPct.toFixed(1)}%`;
        veffBarEl.style.background = vEff >= 11.78 ? '#38bdf8' : vEff >= 11.66 ? '#fbbf24' : '#f87171';
      }
      if (marginBarEl) {
        const mPct = Math.max(8, Math.min(100, (margin / 3.5) * 100));
        marginBarEl.style.width = `${mPct.toFixed(1)}%`;
        marginBarEl.style.background = margin >= 2.0 ? '#34d399' : margin >= 1.3 ? '#fbbf24' : '#f87171';
      }

      presetBtns.forEach((b) => {
        const bVal = parseFloat(b.dataset.load || '-1');
        b.classList.toggle('active', Math.abs(bVal - this.wwLoadNm) < 0.25);
      });
    };

    slider?.addEventListener('input', update);
    presetBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (slider && btn.dataset.load) {
          slider.value = btn.dataset.load;
          update();
        }
      });
    });
    update();
  }

  private startAnimLoop(): void {
    const tick = (now: number) => {
      requestAnimationFrame(tick);
      const tSec = now * 0.001;
      if (this.currentIdx === 1) {
        this.drawWiredWhiteChart(tSec);
        this.drawWiredWhiteBus(tSec);
      } else if (this.currentIdx === 2) {
        this.drawNnFlow(tSec);
        this.drawRlCompare(tSec);
      }
    };
    requestAnimationFrame(tick);
  }

  private drawStepClimbArena(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    tSec: number,
    opts: { overloaded: boolean; loadNorm: number; perLegReq: number; margin: number }
  ): void {
    const accent = opts.overloaded ? '#dc2626' : '#059669';
    const tint = opts.overloaded ? 'rgba(220, 38, 38, 0.06)' : 'rgba(5, 150, 105, 0.06)';
    const border = opts.overloaded ? 'rgba(220, 38, 38, 0.28)' : 'rgba(5, 150, 105, 0.28)';

    ctx.fillStyle = tint;
    ctx.strokeStyle = border;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 8);
    ctx.fill();
    ctx.stroke();

    // Header pill
    ctx.fillStyle = opts.overloaded ? 'rgba(220, 38, 38, 0.14)' : 'rgba(5, 150, 105, 0.14)';
    ctx.beginPath();
    ctx.roundRect(x + 6, y + 5, w - 12, 16, 4);
    ctx.fill();
    ctx.fillStyle = accent;
    ctx.font = 'bold 9.5px ui-monospace, monospace';
    const title = opts.overloaded ? 'OLD 3.40 kg' : 'NEW 1.88 kg';
    ctx.fillText(title, x + 11, y + 16);

    // Right status pill
    ctx.textAlign = 'right';
    if (!opts.overloaded) {
      ctx.fillStyle = '#047857';
      ctx.fillText('ESP32 5.00V ✓', x + w - 10, y + 16);
    } else if (opts.loadNorm > 0.45 && Math.sin(tSec * 7.0) > -0.2) {
      ctx.fillStyle = '#b91c1c';
      ctx.fillText('BROWNOUT', x + w - 10, y + 16);
    } else {
      ctx.fillStyle = '#dc2626';
      ctx.fillText('OVERLOAD', x + w - 10, y + 16);
    }
    ctx.textAlign = 'left';

    // World-space Ground + Concrete step
    const groundY = y + h - 18;
    const stepH = 18;
    const stepX = x + w * 0.56;
    const stepTopY = groundY - stepH;
    const surfaceY = (wx: number) => (wx >= stepX ? stepTopY : groundY);

    ctx.fillStyle = '#cbd5e1';
    ctx.fillRect(x + 8, groundY, w - 16, 4);
    ctx.fillStyle = '#94a3b8';
    ctx.beginPath();
    ctx.roundRect(stepX, stepTopY, x + w - 8 - stepX, stepH, [4, 4, 0, 0]);
    ctx.fill();
    ctx.strokeStyle = '#64748b';
    ctx.lineWidth = 1;
    ctx.strokeRect(stepX, stepTopY, x + w - 8 - stepX, stepH);

    // World-space Chassis & Grounded Near-Side Legs
    const cycle = tSec * (opts.overloaded ? 1.5 : 2.1);
    const bodyW = opts.overloaded ? 48 : 38;
    const bodyH = opts.overloaded ? 15 : 11;

    let bx: number;
    let by: number;
    let bodyTilt: number;
    if (opts.overloaded) {
      const sag = 2.0 + opts.loadNorm * 5.0 + Math.abs(Math.sin(tSec * 14)) * (0.8 + opts.loadNorm * 1.2);
      bx = x + w * 0.34 + Math.sin(tSec * 14) * opts.loadNorm * 1.1;
      by = Math.min(groundY - 14, groundY - 25 + sag);
      bodyTilt = 0.08 + opts.loadNorm * 0.08;
    } else {
      bx = stepX - 6 + Math.sin(tSec * 2.0) * 3.0;
      by = groundY - 30 - Math.sin(tSec * 4.0) * 1.2;
      bodyTilt = -0.22;
    }

    const ct = Math.cos(bodyTilt);
    const st = Math.sin(bodyTilt);
    const legOffsets = [-bodyW * 0.34, 0, bodyW * 0.34];
    const localHy = bodyH * 0.35;

    for (let i = 0; i < 3; i++) {
      const hipX = bx + legOffsets[i] * ct - localHy * st;
      const hipY = by + legOffsets[i] * st + localHy * ct;

      let fx: number;
      let fy: number;
      if (opts.overloaded) {
        if (i === 0) {
          fx = bx - 28;
          fy = groundY;
        } else if (i === 1) {
          fx = bx - 2;
          fy = groundY;
        } else {
          fx = Math.min(stepX - 3, bx + 26);
          const weakLift = Math.max(0, Math.sin(tSec * 3.0)) * (6.5 - opts.loadNorm * 4.0);
          fy = Math.min(groundY, groundY - weakLift);
        }
      } else {
        if (i === 0) {
          fx = Math.min(stepX - 18, bx - 24 + Math.cos(cycle) * 4);
          const lift = Math.max(0, Math.sin(cycle)) * 5.5;
          fy = surfaceY(fx) - lift;
        } else if (i === 1) {
          fx = Math.min(stepX - 4, bx - 2 + Math.cos(cycle + Math.PI) * 4);
          const lift = Math.max(0, Math.sin(cycle + Math.PI)) * 5.5;
          fy = surfaceY(fx) - lift;
        } else {
          fx = Math.max(stepX + 12, bx + 24 + Math.cos(cycle) * 4);
          const lift = Math.max(0, Math.sin(cycle)) * 5.0;
          fy = stepTopY - lift;
        }
      }

      const kneeX = (hipX + fx) * 0.5 + (i === 0 ? -6 : 6);
      const kneeY = Math.min(hipY, fy) - 10;

      ctx.strokeStyle = opts.overloaded ? '#dc2626' : '#0284c7';
      ctx.lineWidth = opts.overloaded ? 3.2 : 2.5;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(hipX, hipY);
      ctx.lineTo(kneeX, kneeY);
      ctx.lineTo(fx, fy);
      ctx.stroke();

      // Joint servo circles
      ctx.fillStyle = opts.overloaded ? '#ef4444' : '#10b981';
      ctx.beginPath();
      ctx.arc(hipX, hipY, opts.overloaded ? 3.3 : 2.7, 0, Math.PI * 2);
      ctx.arc(kneeX, kneeY, opts.overloaded ? 2.9 : 2.4, 0, Math.PI * 2);
      ctx.fill();

      // Grounded foot pad
      ctx.fillStyle = '#0f172a';
      ctx.beginPath();
      ctx.arc(fx, fy, 2.3, 0, Math.PI * 2);
      ctx.fill();
    }

    // Chassis hull
    ctx.save();
    ctx.translate(bx, by);
    ctx.rotate(bodyTilt);
    ctx.fillStyle = opts.overloaded ? '#475569' : '#1e293b';
    ctx.strokeStyle = opts.overloaded ? '#ef4444' : '#38bdf8';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.roundRect(-bodyW / 2, -bodyH / 2, bodyW, bodyH, 5);
    ctx.fill();
    ctx.stroke();

    // Front visor eye
    ctx.fillStyle = opts.overloaded ? '#fca5a5' : '#38bdf8';
    ctx.beginPath();
    ctx.arc(bodyW / 2 - 4, 0, 2.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Bottom badge
    ctx.fillStyle = accent;
    ctx.font = 'bold 9px ui-monospace, monospace';
    const footNote = opts.overloaded
      ? '~3.20 N·m NEED (> 2.94 LIMIT)'
      : `LOAD ${opts.perLegReq.toFixed(2)} N·m (${opts.margin.toFixed(2)}× MARGIN)`;
    ctx.fillText(footNote, x + 10, y + h - 5);
  }

  private drawWiredWhiteChart(tSec: number): void {
    const canvas = document.getElementById('ww-curve-canvas') as HTMLCanvasElement | null;
    if (!canvas) return;
    const prepped = this.prepHiDpiCanvas(canvas, 580, 260);
    if (!prepped) return;
    const { ctx, w, h } = prepped;

    ctx.clearRect(0, 0, w, h);

    const vEff = Math.max(9.6, 12.0 - 0.012 * this.wwLoadNm);
    const loadNorm = Math.min(1, Math.max(0, (this.wwLoadNm - 8) / 24));
    const perLegReq = Math.max(0.4, this.wwLoadNm / 10.4);
    const margin = 2.94 / perLegReq;

    // Zone 1 (Top ~43%): Animated Old 3.40 kg vs New 1.88 kg Step Climb
    const arenaY = 6;
    const arenaH = Math.max(84, Math.min(118, Math.round(h * 0.42)));
    const arenaGap = 10;
    const arenaW = (w - 12 - arenaGap) * 0.5;
    this.drawStepClimbArena(ctx, 6, arenaY, arenaW, arenaH, tSec, {
      overloaded: true,
      loadNorm,
      perLegReq,
      margin,
    });
    this.drawStepClimbArena(ctx, 6 + arenaW + arenaGap, arenaY, arenaW, arenaH, tSec, {
      overloaded: false,
      loadNorm,
      perLegReq,
      margin,
    });

    // Zone 2 (Bottom ~57%): Realistic STS3215 Back-EMF Torque vs Speed Envelope
    const padL = 46;
    const padR = 16;
    const padT = arenaY + arenaH + 20;
    const padB = 22;
    const pw = w - padL - padR;
    const ph = Math.max(70, h - padT - padB);
    const maxTauPlot = 3.5;

    // Grid
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.08)';
    ctx.lineWidth = 1;
    for (const tVal of [0, 1.5, 3.0]) {
      const gy = padT + ph * (1 - tVal / maxTauPlot);
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + pw, gy);
      ctx.stroke();
    }
    for (let i = 0; i <= 4; i++) {
      const gx = padL + (pw * i) / 4;
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, padT + ph);
      ctx.stroke();
    }

    const tauStall = 2.94 * (vEff / 12.0);
    const omegaNoLoad = 6.2 * (vEff / 12.0);
    const tauAtQ = (qdot: number) => Math.max(0, tauStall * (1 - qdot / omegaNoLoad));
    const yOfTau = (tau: number) => padT + ph * (1 - tau / maxTauPlot);

    const yIdeal = yOfTau(2.94);
    const yOldNeed = yOfTau(3.20);
    const yReq = yOfTau(Math.min(maxTauPlot - 0.1, perLegReq));
    const steps = 48;

    // Shaded Red Sim-to-Real Reality Gap (between Naive flat 2.94 Nm and sloping WiredWhite Back-EMF curve)
    ctx.fillStyle = 'rgba(220, 38, 38, 0.13)';
    ctx.beginPath();
    ctx.moveTo(padL, yIdeal);
    ctx.lineTo(padL + pw, yIdeal);
    for (let i = steps; i >= 0; i--) {
      const q = (i / steps) * 6.0;
      ctx.lineTo(padL + (i / steps) * pw, yOfTau(tauAtQ(q)));
    }
    ctx.closePath();
    ctx.fill();

    // Shaded Emerald Safe Margin (between active per-leg demand and WiredWhite ceiling where positive)
    ctx.fillStyle = 'rgba(5, 150, 105, 0.15)';
    ctx.beginPath();
    let startedSafe = false;
    let lastSafeX = padL;
    for (let i = 0; i <= steps; i++) {
      const q = (i / steps) * 6.0;
      const tWW = tauAtQ(q);
      const tTop = Math.max(perLegReq, tWW);
      const x = padL + (i / steps) * pw;
      const y = yOfTau(tTop);
      if (!startedSafe) {
        ctx.moveTo(x, y);
        startedSafe = true;
      } else {
        ctx.lineTo(x, y);
      }
      lastSafeX = x;
    }
    ctx.lineTo(lastSafeX, yReq);
    ctx.lineTo(padL, yReq);
    ctx.closePath();
    ctx.fill();

    // Old 3.40 kg Overload Demand Line (3.20 Nm)
    ctx.strokeStyle = 'rgba(185, 28, 28, 0.65)';
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(padL, yOldNeed);
    ctx.lineTo(padL + pw, yOldNeed);
    ctx.stroke();
    ctx.setLineDash([]);

    // Naive Flat Torque Dashed Line (2.94 Nm)
    ctx.strokeStyle = 'rgba(220, 38, 38, 0.90)';
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(padL, yIdeal);
    ctx.lineTo(padL + pw, yIdeal);
    ctx.stroke();
    ctx.setLineDash([]);

    // Active Tripod / Load Demand Line
    ctx.strokeStyle = perLegReq > 2.4 ? '#d97706' : '#059669';
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(padL, yReq);
    ctx.lineTo(padL + pw, yReq);
    ctx.stroke();
    ctx.setLineDash([]);

    // Sloping WiredWhite Torque Curve (Sag + Back-EMF)
    ctx.strokeStyle = '#0284c7';
    ctx.lineWidth = 3.0;
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const q = (i / steps) * 6.0;
      const x = padL + (i / steps) * pw;
      const y = yOfTau(tauAtQ(q));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Animated Operating Point along active gait velocity band (1.55 .. 2.85 rad/s)
    const opQ = 2.2 + Math.sin(tSec * 2.2) * 0.65;
    const opTau = tauAtQ(opQ);
    const opX = padL + (opQ / 6.0) * pw;
    const opY = yOfTau(opTau);
    const haloR = 5.5 + Math.sin(tSec * 5.5) * 1.6;
    ctx.fillStyle = 'rgba(2, 132, 199, 0.25)';
    ctx.beginPath();
    ctx.arc(opX, opY, haloR + 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0284c7';
    ctx.beginPath();
    ctx.arc(opX, opY, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 9.5px ui-monospace, monospace';
    ctx.fillText(`OP: ${opTau.toFixed(2)} Nm`, opX + 8, opY - 6);

    // Axis ticks & annotations
    ctx.fillStyle = '#64748b';
    ctx.font = 'bold 9px ui-monospace, monospace';
    ctx.fillText('3.0 Nm', 4, yOfTau(3.0) + 3);
    ctx.fillText('1.5 Nm', 4, yOfTau(1.5) + 3);
    ctx.fillText('0', 28, padT + ph + 3);
    ctx.fillText('0 rad/s (Stall)', padL, h - 6);
    ctx.textAlign = 'center';
    ctx.fillText('3.0 rad/s', padL + pw * 0.5, h - 6);
    ctx.textAlign = 'right';
    ctx.fillText('6.0 rad/s (Fast)', padL + pw - 2, h - 6);
    ctx.textAlign = 'left';

    ctx.fillStyle = '#b91c1c';
    ctx.fillText('Old 3.40 kg Need (~3.20 Nm)', padL + 6, yOldNeed - 3);
    ctx.fillStyle = '#dc2626';
    ctx.textAlign = 'right';
    ctx.fillText('Naive Sim (2.94 Nm Flat)', padL + pw - 2, yIdeal + 10);
    ctx.fillStyle = 'rgba(185, 28, 28, 0.90)';
    ctx.fillText('TORQUE LOSS (Back-EMF)', padL + pw - 6, yIdeal + Math.max(24, (yOfTau(tauAtQ(4.6)) - yIdeal) * 0.52));
    ctx.textAlign = 'left';

    ctx.fillStyle = perLegReq > 2.4 ? '#b45309' : '#047857';
    const reqLabelY = perLegReq > 2.4 ? yReq + 12 : yReq - 4;
    ctx.fillText(`1.88 kg Req (~${perLegReq.toFixed(2)} Nm)`, padL + 6, reqLabelY);
  }

  private drawWiredWhiteBus(tSec: number): void {
    const canvas = document.getElementById('ww-bus-canvas') as HTMLCanvasElement | null;
    if (!canvas) return;
    const prepped = this.prepHiDpiCanvas(canvas, 480, 220);
    if (!prepped) return;
    const { ctx, w, h } = prepped;

    ctx.clearRect(0, 0, w, h);

    // Subtle dark schematic grid
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.055)';
    ctx.lineWidth = 1;
    for (let gx = 0; gx < w; gx += 24) {
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
    }
    for (let gy = 0; gy < h; gy += 24) {
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }

    const vEff = Math.max(9.6, 12.0 - 0.012 * this.wwLoadNm);
    const loadNorm = Math.min(1, Math.max(0.08, (this.wwLoadNm - 2) / 30));
    const busColor = vEff >= 11.78 ? '#38bdf8' : vEff >= 11.66 ? '#fbbf24' : '#f87171';
    const perLegReq = Math.max(0.4, this.wwLoadNm / 10.4);

    // Layout coordinates scaled cleanly to actual canvas size
    const batX = 12;
    const batW = 68;
    const batH = Math.min(118, h - 46);
    const batY = (h - batH) * 0.5;
    const midY = h * 0.5;
    const sagX = Math.max(94, w * 0.24);
    const sagW = 74;
    const rightX = Math.max(sagX + sagW + 18, w * 0.46);
    const rightW = w - rightX - 12;
    const splitX = sagX + sagW + 9;
    const topCardY = 10;
    const topCardH = Math.floor((h - 28) * 0.44);
    const botCardY = topCardY + topCardH + 8;
    const botCardH = h - botCardY - 10;

    // Power wiring traces
    const topPinY = topCardY + topCardH * 0.5;
    const botPinY = botCardY + botCardH * 0.5;
    const splitKneeX = Math.round(splitX + Math.max(4, (rightX - splitX) * 0.5));
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.32)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(batX + batW, midY);
    ctx.lineTo(sagX, midY);
    ctx.moveTo(sagX + sagW, midY);
    ctx.lineTo(splitX, midY);
    ctx.lineTo(splitKneeX, topPinY);
    ctx.lineTo(rightX, topPinY);
    ctx.moveTo(splitX, midY);
    ctx.lineTo(splitKneeX, botPinY);
    ctx.lineTo(rightX, botPinY);
    ctx.stroke();

    // Flowing Current Particles
    const speed = 0.65 + loadNorm * 1.55;
    for (let i = 0; i < 4; i++) {
      const p = (tSec * speed + i * 0.25) % 1.0;
      const lx = batX + batW + p * (sagX - (batX + batW));
      ctx.fillStyle = busColor;
      ctx.beginPath();
      ctx.arc(lx, midY, 3, 0, Math.PI * 2);
      ctx.fill();

      const rxTop = splitKneeX + p * Math.max(4, rightX - splitKneeX);
      ctx.fillStyle = '#34d399';
      ctx.beginPath();
      ctx.arc(rxTop, topPinY, 2.7, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = busColor;
      ctx.beginPath();
      ctx.arc(rxTop, botPinY, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 1. Left: Illustrated 3S LiPo Battery Pack
    ctx.fillStyle = '#0b1220';
    ctx.strokeStyle = busColor;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.roundRect(batX + 18, batY - 7, batW - 36, 7, [3, 3, 0, 0]);
    ctx.fill();
    ctx.stroke();

    ctx.beginPath();
    ctx.roundRect(batX, batY, batW, batH, 9);
    ctx.fill();
    ctx.stroke();

    ctx.textAlign = 'center';
    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 9.5px ui-monospace, monospace';
    ctx.fillText('3S LiPo', batX + batW * 0.5, batY + 15);

    const cellFrac = Math.max(0.18, Math.min(1.0, (vEff - 9.6) / 2.4));
    const segCount = 5;
    const segBoxX = batX + 10;
    const segBoxW = batW - 20;
    const segBoxY = batY + 23;
    const segBoxH = batH - 52;
    const segGap = 3;
    const segH = (segBoxH - segGap * (segCount - 1)) / segCount;
    for (let s = 0; s < segCount; s++) {
      const idxFromBottom = segCount - 1 - s;
      const sy = segBoxY + idxFromBottom * (segH + segGap);
      const active = (s + 0.5) / segCount <= cellFrac;
      ctx.fillStyle = active ? busColor : 'rgba(148, 163, 184, 0.16)';
      ctx.beginPath();
      ctx.roundRect(segBoxX, sy, segBoxW, segH, 2.5);
      ctx.fill();
    }
    ctx.fillStyle = busColor;
    ctx.font = 'bold 9.5px ui-monospace, monospace';
    ctx.fillText(`${vEff.toFixed(2)} V`, batX + batW * 0.5, batY + batH - 16);
    ctx.fillStyle = '#94a3b8';
    ctx.font = 'bold 8px ui-monospace, monospace';
    ctx.fillText('12.0V NOM', batX + batW * 0.5, batY + batH - 5);

    // 2. Center: R_int SAG Bus Drop Node
    const sagH = 54;
    ctx.fillStyle = '#0b1220';
    ctx.strokeStyle = busColor;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.roundRect(sagX, midY - sagH * 0.5, sagW, sagH, 8);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 9.5px ui-monospace, monospace';
    ctx.fillText('R_int SAG', sagX + sagW * 0.5, midY - 10);
    ctx.fillStyle = busColor;
    ctx.font = 'bold 12px ui-monospace, monospace';
    ctx.fillText(`-${(12 - vEff).toFixed(2)}V`, sagX + sagW * 0.5, midY + 7);
    ctx.fillStyle = '#94a3b8';
    ctx.font = 'bold 8px ui-monospace, monospace';
    ctx.fillText(`∑τ=${this.wwLoadNm.toFixed(1)}Nm`, sagX + sagW * 0.5, midY + 20);
    ctx.textAlign = 'left';

    // 3. Top-Right: Shield + 5V Isolated BEC + Flat-Line Scope
    ctx.fillStyle = '#0b1220';
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.roundRect(rightX, topCardY, rightW, topCardH, 8);
    ctx.fill();
    ctx.stroke();

    // Small crisp shield icon
    const shX = rightX + 14;
    const shY = topCardY + 9;
    ctx.fillStyle = 'rgba(52, 211, 153, 0.22)';
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(shX, shY);
    ctx.lineTo(shX + 6, shY + 2);
    ctx.lineTo(shX + 5, shY + 9);
    ctx.lineTo(shX, shY + 13);
    ctx.lineTo(shX - 5, shY + 9);
    ctx.lineTo(shX - 6, shY + 2);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 9.5px ui-monospace, monospace';
    ctx.fillText('5V BEC → ESP32-S3', rightX + 26, topCardY + 18);
    ctx.textAlign = 'right';
    ctx.fillStyle = '#34d399';
    ctx.fillText('5.00V ✓', rightX + rightW - 10, topCardY + 18);
    ctx.textAlign = 'left';

    // Scrolling flat oscilloscope proof (never drops!)
    const scopeX = rightX + 10;
    const scopeY = topCardY + 26;
    const scopeW = rightW - 20;
    const scopeH = Math.max(24, topCardH - 34);
    ctx.fillStyle = 'rgba(2, 6, 23, 0.85)';
    ctx.beginPath();
    ctx.roundRect(scopeX, scopeY, scopeW, scopeH, 5);
    ctx.fill();

    const flatY = scopeY + scopeH * 0.45;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(scopeX + 4, flatY);
    ctx.lineTo(scopeX + scopeW - 4, flatY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    for (let sx = 0; sx <= 28; sx++) {
      const px = scopeX + 6 + (sx / 28) * (scopeW - 12);
      const py = flatY + Math.sin(tSec * 9 + sx * 0.5) * 0.5;
      if (sx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.font = 'bold 8.5px ui-monospace, monospace';
    ctx.fillText('STABLE · ZERO BROWNOUT', scopeX + 6, scopeY + scopeH - 5);

    // 4. Bottom-Right: 18× STS3215 Bus with Live 6-Leg Headroom Bars
    ctx.fillStyle = '#0b1220';
    ctx.strokeStyle = busColor;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.roundRect(rightX, botCardY, rightW, botCardH, 8);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 9.5px ui-monospace, monospace';
    ctx.fillText('18× STS3215 BUS', rightX + 10, botCardY + 16);
    ctx.textAlign = 'right';
    ctx.fillStyle = busColor;
    ctx.fillText(`${perLegReq.toFixed(2)}/2.94 Nm`, rightX + rightW - 10, botCardY + 16);
    ctx.textAlign = 'left';

    const barsX = rightX + 12;
    const barsY = botCardY + 24;
    const barsW = rightW - 24;
    const barsH = Math.max(30, botCardH - 38);
    const legs = ['L1', 'R1', 'L2', 'R2', 'L3', 'R3'];
    const barGap = 8;
    const barW = (barsW - barGap * 5) / 6;
    const capY = barsY + 4;

    for (let i = 0; i < 6; i++) {
      const bx = barsX + i * (barW + barGap);
      // Alternate tripod stance modulation (L1/R2/L3 vs R1/L2/R3)
      const isTripodA = i === 0 || i === 3 || i === 4;
      const tripodWave = 0.86 + 0.14 * Math.sin(tSec * 4.2 + (isTripodA ? 0 : Math.PI));
      const legNm = Math.min(2.94, perLegReq * tripodWave);
      const frac = legNm / 2.94;
      const fillH = Math.max(4, frac * (barsH - 4));

      // Background slot
      ctx.fillStyle = 'rgba(148, 163, 184, 0.14)';
      ctx.beginPath();
      ctx.roundRect(bx, barsY, barW, barsH, 3);
      ctx.fill();

      // Active bar
      ctx.fillStyle = frac < 0.55 ? '#34d399' : frac < 0.80 ? '#fbbf24' : '#f87171';
      ctx.beginPath();
      ctx.roundRect(bx, barsY + barsH - fillH, barW, fillH, 3);
      ctx.fill();

      ctx.textAlign = 'center';
      ctx.fillStyle = '#cbd5e1';
      ctx.font = 'bold 8.5px ui-monospace, monospace';
      ctx.fillText(legs[i], bx + barW * 0.5, botCardY + botCardH - 4);
      ctx.textAlign = 'left';
    }

    // Dashed red 2.94 Nm Cap ceiling line across bars
    ctx.strokeStyle = 'rgba(248, 113, 113, 0.90)';
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(barsX - 2, capY);
    ctx.lineTo(barsX + barsW + 2, capY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.textAlign = 'right';
    ctx.fillStyle = '#fca5a5';
    ctx.font = 'bold 8px ui-monospace, monospace';
    ctx.fillText('2.94 Nm CAP', barsX + barsW - 2, capY + 9);
    ctx.textAlign = 'left';
  }

  private drawNnFlow(tSec: number): void {
    const canvas = document.getElementById('nn-flow-canvas') as HTMLCanvasElement | null;
    if (!canvas) return;
    const prepped = this.prepHiDpiCanvas(canvas, 540, 126);
    if (!prepped) return;
    const { ctx, w, h } = prepped;

    ctx.clearRect(0, 0, w, h);

    // Subtle blueprint grid
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.06)';
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 28) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    const topY = 18;
    const botY = h - 38;
    const spanY = Math.max(60, botY - topY);
    const distNodes = (count: number) =>
      Array.from({ length: count }, (_, idx) => topY + (spanY * idx) / Math.max(1, count - 1));

    const layers: { x: number; nodes: number[]; label: string; color: string }[] = [
      { x: 54, nodes: distNodes(4), label: '132D OBS', color: '#38bdf8' },
      { x: w * 0.34, nodes: distNodes(5), label: '128 ELU', color: '#34d399' },
      { x: w * 0.56, nodes: distNodes(5), label: '128 ELU', color: '#34d399' },
      { x: w * 0.77, nodes: distNodes(3), label: '18D q_des', color: '#a78bfa' },
    ];

    // Draw synapses & moving signal pulses between MLP layers
    for (let l = 0; l < layers.length - 1; l++) {
      const a = layers[l];
      const b = layers[l + 1];
      for (let i = 0; i < a.nodes.length; i++) {
        for (let j = 0; j < b.nodes.length; j++) {
          if ((i + j) % 2 !== 0 && l > 0) continue;
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(a.x, a.nodes[i]);
          ctx.lineTo(b.x, b.nodes[j]);
          ctx.stroke();

          const phase = (tSec * 1.15 + l * 0.28 + i * 0.17 + j * 0.13) % 1.0;
          const px = a.x + (b.x - a.x) * phase;
          const py = a.nodes[i] + (b.nodes[j] - a.nodes[i]) * phase;
          ctx.fillStyle = a.color;
          ctx.beginPath();
          ctx.arc(px, py, 1.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Output -> BAM Loop Box -> Feedback arrow under layers to Obs
    const midNodeY = topY + spanY * 0.5;
    const bamX = w - 98;
    const bamY = midNodeY - 26;
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(layers[3].x + 8, midNodeY);
    ctx.lineTo(bamX, midNodeY);
    ctx.stroke();

    ctx.fillStyle = 'rgba(245, 158, 11, 0.16)';
    ctx.beginPath();
    ctx.roundRect(bamX, bamY, 86, 52, 7);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#fbbf24';
    ctx.font = 'bold 9.5px ui-monospace, monospace';
    ctx.fillText('200Hz BAM', bamX + 12, bamY + 20);
    ctx.fillStyle = '#fde68a';
    ctx.font = 'bold 8.5px ui-monospace, monospace';
    ctx.fillText('V_eff + ≤2.94Nm', bamX + 4, bamY + 36);

    // Feedback trace back along bottom
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.55)';
    ctx.setLineDash([4, 4]);
    ctx.lineDashOffset = -tSec * 24;
    ctx.beginPath();
    ctx.moveTo(bamX + 43, bamY + 52);
    ctx.lineTo(bamX + 43, h - 7);
    ctx.lineTo(layers[0].x, h - 7);
    ctx.lineTo(layers[0].x, botY + 6);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw nodes & input tags
    const inTags = ['IMU', '18J', '63ToF', 'CLK'];
    layers.forEach((layer, lIdx) => {
      layer.nodes.forEach((ny, nIdx) => {
        ctx.fillStyle = '#0f172a';
        ctx.strokeStyle = layer.color;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(layer.x, ny, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        if (lIdx === 0) {
          ctx.fillStyle = '#cbd5e1';
          ctx.font = 'bold 8.5px ui-monospace, monospace';
          ctx.fillText(inTags[nIdx], 8, ny + 3);
        }
      });
      ctx.textAlign = 'center';
      ctx.fillStyle = layer.color;
      ctx.font = 'bold 9px ui-monospace, monospace';
      ctx.fillText(layer.label, layer.x, h - 20);
      ctx.textAlign = 'left';
    });
  }

  private drawRlCompare(tSec: number): void {
    const canvas = document.getElementById('rl-compare-canvas') as HTMLCanvasElement | null;
    if (!canvas) return;
    const prepped = this.prepHiDpiCanvas(canvas, 580, 242);
    if (!prepped) return;
    const { ctx, w, h } = prepped;

    ctx.clearRect(0, 0, w, h);

    // Dark studio blueprint grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1;
    for (let gx = 0; gx < w; gx += 24) {
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
    }
    for (let gy = 0; gy < h; gy += 24) {
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }

    // Center divider
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(w / 2, 8);
    ctx.lineTo(w / 2, h - 8);
    ctx.stroke();

    const u = (tSec * 0.30) % 1.0;
    const scopeH = 52;
    const groundY = h - scopeH - 14;
    const stepH = 30;

    const drawHexapodLeg = (
      hipX: number,
      hipY: number,
      footX: number,
      footY: number,
      color: string,
      hotKnee = false
    ) => {
      const midX = (hipX + footX) * 0.5 + 8;
      const midY = Math.min(hipY, footY) - 18;
      ctx.strokeStyle = color;
      ctx.lineWidth = 3.2;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(hipX, hipY);
      ctx.lineTo(midX, midY);
      ctx.lineTo(footX, footY);
      ctx.stroke();

      ctx.fillStyle = hotKnee ? '#ef4444' : '#e2e8f0';
      ctx.beginPath();
      ctx.arc(midX, midY, hotKnee ? 3.8 : 2.6, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(footX, footY, 3.0, 0, Math.PI * 2);
      ctx.fill();
    };

    const drawStepBlock = (ox: number, stepX: number, pw: number) => {
      ctx.fillStyle = '#334155';
      ctx.fillRect(ox, groundY, pw, 6);
      ctx.fillStyle = '#475569';
      ctx.fillRect(stepX, groundY - stepH, ox + pw - stepX, stepH);
      // Hazard nosing lip on step edge
      ctx.fillStyle = '#eab308';
      ctx.fillRect(stepX, groundY - stepH, 8, 4);
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(stepX + 4, groundY - stepH, 4, 4);
    };

    const drawOscilloscope = (ox: number, pw: number, isGood: boolean) => {
      const sy = h - scopeH + 2;
      ctx.fillStyle = '#020617';
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
      ctx.lineWidth = 1;
      ctx.fillRect(ox, sy, pw, scopeH - 8);
      ctx.strokeRect(ox, sy, pw, scopeH - 8);

      ctx.strokeStyle = isGood ? '#38bdf8' : '#ef4444';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i <= 40; i++) {
        const frac = i / 40;
        const px = ox + 4 + frac * (pw - 8);
        const phase = (u - (1 - frac) * 0.4 + 1) % 1;
        let vNorm = 0.85;
        if (isGood) {
          vNorm = 0.78 - 0.14 * Math.sin(phase * Math.PI * 4) * 0.5;
        } else {
          vNorm = phase > 0.45 ? 0.18 + Math.sin(phase * 40) * 0.08 : 0.85;
        }
        const py = sy + (1 - vNorm) * (scopeH - 22) + 8;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.fillStyle = isGood ? '#34d399' : '#f87171';
      ctx.font = 'bold 8.5px ui-monospace, monospace';
      ctx.fillText(isGood ? 'V_eff 11.45–11.83V · τ≤1.9Nm' : 'V_eff CRASH 9.1V · τ SATURATED', ox + 6, sy + 11);
    };

    // --- LEFT: WITHOUT WIREDWHITE (NAIVE POLICY) ---
    {
      const ox = 12;
      const pw = w / 2 - 22;
      const stepX = ox + pw * 0.56;

      ctx.fillStyle = '#f87171';
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText('IDEAL MOTORS (Naive RL)', ox, 16);

      drawStepBlock(ox, stepX, pw);

      const prog = Math.min(1.0, u / 0.45);
      const stalled = u > 0.48;
      const stallShake = stalled ? Math.sin(tSec * 30) * 2.0 : 0;
      const sagDrop = stalled ? Math.min(11, (u - 0.48) * 38) : 0;
      const bodyX = ox + 42 + prog * (pw * 0.25) + stallShake;
      const bodyY = groundY - 36 + sagDrop;

      // Body + visor
      ctx.fillStyle = '#334155';
      ctx.beginPath();
      ctx.roundRect(bodyX - 24, bodyY - 8, 48, 13, 4);
      ctx.fill();
      ctx.fillStyle = '#ef4444';
      ctx.fillRect(bodyX + 19, bodyY - 5, 5, 5);

      const frontFootX = Math.min(stepX - 2, bodyX + 34);
      const frontFootY = stalled ? groundY - 7 : groundY - Math.max(0, Math.sin(u * 12) * 11);
      drawHexapodLeg(bodyX + 18, bodyY + 4, frontFootX, frontFootY, '#ef4444', stalled);
      drawHexapodLeg(bodyX, bodyY + 4, bodyX + 2, groundY, '#fb7185', stalled);
      drawHexapodLeg(bodyX - 18, bodyY + 4, bodyX - 30, groundY, '#64748b', false);

      if (stalled) {
        const sparkR = 5 + ((tSec * 22) % 9);
        ctx.strokeStyle = 'rgba(239, 68, 68, 0.75)';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(stepX, groundY - 8, sparkR, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle = stalled ? 'rgba(220,38,38,0.22)' : 'rgba(148,163,184,0.12)';
      ctx.fillRect(ox, 22, 160, 17);
      ctx.fillStyle = stalled ? '#fca5a5' : '#94a3b8';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText(stalled ? 'V_eff: 9.1V BROWNOUT' : 'Assumed: 12.0V Flat', ox + 6, 34);

      drawOscilloscope(ox, pw, false);
    }

    // --- RIGHT: WITH WIREDWHITE BAM ---
    {
      const ox = w / 2 + 12;
      const pw = w / 2 - 22;
      const stepX = ox + pw * 0.48;

      ctx.fillStyle = '#34d399';
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText('WITH BAM ACTUATORS (200Hz)', ox, 16);

      drawStepBlock(ox, stepX, pw);

      const surfY = (fx: number) => (fx >= stepX ? groundY - stepH : groundY);
      const stepRampY = (fx: number) => {
        if (fx >= stepX + 4) return groundY - stepH;
        if (fx <= stepX - 14) return groundY;
        const t = (fx - (stepX - 14)) / 18;
        return groundY - stepH * (t * t * (3 - 2 * t));
      };
      const swingArc = (fx: number) => {
        const d = Math.abs(fx - stepX);
        if (d < 24) return Math.cos((d / 24) * Math.PI * 0.5) * 18;
        return Math.max(0, Math.sin(u * Math.PI * 6 + fx * 0.05)) * 4;
      };

      const bodyX = ox + 40 + u * (pw * 0.52);
      const fX = bodyX + 32;
      const mX = bodyX + 2;
      const rX = bodyX - 28;
      const bodySurf = 0.5 * (stepRampY(fX) + stepRampY(rX));
      const bodyY = bodySurf - 36;

      // ToF Fan Laser Rays scanning the step ahead
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
      ctx.lineWidth = 1;
      for (const ang of [-0.15, 0.08, 0.32, 0.56]) {
        const hitX = Math.min(ox + pw - 4, bodyX + 68);
        const hitY = Math.min(groundY, bodyY + Math.tan(ang) * 44);
        ctx.beginPath();
        ctx.moveTo(bodyX + 24, bodyY - 2);
        ctx.lineTo(hitX, hitY);
        ctx.stroke();
      }

      // Body + cyan visor
      ctx.fillStyle = '#1e293b';
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect(bodyX - 24, bodyY - 8, 48, 13, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#38bdf8';
      ctx.fillRect(bodyX + 19, bodyY - 5, 5, 5);

      const fY = Math.min(surfY(fX), stepRampY(fX) - swingArc(fX));
      const mY = Math.min(surfY(mX), stepRampY(mX) - swingArc(mX));
      const rY = Math.min(surfY(rX), stepRampY(rX) - swingArc(rX));

      drawHexapodLeg(bodyX + 18, bodyY + 4, fX, fY, '#38bdf8');
      drawHexapodLeg(bodyX, bodyY + 4, mX, mY, '#22d3ee');
      drawHexapodLeg(bodyX - 18, bodyY + 4, rX, rY, '#34d399');

      const vLive = 11.83 - (u > 0.30 && u < 0.75 ? 0.36 : 0.07);
      ctx.fillStyle = 'rgba(5,150,105,0.20)';
      ctx.fillRect(ox, 22, 184, 17);
      ctx.fillStyle = '#6ee7b7';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.fillText(`V_eff: ${vLive.toFixed(2)}V · CLIMB OK`, ox + 6, 34);

      drawOscilloscope(ox, pw, true);
    }
  }

  private bindManualThumbs(): void {
    const mainImg = document.getElementById('manual-main-img') as HTMLImageElement | null;
    const captionEl = document.getElementById('manual-caption');
    const thumbs = Array.from(document.querySelectorAll<HTMLElement>('.manual-thumb'));
    thumbs.forEach((t) => {
      t.addEventListener('click', () => {
        thumbs.forEach((x) => x.classList.remove('active'));
        t.classList.add('active');
        const src = t.dataset.src;
        const cap = t.dataset.caption;
        if (mainImg && src) {
          mainImg.src = src;
          if (cap) mainImg.dataset.caption = cap;
        }
        if (captionEl && cap) captionEl.textContent = cap;
      });
    });
  }

  private toggleNotes(): void {
    this.notesVisible = !this.notesVisible;
    document.body.classList.toggle('show-notes', this.notesVisible);
    const btn = document.getElementById('btn-notes');
    if (btn) btn.classList.toggle('active', this.notesVisible);
  }

  public next(): void {
    if (this.currentIdx < this.slides.length - 1) {
      this.goToSlide(this.currentIdx + 1);
    }
  }

  public prev(): void {
    if (this.currentIdx > 0) {
      this.goToSlide(this.currentIdx - 1);
    }
  }

  public goToSlide(idx: number): void {
    const clamped = Math.max(0, Math.min(this.slides.length - 1, idx));
    this.currentIdx = clamped;

    this.slides.forEach((s, i) => {
      const isAct = i === clamped;
      s.classList.toggle('active', isAct);
      if (isAct) {
        s.classList.remove('animate-in');
        void s.offsetWidth;
        s.classList.add('animate-in');
        this.animateCounters(s);
      }
    });
    this.navPills.forEach((p, i) => {
      p.classList.toggle('active', i === clamped);
    });

    const counter = document.getElementById('slide-counter');
    if (counter) counter.textContent = `${clamped + 1} / ${this.slides.length}`;

    const prog = document.getElementById('deck-progress-fill');
    if (prog) prog.style.width = `${((clamped + 1) / this.slides.length) * 100}%`;

    if (clamped === 3 && !this.cadInitialized) {
      this.initCadViewer();
    }
    if (clamped === 4 && !this.simLoaded) {
      const iframe = document.getElementById('sim-frame') as HTMLIFrameElement | null;
      if (iframe) {
        iframe.src = '/index.html';
        this.simLoaded = true;
      }
    }
    if (clamped === 5) {
      this.triggerVerificationRings();
    }
  }

  private async initCadViewer(): Promise<void> {
    this.cadInitialized = true;
    const host = document.getElementById('cad-viewer-host');
    const status = document.getElementById('cad-load-status');
    if (!host) return;

    const w = Math.max(320, host.clientWidth);
    const h = Math.max(240, host.clientHeight);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xeef2f7);

    const camera = new THREE.PerspectiveCamera(40, w / h, 0.01, 20);
    camera.position.set(0.54, 0.34, 0.58);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(w, h);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    host.appendChild(renderer.domElement);

    try {
      const pmrem = new THREE.PMREMGenerator(renderer);
      const room = new RoomEnvironment();
      scene.environment = pmrem.fromScene(room).texture;
      room.dispose();
      pmrem.dispose();
    } catch {
      // Fallback lights below cover shading
    }

    const dirLight = new THREE.DirectionalLight(0xffffff, 1.8);
    dirLight.position.set(1.5, 2.5, 1.5);
    scene.add(dirLight);
    scene.add(new THREE.HemisphereLight(0xe2e8f0, 0x94a3b8, 0.7));

    const grid = new THREE.GridHelper(1.4, 20, 0x94a3b8, 0xcbd5e1);
    grid.position.y = -0.055;
    scene.add(grid);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 0.25;
    controls.maxDistance = 2.0;
    controls.autoRotate = this.autoSpin;
    controls.autoRotateSpeed = 1.5;
    controls.target.set(0, 0.01, 0);

    this.cadCamera = camera;
    this.cadRenderer = renderer;
    this.cadControls = controls;

    // Cancel camera tween when user manually drags/zooms
    controls.addEventListener('start', () => {
      this.cadTargetPos = null;
      this.cadTargetLook = null;
    });

    const resize = () => {
      if (!host || !this.cadRenderer || !this.cadCamera) return;
      const nw = Math.max(320, host.clientWidth);
      const nh = Math.max(240, host.clientHeight);
      this.cadCamera.aspect = nw / nh;
      this.cadCamera.updateProjectionMatrix();
      this.cadRenderer.setSize(nw, nh);
    };
    new ResizeObserver(resize).observe(host);

    const tick = () => {
      requestAnimationFrame(tick);
      if (this.currentIdx !== 3) return;
      if (this.cadTargetPos && this.cadTargetLook && this.cadControls) {
        camera.position.lerp(this.cadTargetPos, 0.12);
        this.cadControls.target.lerp(this.cadTargetLook, 0.12);
        if (camera.position.distanceTo(this.cadTargetPos) < 0.005) {
          this.cadTargetPos = null;
          this.cadTargetLook = null;
        }
      }
      controls.update();
      renderer.render(scene, camera);
    };
    tick();

    const explodeSlider = document.getElementById('cad-explode-slider') as HTMLInputElement | null;
    const explodeVal = document.getElementById('cad-explode-val');
    explodeSlider?.addEventListener('input', () => {
      const frac = parseFloat(explodeSlider.value) / 100.0;
      if (explodeVal) explodeVal.textContent = `${explodeSlider.value}%`;
      for (const p of this.explodeParts) {
        p.obj.position.copy(p.basePos).addScaledVector(p.localDelta, frac);
      }
    });

    const spinBtn = document.getElementById('btn-cad-spin');
    spinBtn?.addEventListener('click', () => {
      this.autoSpin = !this.autoSpin;
      controls.autoRotate = this.autoSpin;
      spinBtn.classList.toggle('active', this.autoSpin);
    });

    // Camera Presets (CAD +X = Front Visor, +Y = Up after rotation.x = -PI/2)
    const camPresets: Record<string, CadCamPreset> = {
      hero: { pos: new THREE.Vector3(0.54, 0.34, 0.58), target: new THREE.Vector3(0, 0.01, 0), explode: 0 },
      visor: { pos: new THREE.Vector3(0.46, 0.14, 0.12), target: new THREE.Vector3(0.06, 0.01, 0), explode: 0 },
      top: { pos: new THREE.Vector3(0.02, 0.64, 0.12), target: new THREE.Vector3(0, 0.02, 0), explode: 35 },
      lipo: { pos: new THREE.Vector3(-0.44, 0.24, 0.42), target: new THREE.Vector3(0, 0.01, 0), explode: 50 },
      explode: { pos: new THREE.Vector3(0.64, 0.42, 0.68), target: new THREE.Vector3(0, 0.03, 0), explode: 65 },
    };

    const camBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.cad-cam-btn'));
    camBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.preset || 'hero';
        const p = camPresets[key];
        if (!p) return;
        camBtns.forEach((b) => b.classList.toggle('active', b === btn));
        this.cadTargetPos = p.pos.clone();
        this.cadTargetLook = p.target.clone();
        this.autoSpin = key === 'hero' || key === 'explode';
        controls.autoRotate = this.autoSpin;
        spinBtn?.classList.toggle('active', this.autoSpin);
        if (explodeSlider && p.explode !== undefined) {
          explodeSlider.value = String(p.explode);
          explodeSlider.dispatchEvent(new Event('input'));
        }
      });
    });

    document.getElementById('btn-cad-reset')?.addEventListener('click', () => {
      camBtns[0]?.click();
    });

    try {
      const loader = new GLTFLoader();
      const gltf = await loader.loadAsync('/assets/presentation/hexapod_compact_assembly.glb');
      const root = gltf.scene;
      // CAD GLB Z-up ekseninden Three.js Y-up eksenine dik duruşa çevir (+X = Ön Vizör)
      root.rotation.x = -Math.PI / 2;
      root.updateMatrixWorld(true);

      const box0 = new THREE.Box3().setFromObject(root);
      const size = box0.getSize(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z);
      const scale = maxDim > 2.0 ? 0.001 : 1.0;
      root.scale.setScalar(scale);
      root.updateMatrixWorld(true);

      const box = new THREE.Box3().setFromObject(root);
      const center = box.getCenter(new THREE.Vector3());
      root.position.set(-center.x, -box.min.y - 0.055, -center.z);
      root.updateMatrixWorld(true);
      scene.add(root);

      const modelBox = new THREE.Box3().setFromObject(root);
      const modelCenter = modelBox.getCenter(new THREE.Vector3());
      const tmpBox = new THREE.Box3();
      const tmpCenter = new THREE.Vector3();
      root.traverse((child) => {
        if ((child as THREE.Mesh).isMesh) {
          tmpBox.setFromObject(child);
          tmpBox.getCenter(tmpCenter);
          const worldDir = tmpCenter.clone().sub(modelCenter);
          if (worldDir.lengthSq() < 1e-6) worldDir.set(0, 1, 0);
          else worldDir.normalize();

          const p0World = tmpCenter.clone();
          const p1World = tmpCenter.clone().addScaledVector(worldDir, 0.16);
          const parent = child.parent;
          const p0Local = parent ? parent.worldToLocal(p0World) : p0World;
          const p1Local = parent ? parent.worldToLocal(p1World) : p1World;

          this.explodeParts.push({
            obj: child,
            basePos: child.position.clone(),
            localDelta: p1Local.sub(p0Local),
          });
        }
      });
      if (status) status.style.display = 'none';
    } catch (err) {
      if (status) status.textContent = 'CAD GLB could not be loaded.';
      console.error('[Presentation CAD]', err);
    }
  }
}

new EngineeringDeck();
