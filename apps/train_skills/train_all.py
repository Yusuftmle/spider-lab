"""
Spider Multi-Skill Batch Training CLI
Tüm örümcek yeteneklerini (Walk, Prowl, Threat, Righting) eğitir ve Web Demo için dışa aktarır.
"""

from __future__ import annotations
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from packages.core.validator import load_robot_spec
from packages.core.types import ObsTermSpec
from packages.algos.motion_engine.trainer import MultiSkillTrainer


def main():
    print("\n" + "=" * 65)
    print("  [SPIDER LAB] MULTI-SKILL MOTION ENGINE (MICRODUCK STANDARD)")
    print("=" * 65)

    robot_dir = WORKSPACE_ROOT / "robots" / "octopod_8leg"
    robot_yaml = robot_dir / "robot.yaml"
    model_xml = robot_dir / "model.xml"

    robot_spec = load_robot_spec(robot_yaml)
    num_dof = robot_spec.num_dof

    # Unified 86D Shared Observation Contract
    obs_spec = [
        ObsTermSpec("base_ang_vel", 3, scale=0.25, clip=5.0),
        ObsTermSpec("projected_gravity", 3),
        ObsTermSpec("command_vel", 3),
        ObsTermSpec("command_pose", 4),  # [body_height, pitch, roll, posture_mode]
        ObsTermSpec("joint_pos_rel", num_dof),
        ObsTermSpec("joint_vel", num_dof, scale=0.05),
        ObsTermSpec("last_action", num_dof),
        ObsTermSpec("gait_phase", 2, real_sensor={"type": "software_clock", "frequency_hz": 1.5}),
    ]

    total_dim = sum(t.dim for t in obs_spec)
    print(f"Robot: {robot_spec.name} | Eklemler: {num_dof} DOF")
    print(f"Paylaşımlı Gözlem Boyutu: {total_dim}D (Hot-swappable across all skills)\n")

    trainer = MultiSkillTrainer(robot_spec, model_xml, obs_spec)

    skills = [
        {
            "mode": "walk",
            "kind": "perpetual",
            "duration_s": None,
            "desc": "Avcı Yürüyüşü: Hızlı, dengeli ve çevik tetrapod yürüyüş",
            "file": "policy_walk.json",
        },
        {
            "mode": "prowl",
            "kind": "perpetual",
            "duration_s": None,
            "desc": "Pusu Modu: Yere sıfır alçak gövde, dışa yayvan sessiz sürünüş",
            "file": "policy_prowl.json",
        },
        {
            "mode": "threat",
            "kind": "episodic",
            "duration_s": 3.5,
            "desc": "Tehdit Duruşu: Ön 2 bacağı havaya kaldırıp savunan tarantula duruşu",
            "file": "policy_threat.json",
        },
        {
            "mode": "self_righting",
            "kind": "episodic",
            "duration_s": 1.5,
            "desc": "Ters Düzelme: Sırtüstü kalınca bacakları iterek ters taklayla kalkma",
            "file": "policy_righting.json",
        },
    ]

    out_dir = WORKSPACE_ROOT / "artifacts" / "policies"
    web_dir = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "policies"

    start_all = time.time()
    for sk in skills:
        t0 = time.time()
        print(f"--> Yetenek Eğitiliyor: [{sk['mode'].upper()}] - {sk['desc']}")
        epochs = 40 if sk["mode"] == "walk" else 25
        n_steps = 3200 if sk["mode"] == "walk" else 1200
        student, normalizer = trainer.train_skill(
            mode=sk["mode"],
            kind=sk["kind"],
            duration_s=sk["duration_s"],
            description=sk["desc"],
            num_epochs=epochs,
            steps=n_steps,
        )

        # Artifact kaydet
        p_artifact = out_dir / sk["file"]
        trainer.export_skill_artifact(
            student=student,
            normalizer=normalizer,
            robot_yaml_path=robot_yaml,
            output_json_path=p_artifact,
            mode=sk["mode"],
            kind=sk["kind"],
            duration_s=sk["duration_s"],
            description=sk["desc"],
        )

        # Web demo klasörüne kopyala
        p_web = web_dir / sk["file"]
        trainer.export_skill_artifact(
            student=student,
            normalizer=normalizer,
            robot_yaml_path=robot_yaml,
            output_json_path=p_web,
            mode=sk["mode"],
            kind=sk["kind"],
            duration_s=sk["duration_s"],
            description=sk["desc"],
        )

        # Eğer varsayılan 'walk' ise ana policy.json olarak da kopyala
        if sk["mode"] == "walk":
            main_web_json = WORKSPACE_ROOT / "apps" / "web_demo" / "public" / "assets" / "policy.json"
            trainer.export_skill_artifact(
                student=student,
                normalizer=normalizer,
                robot_yaml_path=robot_yaml,
                output_json_path=main_web_json,
                mode=sk["mode"],
                kind=sk["kind"],
                duration_s=sk["duration_s"],
                description=sk["desc"],
            )

        dt = time.time() - t0
        print(f"    Tamamlandı! ({dt:.1f}s) -> {sk['file']}\n")

    total_time = time.time() - start_all
    print("=" * 65)
    print(f"Tüm Yetenekler Başarıyla Eğitildi ve Dışa Aktarıldı! ({total_time:.1f}s)")
    print(f"Çıktı Dizini: {web_dir}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
