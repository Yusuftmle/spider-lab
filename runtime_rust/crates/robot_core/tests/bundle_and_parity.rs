//! SealedBundle boot gate and tampering rejection tests in robot_core.

use std::path::PathBuf;

use robot_core::bundle::compute_file_sha256;
use robot_core::policy::{PolicyError, canonical_json_sha256};
use robot_core::{BootGateError, JsonMlpRunner, PolicyRunner, SealedBundle};

fn copy_dir_recursive(src: &std::path::Path, dst: &std::path::Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let target = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir_recursive(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn sealed_bundle_loads_hexapod_compact_and_rejects_tampering() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src_release = manifest_dir
        .join("../../..")
        .join("robots/bundles/hexapod_compact/release");
    if !src_release.join("bundle.seal.json").exists() {
        return;
    }

    let bundle = SealedBundle::load(&src_release).expect("sealed hexapod_compact must load");
    assert_eq!(bundle.robot_spec.num_dof(), 18);
    let walk = bundle.policies.get("walk").expect("walk policy present");
    let mut runner = JsonMlpRunner::from_artifact(walk, Some(&bundle.robot_hash)).unwrap();
    let obs = vec![0.0_f32; runner.obs_len()];
    let act = runner.forward(&obs).unwrap();
    assert_eq!(act.len(), 18);

    // Negative test: tamper with PHYSICS_REPORT.json -> must fail with BootGateError!
    let tmp = tempfile::tempdir().unwrap();
    copy_dir_recursive(&src_release, tmp.path());
    let phys_p = tmp.path().join("physics/PHYSICS_REPORT.json");
    let tampered = std::fs::read_to_string(&phys_p)
        .unwrap()
        .replace("\"all_passed\": true", "\"all_passed\": false");
    std::fs::write(&phys_p, tampered).unwrap();

    let err = SealedBundle::load(tmp.path()).unwrap_err();
    assert!(
        matches!(err, BootGateError::FileHashMismatch { .. } | BootGateError::PhysicsNotPassed(_)),
        "unexpected error: {err:?}"
    );
}

#[test]
fn sealed_bundle_rejects_tampered_non_file_seal_field_and_tampered_weights() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src_release = manifest_dir
        .join("../../..")
        .join("robots/bundles/hexapod_compact/release");
    if !src_release.join("bundle.seal.json").exists() {
        return;
    }

    // Also verify hexapod_pi5 loads cleanly if present
    let pi5_release = manifest_dir
        .join("../../..")
        .join("robots/bundles/hexapod_pi5/release");
    if pi5_release.join("bundle.seal.json").exists() {
        let pi5_bundle = SealedBundle::load(&pi5_release).expect("hexapod_pi5 must load");
        assert_eq!(pi5_bundle.robot_spec.num_dof(), 18);
    }

    // 1. Tamper non-file field in bundle.seal.json without updating bundle_sha256 -> BundleHashMismatch
    let tmp1 = tempfile::tempdir().unwrap();
    copy_dir_recursive(&src_release, tmp1.path());
    let seal_p1 = tmp1.path().join("bundle.seal.json");
    let mut seal_v1: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&seal_p1).unwrap()).unwrap();
    seal_v1["parts"]["01_CH_LOWER"]["declared_material"] = serde_json::json!("PLA");
    std::fs::write(&seal_p1, serde_json::to_string_pretty(&seal_v1).unwrap()).unwrap();
    let err1 = SealedBundle::load(tmp1.path()).unwrap_err();
    assert!(
        matches!(err1, BootGateError::BundleHashMismatch { .. }),
        "expected BundleHashMismatch, got {err1:?}"
    );

    // 2. Tamper policy weights even after recomputing file sha256 + bundle_sha256 -> WeightsHashMismatch
    let tmp2 = tempfile::tempdir().unwrap();
    copy_dir_recursive(&src_release, tmp2.path());
    let pol_p = tmp2.path().join("policies/walk.json");
    let mut pol_v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pol_p).unwrap()).unwrap();
    pol_v["weights"]["layer_0_b"][0] = serde_json::json!(0.42);
    std::fs::write(&pol_p, serde_json::to_string_pretty(&pol_v).unwrap()).unwrap();

    let new_pol_sha = compute_file_sha256(&pol_p).unwrap();
    let seal_p2 = tmp2.path().join("bundle.seal.json");
    let mut seal_v2: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&seal_p2).unwrap()).unwrap();
    seal_v2["policies"][0]["sha256"] = serde_json::json!(new_pol_sha);
    seal_v2.as_object_mut().unwrap().remove("bundle_sha256");
    let new_bundle_sha = canonical_json_sha256(&seal_v2).unwrap();
    seal_v2["bundle_sha256"] = serde_json::json!(new_bundle_sha);
    std::fs::write(&seal_p2, serde_json::to_string_pretty(&seal_v2).unwrap()).unwrap();

    let err2 = SealedBundle::load(tmp2.path()).unwrap_err();
    assert!(
        matches!(
            err2,
            BootGateError::PolicyGate(PolicyError::WeightsHashMismatch { .. })
        ),
        "expected WeightsHashMismatch, got {err2:?}"
    );

    // 3. PHYSICS_REPORT.json missing model_xml_sha256 even if re-hashed in seal -> PhysicsNotPassed
    let tmp3 = tempfile::tempdir().unwrap();
    copy_dir_recursive(&src_release, tmp3.path());
    let phys_p3 = tmp3.path().join("physics/PHYSICS_REPORT.json");
    let mut phys_v3: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&phys_p3).unwrap()).unwrap();
    phys_v3.as_object_mut().unwrap().remove("model_xml_sha256");
    std::fs::write(&phys_p3, serde_json::to_string_pretty(&phys_v3).unwrap()).unwrap();
    let new_phys_sha3 = compute_file_sha256(&phys_p3).unwrap();
    let seal_p3 = tmp3.path().join("bundle.seal.json");
    let mut seal_v3: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&seal_p3).unwrap()).unwrap();
    seal_v3["physics_report_sha256"] = serde_json::json!(new_phys_sha3);
    seal_v3.as_object_mut().unwrap().remove("bundle_sha256");
    let new_bundle_sha3 = canonical_json_sha256(&seal_v3).unwrap();
    seal_v3["bundle_sha256"] = serde_json::json!(new_bundle_sha3);
    std::fs::write(&seal_p3, serde_json::to_string_pretty(&seal_v3).unwrap()).unwrap();

    let err3 = SealedBundle::load(tmp3.path()).unwrap_err();
    assert!(
        matches!(err3, BootGateError::PhysicsNotPassed(_)),
        "expected PhysicsNotPassed, got {err3:?}"
    );

    // 4. Unknown field in bundle.seal.json -> MalformedSeal (deny_unknown_fields)
    let tmp4 = tempfile::tempdir().unwrap();
    copy_dir_recursive(&src_release, tmp4.path());
    let seal_p4 = tmp4.path().join("bundle.seal.json");
    let mut seal_v4: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&seal_p4).unwrap()).unwrap();
    seal_v4["unexpected_extra"] = serde_json::json!(true);
    std::fs::write(&seal_p4, serde_json::to_string_pretty(&seal_v4).unwrap()).unwrap();
    let err4 = SealedBundle::load(tmp4.path()).unwrap_err();
    assert!(
        matches!(err4, BootGateError::MalformedSeal(_)),
        "expected MalformedSeal, got {err4:?}"
    );
}
