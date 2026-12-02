//! Fail-closed sealed bundle loader (`bundle.seal.json` + `robot.yaml` + `PHYSICS_REPORT.json` + policies).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::policy::{JsonMlpRunner, PolicyArtifact, PolicyError, canonical_json_sha256};

#[derive(Debug, thiserror::Error)]
pub enum BootGateError {
    #[error("bundle seal missing at {0}")]
    MissingSeal(PathBuf),
    #[error("reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("malformed bundle.seal.json: {0}")]
    MalformedSeal(String),
    #[error("bundle.seal.json self-signature (bundle_sha256) mismatch: expected {expected}, got {actual}")]
    BundleHashMismatch { expected: String, actual: String },
    #[error("file missing from sealed bundle: {0}")]
    MissingSealedFile(PathBuf),
    #[error("SHA-256 mismatch for {path}: expected {expected}, got {actual}")]
    FileHashMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("gate '{gate}' did not PASS (status='{status}')")]
    GateFailed { gate: String, status: String },
    #[error("physics verification failed (all_passed != true) in {0}")]
    PhysicsNotPassed(PathBuf),
    #[error("DfAM / plate contract failed for '{part}': {reason}")]
    DfamContractFailed { part: String, reason: String },
    #[error("invalid robot.yaml: {0}")]
    RobotYamlInvalid(String),
    #[error("policy boot gate failed: {0}")]
    PolicyGate(#[from] PolicyError),
    #[error("robot_hash mismatch in policy {path}: expected {expected}, got {got}")]
    RobotHashMismatch {
        path: String,
        expected: String,
        got: String,
    },
    #[error("dimension mismatch for {what}: expected {expected}, got {got}")]
    DimensionMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("control rate mismatch: robot.yaml={robot_hz} Hz vs policy={policy_hz} Hz")]
    ControlRateMismatch { robot_hz: f64, policy_hz: f64 },
    #[error("policy parity gate failed for {path}: max_abs_diff={max_abs_diff}")]
    ParityFailed { path: String, max_abs_diff: f64 },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JointSpec {
    pub name: String,
    pub limit: [f64; 2],
    pub kp: f64,
    pub kd: f64,
    pub effort_max: f64,
    #[serde(default)]
    pub bus: Option<String>,
    #[serde(default)]
    pub actuator_model: Option<String>,
    #[serde(default)]
    pub servo_id: Option<u8>,
    #[serde(default)]
    pub zero_tick: Option<u16>,
    #[serde(default = "default_dir")]
    pub direction: i8,
}

fn default_dir() -> i8 {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ControlSpec {
    pub physics_dt: f64,
    pub decimation: usize,
}

impl ControlSpec {
    pub fn policy_dt(&self) -> f64 {
        self.physics_dt * (self.decimation as f64)
    }

    pub fn policy_hz(&self) -> f64 {
        1.0 / self.policy_dt()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FrameSpec {
    pub up: String,
    pub forward: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RobotSpec {
    pub name: String,
    pub schema_version: u32,
    pub units: String,
    pub frame: FrameSpec,
    pub joints: Vec<JointSpec>,
    pub default_pose: Vec<f64>,
    pub feet: Vec<String>,
    pub control: ControlSpec,
}

impl RobotSpec {
    pub fn num_dof(&self) -> usize {
        self.joints.len()
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedPartInfo {
    pub qty: u32,
    pub stl_path: String,
    pub stl_sha256: String,
    pub watertight: bool,
    pub min_z_mm: f64,
    pub declared_material: String,
    pub nut_pockets_verified: u32,
    pub nut_pockets_required: u32,
    pub passive_horn_verified: bool,
    pub passive_horn_required: bool,
    pub wire_channels_verified: bool,
    pub wire_channels_required: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedPlateInfo {
    pub print_repeats: u32,
    pub stl_path: String,
    pub stl_sha256: String,
    pub bbox_mm: [f64; 3],
    pub fit_on_bed: bool,
    pub bed_max_xy_mm: f64,
    pub material: String,
    pub parts: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedImageInfo {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedManualInfo {
    pub html_path: String,
    pub html_sha256: String,
    pub md_path: String,
    pub md_sha256: String,
    pub bom_csv_path: String,
    pub bom_csv_sha256: String,
    pub images: Vec<SealedImageInfo>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedPolicyInfo {
    pub slot: String,
    pub path: String,
    pub sha256: String,
    pub robot_hash: String,
    pub obs_len: usize,
    pub action_len: usize,
    pub control_hz: f64,
    pub parity_passed: bool,
    pub max_abs_diff: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleGates {
    pub schema: String,
    pub dfam_material: String,
    pub physics: String,
    pub manual_bom: String,
    pub policy_hash: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleSeal {
    pub schema_version: u32,
    pub robot_id: String,
    pub archetype: String,
    pub blueprint_sha256: String,
    pub robot_yaml_sha256: String,
    pub model_xml_sha256: String,
    pub manifest_sha256: String,
    pub physics_report_sha256: String,
    pub physics_all_passed: bool,
    pub parts: BTreeMap<String, SealedPartInfo>,
    pub plates: BTreeMap<String, SealedPlateInfo>,
    pub manual: SealedManualInfo,
    pub policies: Vec<SealedPolicyInfo>,
    pub gates: BundleGates,
    pub bundle_sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
struct PhysicsReportStub {
    all_passed: bool,
    #[serde(default)]
    model_xml_sha256: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct CadManifestPartStub {
    qty: u32,
}

#[derive(Debug, Clone, Deserialize)]
struct CadManifestStub {
    parts: BTreeMap<String, CadManifestPartStub>,
    plates: BTreeMap<String, serde_json::Value>,
}

pub fn compute_file_sha256(path: &Path) -> Result<String, BootGateError> {
    let bytes = std::fs::read(path).map_err(|source| BootGateError::Io {
        path: path.to_owned(),
        source,
    })?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(format!("sha256:{}", hex::encode(hasher.finalize())))
}

fn verify_file_hash(root: &Path, rel: &str, expected: &str) -> Result<PathBuf, BootGateError> {
    let p = root.join(rel);
    if !p.exists() {
        return Err(BootGateError::MissingSealedFile(p));
    }
    let actual = compute_file_sha256(&p)?;
    if actual != expected {
        return Err(BootGateError::FileHashMismatch {
            path: p,
            expected: expected.to_owned(),
            actual,
        });
    }
    Ok(p)
}

fn is_valid_sha256_str(s: &str) -> bool {
    match s.strip_prefix("sha256:") {
        Some(hex_part) => hex_part.len() == 64 && hex_part.bytes().all(|b| b.is_ascii_hexdigit()),
        None => false,
    }
}

#[derive(Debug, Clone)]
pub struct SealedBundle {
    pub bundle_dir: PathBuf,
    pub seal: BundleSeal,
    pub robot_spec: RobotSpec,
    pub robot_hash: String,
    pub policies: BTreeMap<String, PolicyArtifact>,
}

impl SealedBundle {
    /// Verifies every gate and SHA-256 inside `bundle_dir` before allowing any actuator access.
    pub fn load(bundle_dir: impl AsRef<Path>) -> Result<Self, BootGateError> {
        let dir = bundle_dir.as_ref().to_path_buf();
        let seal_path = dir.join("bundle.seal.json");
        if !seal_path.exists() {
            return Err(BootGateError::MissingSeal(seal_path));
        }
        let seal_raw = std::fs::read_to_string(&seal_path).map_err(|source| BootGateError::Io {
            path: seal_path.clone(),
            source,
        })?;
        let mut seal_val: serde_json::Value =
            serde_json::from_str(&seal_raw).map_err(|e| BootGateError::MalformedSeal(e.to_string()))?;
        let seal: BundleSeal = serde_json::from_value(seal_val.clone())
            .map_err(|e| BootGateError::MalformedSeal(e.to_string()))?;

        if !is_valid_sha256_str(&seal.bundle_sha256) {
            return Err(BootGateError::MalformedSeal(format!(
                "invalid bundle_sha256 format: {}",
                seal.bundle_sha256
            )));
        }
        if !is_valid_sha256_str(&seal.blueprint_sha256) {
            return Err(BootGateError::MalformedSeal(format!(
                "invalid blueprint_sha256 format: {}",
                seal.blueprint_sha256
            )));
        }
        if seal.parts.is_empty() || seal.plates.is_empty() || seal.manual.images.is_empty() {
            return Err(BootGateError::MalformedSeal(
                "bundle.seal.json must contain non-empty parts, plates, and manual.images".into(),
            ));
        }

        let seal_obj = seal_val.as_object_mut().ok_or_else(|| {
            BootGateError::MalformedSeal("bundle.seal.json root must be a JSON object".into())
        })?;
        seal_obj.remove("bundle_sha256");
        let computed_bundle_sha =
            canonical_json_sha256(&seal_val).map_err(BootGateError::MalformedSeal)?;
        if computed_bundle_sha != seal.bundle_sha256 {
            return Err(BootGateError::BundleHashMismatch {
                expected: seal.bundle_sha256.clone(),
                actual: computed_bundle_sha,
            });
        }

        for (gate_name, status) in [
            ("schema", &seal.gates.schema),
            ("dfam_material", &seal.gates.dfam_material),
            ("physics", &seal.gates.physics),
            ("manual_bom", &seal.gates.manual_bom),
            ("policy_hash", &seal.gates.policy_hash),
        ] {
            if status != "PASS" {
                return Err(BootGateError::GateFailed {
                    gate: gate_name.to_owned(),
                    status: status.clone(),
                });
            }
        }

        if !seal.physics_all_passed {
            return Err(BootGateError::PhysicsNotPassed(dir.join("physics/PHYSICS_REPORT.json")));
        }

        let robot_yaml_path = verify_file_hash(&dir, "physics/robot.yaml", &seal.robot_yaml_sha256)?;
        verify_file_hash(&dir, "physics/model.xml", &seal.model_xml_sha256)?;
        let manifest_path = verify_file_hash(&dir, "cad/manifest.json", &seal.manifest_sha256)?;
        let phys_path = verify_file_hash(&dir, "physics/PHYSICS_REPORT.json", &seal.physics_report_sha256)?;

        let manifest_raw = std::fs::read_to_string(&manifest_path).map_err(|source| BootGateError::Io {
            path: manifest_path.clone(),
            source,
        })?;
        let cad_manifest: CadManifestStub = serde_json::from_str(&manifest_raw)
            .map_err(|e| BootGateError::MalformedSeal(format!("cad/manifest.json parse: {e}")))?;
        if seal.parts.len() != cad_manifest.parts.len() || seal.plates.len() != cad_manifest.plates.len() {
            return Err(BootGateError::MalformedSeal(
                "cad/manifest.json part/plate count disagrees with bundle.seal.json".into(),
            ));
        }
        for (pname, pinfo) in &seal.parts {
            match cad_manifest.parts.get(pname) {
                Some(mp) if mp.qty == pinfo.qty => {}
                Some(mp) => {
                    return Err(BootGateError::DfamContractFailed {
                        part: pname.clone(),
                        reason: format!("qty mismatch: seal={} vs manifest={}", pinfo.qty, mp.qty),
                    });
                }
                None => {
                    return Err(BootGateError::DfamContractFailed {
                        part: pname.clone(),
                        reason: "missing from cad/manifest.json".into(),
                    });
                }
            }
        }
        for pl_name in seal.plates.keys() {
            if !cad_manifest.plates.contains_key(pl_name) {
                return Err(BootGateError::DfamContractFailed {
                    part: pl_name.clone(),
                    reason: "plate missing from cad/manifest.json".into(),
                });
            }
        }

        let phys_raw = std::fs::read_to_string(&phys_path).map_err(|source| BootGateError::Io {
            path: phys_path.clone(),
            source,
        })?;
        let phys: PhysicsReportStub = serde_json::from_str(&phys_raw)
            .map_err(|e| BootGateError::MalformedSeal(format!("PHYSICS_REPORT.json parse: {e}")))?;
        if !phys.all_passed || phys.model_xml_sha256.as_deref() != Some(seal.model_xml_sha256.as_str()) {
            return Err(BootGateError::PhysicsNotPassed(phys_path));
        }

        // Verify all CAD parts & plates
        for (pname, pinfo) in &seal.parts {
            verify_file_hash(&dir, &pinfo.stl_path, &pinfo.stl_sha256)?;
            if !pinfo.watertight {
                return Err(BootGateError::DfamContractFailed {
                    part: pname.clone(),
                    reason: "not watertight".into(),
                });
            }
            if pinfo.min_z_mm.abs() > 0.05 {
                return Err(BootGateError::DfamContractFailed {
                    part: pname.clone(),
                    reason: format!("min_z_mm={} != 0.0", pinfo.min_z_mm),
                });
            }
            if pinfo.nut_pockets_verified < pinfo.nut_pockets_required {
                return Err(BootGateError::DfamContractFailed {
                    part: pname.clone(),
                    reason: "missing M3 nut pockets".into(),
                });
            }
            if pinfo.passive_horn_required && !pinfo.passive_horn_verified {
                return Err(BootGateError::DfamContractFailed {
                    part: pname.clone(),
                    reason: "missing Passive_Horn_01 pocket".into(),
                });
            }
            if pinfo.wire_channels_required && !pinfo.wire_channels_verified {
                return Err(BootGateError::DfamContractFailed {
                    part: pname.clone(),
                    reason: "missing wire channel".into(),
                });
            }
        }
        for (pl_name, pl_info) in &seal.plates {
            verify_file_hash(&dir, &pl_info.stl_path, &pl_info.stl_sha256)?;
            if !pl_info.fit_on_bed {
                return Err(BootGateError::DfamContractFailed {
                    part: pl_name.clone(),
                    reason: "exceeds print bed bounds".into(),
                });
            }
        }

        // Verify manual & BOM & images
        verify_file_hash(&dir, &seal.manual.html_path, &seal.manual.html_sha256)?;
        verify_file_hash(&dir, &seal.manual.md_path, &seal.manual.md_sha256)?;
        verify_file_hash(&dir, &seal.manual.bom_csv_path, &seal.manual.bom_csv_sha256)?;
        for img in &seal.manual.images {
            verify_file_hash(&dir, &img.path, &img.sha256)?;
        }

        // Load robot.yaml
        let robot_yaml_raw = std::fs::read_to_string(&robot_yaml_path).map_err(|source| BootGateError::Io {
            path: robot_yaml_path.clone(),
            source,
        })?;
        let robot_spec: RobotSpec = serde_yaml::from_str(&robot_yaml_raw)
            .map_err(|e| BootGateError::RobotYamlInvalid(e.to_string()))?;
        if robot_spec.name != seal.robot_id {
            return Err(BootGateError::RobotYamlInvalid(format!(
                "robot_id mismatch: seal='{}' vs robot.yaml='{}'",
                seal.robot_id, robot_spec.name
            )));
        }
        if robot_spec.joints.is_empty() {
            return Err(BootGateError::RobotYamlInvalid("joints cannot be empty".into()));
        }
        if robot_spec.default_pose.len() != robot_spec.num_dof() {
            return Err(BootGateError::DimensionMismatch {
                what: "default_pose",
                expected: robot_spec.num_dof(),
                got: robot_spec.default_pose.len(),
            });
        }

        if seal.policies.is_empty() {
            return Err(BootGateError::MalformedSeal("bundle contains no policies".into()));
        }

        let dummy_obs_input = crate::obs::ObservationInput {
            base_ang_vel: [0.0; 3],
            projected_gravity: [0.0, 0.0, -1.0],
            cmd_vel: [0.0; 3],
            cmd_pose: [0.0; 4],
            joint_pos: robot_spec.default_pose.clone(),
            joint_vel: vec![0.0; robot_spec.num_dof()],
            last_action: vec![0.0; robot_spec.num_dof()],
            time_s: 0.0,
            elevation_grid: None,
        };

        let mut policies = BTreeMap::new();
        for pol in &seal.policies {
            if policies.contains_key(&pol.slot) {
                return Err(BootGateError::MalformedSeal(format!(
                    "duplicate policy slot: {}",
                    pol.slot
                )));
            }
            let pol_path = verify_file_hash(&dir, &pol.path, &pol.sha256)?;
            if pol.robot_hash != seal.robot_yaml_sha256 {
                return Err(BootGateError::RobotHashMismatch {
                    path: pol.path.clone(),
                    expected: seal.robot_yaml_sha256.clone(),
                    got: pol.robot_hash.clone(),
                });
            }
            if !pol.parity_passed
                || !pol.max_abs_diff.is_finite()
                || pol.max_abs_diff < 0.0
                || pol.max_abs_diff >= 1e-5
            {
                return Err(BootGateError::ParityFailed {
                    path: pol.path.clone(),
                    max_abs_diff: pol.max_abs_diff,
                });
            }
            let art_raw = std::fs::read_to_string(&pol_path).map_err(|source| BootGateError::Io {
                path: pol_path.clone(),
                source,
            })?;
            let artifact: PolicyArtifact = serde_json::from_str(&art_raw)
                .map_err(|e| PolicyError::Parse(format!("{}: {e}", pol_path.display())))?;

            if artifact.manifest.robot != robot_spec.name {
                return Err(BootGateError::MalformedSeal(format!(
                    "policy {} robot '{}' != robot.yaml '{}'",
                    pol.path, artifact.manifest.robot, robot_spec.name
                )));
            }
            if let Some(ref art_slot) = artifact.manifest.slot {
                if art_slot != &pol.slot {
                    return Err(BootGateError::MalformedSeal(format!(
                        "policy {} slot '{}' != seal slot '{}'",
                        pol.path, art_slot, pol.slot
                    )));
                }
            }
            let _compiled = JsonMlpRunner::from_artifact(&artifact, Some(&seal.robot_yaml_sha256))?;
            let dry_obs = crate::obs::build_observation_vector(
                &artifact.manifest.obs_spec,
                &robot_spec.default_pose,
                &dummy_obs_input,
            )?;
            if dry_obs.len() != artifact.obs_len() {
                return Err(BootGateError::DimensionMismatch {
                    what: "obs_len_dry_run",
                    expected: artifact.obs_len(),
                    got: dry_obs.len(),
                });
            }
            if artifact.action_len() != robot_spec.num_dof() {
                return Err(BootGateError::DimensionMismatch {
                    what: "action_spec.dim",
                    expected: robot_spec.num_dof(),
                    got: artifact.action_len(),
                });
            }
            if pol.action_len != robot_spec.num_dof() {
                return Err(BootGateError::DimensionMismatch {
                    what: "seal.policies.action_len",
                    expected: robot_spec.num_dof(),
                    got: pol.action_len,
                });
            }
            if artifact.obs_len() != pol.obs_len {
                return Err(BootGateError::DimensionMismatch {
                    what: "obs_len",
                    expected: pol.obs_len,
                    got: artifact.obs_len(),
                });
            }
            let art_hz = artifact.manifest.control.policy_hz();
            if (art_hz - robot_spec.control.policy_hz()).abs() > 1e-3 {
                return Err(BootGateError::ControlRateMismatch {
                    robot_hz: robot_spec.control.policy_hz(),
                    policy_hz: art_hz,
                });
            }
            if (pol.control_hz - art_hz).abs() > 1e-3 {
                return Err(BootGateError::ControlRateMismatch {
                    robot_hz: pol.control_hz,
                    policy_hz: art_hz,
                });
            }

            policies.insert(pol.slot.clone(), artifact);
        }

        Ok(Self {
            bundle_dir: dir,
            seal,
            robot_spec,
            robot_hash: robot_yaml_path
                .pipe_hash()?,
            policies,
        })
    }
}

trait PathHashExt {
    fn pipe_hash(&self) -> Result<String, BootGateError>;
}

impl PathHashExt for PathBuf {
    fn pipe_hash(&self) -> Result<String, BootGateError> {
        compute_file_sha256(self)
    }
}
