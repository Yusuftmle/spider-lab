//! Contract-driven observation vector builder matching `packages/envs/observations/builder.py`.

use std::f64::consts::TAU;

use crate::policy::{ObsTermSpec, PolicyError};

#[derive(Debug, Clone)]
pub struct ObservationInput {
    pub base_ang_vel: [f64; 3],
    pub projected_gravity: [f64; 3],
    pub cmd_vel: [f64; 3],
    pub cmd_pose: [f64; 4],
    pub joint_pos: Vec<f64>,
    pub joint_vel: Vec<f64>,
    pub last_action: Vec<f64>,
    pub time_s: f64,
    pub elevation_grid: Option<Vec<f64>>,
}

pub fn build_observation_vector(
    obs_spec: &[ObsTermSpec],
    default_pose: &[f64],
    input: &ObservationInput,
) -> Result<Vec<f32>, PolicyError> {
    let mut out = Vec::new();
    for spec in obs_spec {
        let mut raw: Vec<f64> = match spec.term.as_str() {
            "base_ang_vel" => input.base_ang_vel.to_vec(),
            "projected_gravity" => input.projected_gravity.to_vec(),
            "command_vel" => input.cmd_vel.to_vec(),
            "command_pose" => input.cmd_pose.to_vec(),
            "joint_pos_rel" => {
                if input.joint_pos.len() != default_pose.len() {
                    return Err(PolicyError::DimensionMismatch {
                        expected: default_pose.len(),
                        got: input.joint_pos.len(),
                    });
                }
                input
                    .joint_pos
                    .iter()
                    .zip(default_pose.iter())
                    .map(|(q, q0)| q - q0)
                    .collect()
            }
            "joint_vel" => input.joint_vel.clone(),
            "last_action" => input.last_action.clone(),
            "gait_phase" => {
                let mag = input.cmd_vel[0]
                    .abs()
                    .max(input.cmd_vel[1].abs())
                    .max(input.cmd_vel[2].abs());
                if mag < 0.03 {
                    vec![0.0, 1.0]
                } else {
                    let freq = spec
                        .real_sensor
                        .as_ref()
                        .and_then(|v| v.get("frequency_hz"))
                        .and_then(|v| v.as_f64())
                        .filter(|&f| f > 0.0)
                        .unwrap_or(1.5);
                    let ph = TAU * freq * input.time_s;
                    vec![ph.sin(), ph.cos()]
                }
            }
            "elevation_grid" => {
                if let Some(g) = &input.elevation_grid {
                    if g.len() == 63 {
                        g.clone()
                    } else {
                        vec![0.0; 63]
                    }
                } else {
                    vec![0.0; 63]
                }
            }
            unknown => {
                return Err(PolicyError::Parse(format!(
                    "unknown observation term: {unknown}"
                )));
            }
        };

        if raw.len() != spec.dim {
            return Err(PolicyError::DimensionMismatch {
                expected: spec.dim,
                got: raw.len(),
            });
        }

        for v in &mut raw {
            if let Some(s) = spec.scale {
                *v *= s;
            }
            if let Some(c) = spec.clip {
                *v = v.clamp(-c, c);
            }
            out.push(*v as f32);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_input(joint_pos: Vec<f64>) -> ObservationInput {
        let n = joint_pos.len();
        ObservationInput {
            base_ang_vel: [0.0; 3],
            projected_gravity: [0.0, 0.0, -1.0],
            cmd_vel: [0.0; 3],
            cmd_pose: [0.0; 4],
            joint_pos,
            joint_vel: vec![0.0; n],
            last_action: vec![0.0; n],
            time_s: 0.0,
            elevation_grid: None,
        }
    }

    #[test]
    fn joint_pos_rel_rejects_shorter_or_longer_than_default_pose() {
        let default_pose = vec![0.1, -0.2, 0.3, -0.4];

        // Shorter joint_pos even when spec.dim == 3 would otherwise mask zip truncation
        let spec_3 = vec![ObsTermSpec {
            term: "joint_pos_rel".into(),
            dim: 3,
            scale: None,
            clip: None,
            real_sensor: None,
        }];
        let err_short = build_observation_vector(
            &spec_3,
            &default_pose,
            &sample_input(vec![0.1, -0.2, 0.3]),
        )
        .unwrap_err();
        assert!(matches!(
            err_short,
            PolicyError::DimensionMismatch { expected: 4, got: 3 }
        ));

        // Longer joint_pos even when spec.dim == 4 would otherwise mask zip truncation
        let spec_4 = vec![ObsTermSpec {
            term: "joint_pos_rel".into(),
            dim: 4,
            scale: None,
            clip: None,
            real_sensor: None,
        }];
        let err_long = build_observation_vector(
            &spec_4,
            &default_pose,
            &sample_input(vec![0.1, -0.2, 0.3, -0.4, 0.5]),
        )
        .unwrap_err();
        assert!(matches!(
            err_long,
            PolicyError::DimensionMismatch { expected: 4, got: 5 }
        ));
    }

    #[test]
    fn joint_pos_rel_happy_path_matches_relative_offset() {
        let default_pose = vec![0.1, -0.2];
        let spec = vec![ObsTermSpec {
            term: "joint_pos_rel".into(),
            dim: 2,
            scale: Some(2.0),
            clip: Some(0.5),
            real_sensor: None,
        }];
        let out = build_observation_vector(
            &spec,
            &default_pose,
            &sample_input(vec![0.3, -0.6]),
        )
        .unwrap();
        assert!((out[0] - 0.4).abs() < 1e-6);
        assert!((out[1] - (-0.5)).abs() < 1e-6);
    }
}
