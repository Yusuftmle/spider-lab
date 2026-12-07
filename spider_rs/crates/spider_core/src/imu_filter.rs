//! `#![no_std]` complementary attitude filter (gyro + accel -> unit quaternion + projected_gravity).

#[derive(Debug, Clone, Copy)]
pub struct ImuFilter {
    roll: f32,
    pitch: f32,
    yaw: f32,
    alpha: f32,
}

impl Default for ImuFilter {
    fn default() -> Self {
        Self::new(0.98)
    }
}

impl ImuFilter {
    pub const fn new(alpha: f32) -> Self {
        Self {
            roll: 0.0,
            pitch: 0.0,
            yaw: 0.0,
            alpha,
        }
    }

    /// Updates attitude from `gyro_rad_s` [x,y,z] and `accel_m_s2` [x,y,z].
    /// Returns `(quat [w, x, y, z], body_projected_gravity [gx, gy, gz])`.
    pub fn update(&mut self, gyro_rad_s: [f32; 3], accel_m_s2: [f32; 3], dt_s: f32) -> ([f32; 4], [f32; 3]) {
        let r_gyro = self.roll + gyro_rad_s[0] * dt_s;
        let p_gyro = self.pitch + gyro_rad_s[1] * dt_s;
        self.yaw += gyro_rad_s[2] * dt_s;

        let ax = accel_m_s2[0];
        let ay = accel_m_s2[1];
        let az = accel_m_s2[2];
        let norm = libm::sqrtf(ax * ax + ay * ay + az * az);

        if norm > 2.0 {
            let acc_roll = libm::atan2f(ay, az);
            let acc_pitch = libm::atan2f(-ax, libm::sqrtf(ay * ay + az * az));
            self.roll = self.alpha * r_gyro + (1.0 - self.alpha) * acc_roll;
            self.pitch = self.alpha * p_gyro + (1.0 - self.alpha) * acc_pitch;
        } else {
            self.roll = r_gyro;
            self.pitch = p_gyro;
        }

        let (sr, cr) = libm::sincosf(self.roll * 0.5);
        let (sp, cp) = libm::sincosf(self.pitch * 0.5);
        let (sy, cy) = libm::sincosf(self.yaw * 0.5);

        let quat = [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ];

        // Projected gravity in body frame: R(roll, pitch)^T * [0, 0, -1]
        let (s_r, c_r) = libm::sincosf(self.roll);
        let (s_p, c_p) = libm::sincosf(self.pitch);
        let proj_g = [s_p, -s_r * c_p, -c_r * c_p];
        (quat, proj_g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imu_filter_tracks_upright_and_tilted_gravity() {
        let mut f = ImuFilter::new(0.0); // pure accel for instant known-input check
        let (q_up, g_up) = f.update([0.0; 3], [0.0, 0.0, 9.81], 0.02);
        assert!((q_up[0] - 1.0).abs() < 1e-5);
        assert!((g_up[2] + 1.0).abs() < 1e-5);

        // 90 deg pitch forward: accel X = -9.81, Z = 0 -> projected_gravity[0] ~ +1.0
        let (_q_tilt, g_tilt) = f.update([0.0; 3], [-9.81, 0.0, 0.0], 0.02);
        assert!((g_tilt[0] - 1.0).abs() < 1e-4);
        assert!(g_tilt[2].abs() < 1e-4);
    }
}
