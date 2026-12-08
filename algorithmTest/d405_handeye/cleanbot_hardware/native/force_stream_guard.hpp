#pragma once
// Safety checks that consume the controller UDP frame before it is published.
namespace cb_udp {
inline void readback_rotation(double rx, double ry, double rz, double *r);

enum ForceFeedbackError {
    contact_lost = 12,
    force_error_timeout = 13,
    pose_model_mismatch = 14,
    restriction_collision = 15,
};

inline double rotation_angle(const double *first, const double *second) {
    double trace = 0.;
    for (int i = 0; i < 9; ++i) trace += first[i] * second[i];
    return std::acos(std::clamp((trace - 1.) / 2., -1., 1.));
}

inline double tool_xy_error(const float *reference, const double *actual) {
    double rotation[9];
    readback_rotation(reference[3], reference[4], reference[5], rotation);
    double x = 0., y = 0.;
    for (int i = 0; i < 3; ++i) {
        double delta = actual[i] - reference[i];
        x += rotation[3 * i] * delta;
        y += rotation[3 * i + 1] * delta;
    }
    return std::hypot(x, y);
}

struct EncoderPose {
    static constexpr int coefficient_count = 7 * 15 + 12;
    double chain[coefficient_count]{};

    static void compose(double *rotation, double *position, const double *right, int stride) {
        double result[9]{};
        for (int row = 0; row < 3; ++row) {
            for (int axis = 0; axis < 3; ++axis) {
                double coefficient = rotation[3 * row + axis];
                if (position) position[row] += coefficient * right[4 * axis + 3];
                for (int col = 0; col < 3; ++col)
                    result[3 * row + col] += coefficient * right[stride * axis + col];
            }
        }
        std::copy_n(result, 9, rotation);
    }

    bool matches(const double *joints, const double *reported, const double *reported_rotation) const {
        constexpr double rad_per_deg = .017453292519943295;
        double position[3]{}, rotation[9]{1., 0., 0., 0., 1., 0., 0., 0., 1.};
        for (int i = 0; i < 7; ++i) {
            const double *joint = chain + i * 15;
            compose(rotation, position, joint, 4);
            const double angle = joints[i] * rad_per_deg;
            const double s = std::sin(angle), c = std::cos(angle), d = 1. - c;
            const double x = joint[12], y = joint[13], z = joint[14];
            const double turn[]{c+d*x*x, d*x*y-s*z, d*x*z+s*y,
                d*y*x+s*z, c+d*y*y, d*y*z-s*x, d*z*x-s*y, d*z*y+s*x, c+d*z*z};
            compose(rotation, nullptr, turn, 3);
        }
        compose(rotation, position, chain + 7 * 15, 4);
        double distance_squared = 0.;
        for (int i = 0; i < 3; ++i) {
            double delta = reported[i] - position[i];
            distance_squared += delta * delta;
        }
        return distance_squared <= .001 * .001 &&
            rotation_angle(rotation, reported_rotation) <= .2 * rad_per_deg;
    }
};

struct ContactPolicy {
    double target = 0., minimum = 0., maximum = 0., tolerance = 0., endpoint_xy_m = 0.;
    int sign = 1;
    int64_t settle_ns = 0, timeout_ns = 0, lost_ns = 0, force_error_ns = 0;
};

struct ContactStatus {
    bool verified = false, ever = false;
    int64_t stable_since = 0, target_since = 0, lost_since = 0, outside_target_since = 0, endpoint_since = 0;

    int update(const ContactPolicy &policy, double tool_z_force, int64_t stamp, int64_t origin,
               bool final_reference_sent, bool joints_still, const float *endpoint, const double *actual) {
        const double measured = tool_z_force * policy.sign;
        const bool range_mode = policy.maximum > 0.;
        const bool present = measured >= policy.minimum;
        const bool in_target = std::abs(measured - policy.target) <= policy.tolerance;
        const bool accepted = present && (range_mode ? measured <= policy.maximum : in_target);
        ever = ever || present;
        stable_since = accepted ? (stable_since ? stable_since : stamp) : 0;
        target_since = present && in_target ? (target_since ? target_since : stamp) : 0;
        if (stable_since && stamp - origin <= policy.timeout_ns && stamp - stable_since >= policy.settle_ns)
            verified = true;
        if (verified) {
            lost_since = present ? 0 : (lost_since ? lost_since : stamp);
            outside_target_since = in_target ? 0 : (outside_target_since ? outside_target_since : stamp);
        }
        if (lost_since && stamp - lost_since > policy.lost_ns) return contact_lost;
        if (!range_mode && outside_target_since && stamp - outside_target_since > policy.force_error_ns)
            return force_error_timeout;

        const bool settled = verified && final_reference_sent && joints_still && accepted &&
            (!policy.endpoint_xy_m || tool_xy_error(endpoint, actual) <= policy.endpoint_xy_m);
        endpoint_since = settled ? (endpoint_since ? endpoint_since : stamp) : 0;
        return 0;
    }
};
}
