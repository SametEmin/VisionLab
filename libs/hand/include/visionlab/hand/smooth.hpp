#pragma once

#include "visionlab/hand/tracker.hpp"

#include <vector>

enum class JointSmoothMethod { None, OneEuro, Kalman };

// Temporal smoother for 21 landmarks × (x,y,z). One instance per hand track.
class HandJointSmoother {
public:
    explicit HandJointSmoother(JointSmoothMethod method = JointSmoothMethod::OneEuro);

    void reset();
    void set_method(JointSmoothMethod m) {
        if (m != method_) {
            method_ = m;
            reset();
        }
    }

    // In-place smooth of hand landmarks; t_sec is frame timestamp.
    void apply(HandResult& hand, double t_sec);

private:
    struct OneEuro1D {
        float min_cutoff = 1.2f;
        float beta = 0.01f;
        float d_cutoff = 1.0f;
        bool init = false;
        float prev_x = 0.f;
        float prev_dx = 0.f;
        double prev_t = 0.0;
        float filter(float x, double t);
    };
    struct Kalman1D {
        float q = 12.f;
        float r = 30.f;
        bool init = false;
        float x = 0.f, v = 0.f;
        float p00 = 1.f, p01 = 0.f, p10 = 0.f, p11 = 1.f;
        double prev_t = 0.0;
        float filter(float z, double t);
    };

    JointSmoothMethod method_;
    // 21 * 3 channels
    std::vector<OneEuro1D> euro_;
    std::vector<Kalman1D> kalman_;
    void ensure_size(size_t n_landmarks);
};
