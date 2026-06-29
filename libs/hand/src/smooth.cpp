#include "visionlab/hand/smooth.hpp"

#include <cmath>

float HandJointSmoother::OneEuro1D::filter(float value, double t_sec) {
    if (!init) {
        init = true;
        prev_x = value;
        prev_dx = 0.f;
        prev_t = t_sec;
        return value;
    }
    double dt = t_sec - prev_t;
    if (dt <= 0.0) {
        dt = 1e-3;
    }
    const float dx = static_cast<float>((value - prev_x) / dt);
    auto alpha = [](float cutoff, double dt_) {
        const double tau = 1.0 / (2.0 * M_PI * static_cast<double>(cutoff));
        return static_cast<float>(1.0 / (1.0 + tau / dt_));
    };
    auto lp = [](float x, float prev, float a) { return a * x + (1.f - a) * prev; };
    const float edx = lp(dx, prev_dx, alpha(d_cutoff, dt));
    const float cutoff = min_cutoff + beta * std::fabs(edx);
    const float x = lp(value, prev_x, alpha(cutoff, dt));
    prev_x = x;
    prev_dx = edx;
    prev_t = t_sec;
    return x;
}

float HandJointSmoother::Kalman1D::filter(float z, double t_sec) {
    if (!init) {
        init = true;
        x = z;
        v = 0.f;
        prev_t = t_sec;
        return x;
    }
    double dt = t_sec - prev_t;
    if (dt <= 0.0) {
        dt = 1e-3;
    }
    const float dtf = static_cast<float>(dt);
    x = x + v * dtf;
    const float np00 = p00 + dtf * (p10 + p01) + dtf * dtf * p11 + q;
    const float np01 = p01 + dtf * p11;
    const float np10 = p10 + dtf * p11;
    const float np11 = p11 + q;
    p00 = np00;
    p01 = np01;
    p10 = np10;
    p11 = np11;
    const float y = z - x;
    const float s = p00 + r;
    const float k0 = p00 / s;
    const float k1 = p10 / s;
    x += k0 * y;
    v += k1 * y;
    const float p00n = (1.f - k0) * p00;
    const float p01n = (1.f - k0) * p01;
    const float p10n = p10 - k1 * p00;
    const float p11n = p11 - k1 * p01;
    p00 = p00n;
    p01 = p01n;
    p10 = p10n;
    p11 = p11n;
    prev_t = t_sec;
    return x;
}

HandJointSmoother::HandJointSmoother(JointSmoothMethod method) : method_(method) {}

void HandJointSmoother::reset() {
    euro_.clear();
    kalman_.clear();
}

void HandJointSmoother::ensure_size(size_t n_landmarks) {
    const size_t n = n_landmarks * 3;
    if (euro_.size() < n) {
        euro_.resize(n);
    }
    if (kalman_.size() < n) {
        kalman_.resize(n);
    }
}

void HandJointSmoother::apply(HandResult& hand, double t_sec) {
    if (method_ == JointSmoothMethod::None || hand.landmarks.empty()) {
        return;
    }
    ensure_size(hand.landmarks.size());
    for (size_t i = 0; i < hand.landmarks.size(); ++i) {
        auto& p = hand.landmarks[i].pt;
        const size_t b = i * 3;
        if (method_ == JointSmoothMethod::OneEuro) {
            p.x = euro_[b + 0].filter(p.x, t_sec);
            p.y = euro_[b + 1].filter(p.y, t_sec);
            p.z = euro_[b + 2].filter(p.z, t_sec);
        } else {
            p.x = kalman_[b + 0].filter(p.x, t_sec);
            p.y = kalman_[b + 1].filter(p.y, t_sec);
            p.z = kalman_[b + 2].filter(p.z, t_sec);
        }
    }
    if (!hand.landmarks.empty()) {
        hand.wrist = {hand.landmarks[0].pt.x, hand.landmarks[0].pt.y};
    }
}
