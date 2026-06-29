#include "visionlab/pose/smoother.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

struct SeriesPoint {
    int frame = 0;
    double t = 0.0;
    float v = 0.f;
    float conf = 0.f;
    bool measured = false;  // true if from a real detection above conf
};

// ---------- One Euro Filter ----------
class OneEuroFilter1D {
public:
    OneEuroFilter1D(float min_cutoff, float beta, float d_cutoff)
        : min_cutoff_(min_cutoff), beta_(beta), d_cutoff_(d_cutoff) {}

    float filter(float value, double t_sec) {
        if (!initialized_) {
            initialized_ = true;
            prev_x_ = value;
            prev_dx_ = 0.f;
            prev_t_ = t_sec;
            return value;
        }
        double dt = t_sec - prev_t_;
        if (dt <= 0.0) {
            dt = 1e-3;
        }
        const float dx = static_cast<float>((value - prev_x_) / dt);
        const float edx = low_pass(dx, prev_dx_, alpha(d_cutoff_, dt));
        const float cutoff = min_cutoff_ + beta_ * std::fabs(edx);
        const float x = low_pass(value, prev_x_, alpha(cutoff, dt));
        prev_x_ = x;
        prev_dx_ = edx;
        prev_t_ = t_sec;
        return x;
    }

    void reset() { initialized_ = false; }

private:
    static float alpha(float cutoff, double dt) {
        const double tau = 1.0 / (2.0 * M_PI * static_cast<double>(cutoff));
        return static_cast<float>(1.0 / (1.0 + tau / dt));
    }

    static float low_pass(float x, float prev, float a) {
        return a * x + (1.f - a) * prev;
    }

    float min_cutoff_;
    float beta_;
    float d_cutoff_;
    bool initialized_ = false;
    float prev_x_ = 0.f;
    float prev_dx_ = 0.f;
    double prev_t_ = 0.0;
};

// ---------- 1D constant-velocity Kalman ----------
class Kalman1D {
public:
    Kalman1D(float q, float r) : q_(q), r_(r) {}

    float filter(float z, double t_sec) {
        if (!initialized_) {
            initialized_ = true;
            x_ = z;
            v_ = 0.f;
            p00_ = 1.f;
            p01_ = 0.f;
            p10_ = 0.f;
            p11_ = 1.f;
            prev_t_ = t_sec;
            return x_;
        }
        double dt = t_sec - prev_t_;
        if (dt <= 0.0) {
            dt = 1e-3;
        }
        const float dt_f = static_cast<float>(dt);

        // Predict
        x_ = x_ + v_ * dt_f;
        // P = F P F^T + Q  (F = [[1,dt],[0,1]])
        const float p00 = p00_ + dt_f * (p10_ + p01_) + dt_f * dt_f * p11_ + q_;
        const float p01 = p01_ + dt_f * p11_;
        const float p10 = p10_ + dt_f * p11_;
        const float p11 = p11_ + q_;
        p00_ = p00;
        p01_ = p01;
        p10_ = p10;
        p11_ = p11;

        // Update (measure position only)
        const float y = z - x_;
        const float s = p00_ + r_;
        const float k0 = p00_ / s;
        const float k1 = p10_ / s;
        x_ += k0 * y;
        v_ += k1 * y;
        const float p00n = (1.f - k0) * p00_;
        const float p01n = (1.f - k0) * p01_;
        const float p10n = p10_ - k1 * p00_;
        const float p11n = p11_ - k1 * p01_;
        p00_ = p00n;
        p01_ = p01n;
        p10_ = p10n;
        p11_ = p11n;

        prev_t_ = t_sec;
        return x_;
    }

    void reset() { initialized_ = false; }

private:
    float q_;
    float r_;
    bool initialized_ = false;
    float x_ = 0.f;
    float v_ = 0.f;
    float p00_ = 1.f, p01_ = 0.f, p10_ = 0.f, p11_ = 1.f;
    double prev_t_ = 0.0;
};

// Build per-axis series for one keypoint index on one track.
void extract_series(const PoseTrack& track, int kpt_idx, bool axis_x,
                    float min_conf, std::vector<SeriesPoint>& out) {
    out.clear();
    out.reserve(track.samples.size());
    for (const auto& s : track.samples) {
        SeriesPoint p;
        p.frame = s.frame_index;
        p.t = s.timestamp_sec;
        if (kpt_idx < static_cast<int>(s.pose.keypoints.size())) {
            const auto& kp = s.pose.keypoints[kpt_idx];
            p.conf = kp.confidence;
            p.v = axis_x ? kp.x : kp.y;
            p.measured = (kp.confidence >= min_conf);
        }
        out.push_back(p);
    }
}

// Linear interpolation over short gaps between measured samples.
void interpolate_gaps(std::vector<SeriesPoint>& series, int max_gap_frames) {
    const int n = static_cast<int>(series.size());
    int i = 0;
    while (i < n) {
        while (i < n && !series[i].measured) {
            ++i;
        }
        if (i >= n) {
            break;
        }
        int j = i + 1;
        while (j < n && !series[j].measured) {
            ++j;
        }
        if (j >= n) {
            break;
        }
        const int gap = series[j].frame - series[i].frame;
        if (gap > 1 && gap <= max_gap_frames + 1) {
            for (int k = i + 1; k < j; ++k) {
                const float u = static_cast<float>(series[k].frame - series[i].frame) /
                                static_cast<float>(series[j].frame - series[i].frame);
                series[k].v = series[i].v * (1.f - u) + series[j].v * u;
                // mark as filled (not a hard measurement, but usable)
                series[k].measured = true;
                series[k].conf = std::min(series[i].conf, series[j].conf) * 0.5f;
            }
        }
        i = j;
    }
}

// Hold last value for leading/trailing missing (no extrapolation beyond track).
void hold_edges(std::vector<SeriesPoint>& series) {
    const int n = static_cast<int>(series.size());
    int first = -1;
    for (int i = 0; i < n; ++i) {
        if (series[i].measured) {
            first = i;
            break;
        }
    }
    if (first < 0) {
        return;
    }
    for (int i = 0; i < first; ++i) {
        series[i].v = series[first].v;
        series[i].measured = true;
        series[i].conf = 0.f;
    }
    int last = first;
    for (int i = first; i < n; ++i) {
        if (series[i].measured) {
            last = i;
        } else {
            series[i].v = series[last].v;
            series[i].measured = true;
            series[i].conf = 0.f;
        }
    }
}

std::vector<float> apply_ema(const std::vector<SeriesPoint>& series, float alpha) {
    std::vector<float> out(series.size());
    if (series.empty()) {
        return out;
    }
    out[0] = series[0].v;
    for (size_t i = 1; i < series.size(); ++i) {
        out[i] = alpha * series[i].v + (1.f - alpha) * out[i - 1];
    }
    return out;
}

std::vector<float> apply_one_euro(const std::vector<SeriesPoint>& series,
                                  const SmoothConfig& cfg) {
    std::vector<float> out(series.size());
    OneEuroFilter1D f(cfg.one_euro_min_cutoff, cfg.one_euro_beta,
                      cfg.one_euro_d_cutoff);
    for (size_t i = 0; i < series.size(); ++i) {
        out[i] = f.filter(series[i].v, series[i].t);
    }
    return out;
}

std::vector<float> apply_kalman(const std::vector<SeriesPoint>& series,
                                const SmoothConfig& cfg) {
    std::vector<float> out(series.size());
    Kalman1D kf(cfg.kalman_process_var, cfg.kalman_measure_var);
    for (size_t i = 0; i < series.size(); ++i) {
        out[i] = kf.filter(series[i].v, series[i].t);
    }
    return out;
}

// Savitzky–Golay via local least-squares polynomial fit.
std::vector<float> apply_savgol(const std::vector<SeriesPoint>& series,
                                int window, int poly_order) {
    const int n = static_cast<int>(series.size());
    std::vector<float> out(n);
    if (n == 0) {
        return out;
    }
    if (window % 2 == 0) {
        ++window;
    }
    window = std::min(window, n % 2 == 0 ? n - 1 : n);
    if (window < poly_order + 2) {
        window = poly_order + 2;
        if (window % 2 == 0) {
            ++window;
        }
        window = std::min(window, n);
    }
    const int half = window / 2;
    const int order = std::min(poly_order, window - 1);

    // Precompute powers for efficiency is optional; n is small (video frames).
    auto fit_at = [&](int center) -> float {
        const int lo = std::max(0, center - half);
        const int hi = std::min(n - 1, center + half);
        const int m = hi - lo + 1;
        const int p = std::min(order, m - 1);
        // Build normal equations A^T A c = A^T y, with basis 1,x,x^2,...
        // Use double for stability.
        const int dim = p + 1;
        std::vector<double> ata(dim * dim, 0.0);
        std::vector<double> aty(dim, 0.0);
        for (int i = lo; i <= hi; ++i) {
            const double x = static_cast<double>(i - center);
            double xp = 1.0;
            std::vector<double> row(dim);
            for (int k = 0; k < dim; ++k) {
                row[k] = xp;
                xp *= x;
            }
            const double y = static_cast<double>(series[i].v);
            for (int r = 0; r < dim; ++r) {
                aty[r] += row[r] * y;
                for (int c = 0; c < dim; ++c) {
                    ata[r * dim + c] += row[r] * row[c];
                }
            }
        }
        // Gaussian elimination
        std::vector<double> aug(dim * (dim + 1));
        for (int r = 0; r < dim; ++r) {
            for (int c = 0; c < dim; ++c) {
                aug[r * (dim + 1) + c] = ata[r * dim + c];
            }
            aug[r * (dim + 1) + dim] = aty[r];
        }
        for (int col = 0; col < dim; ++col) {
            int pivot = col;
            for (int r = col + 1; r < dim; ++r) {
                if (std::fabs(aug[r * (dim + 1) + col]) >
                    std::fabs(aug[pivot * (dim + 1) + col])) {
                    pivot = r;
                }
            }
            for (int c = 0; c <= dim; ++c) {
                std::swap(aug[col * (dim + 1) + c], aug[pivot * (dim + 1) + c]);
            }
            const double div = aug[col * (dim + 1) + col];
            if (std::fabs(div) < 1e-12) {
                return series[center].v;
            }
            for (int c = col; c <= dim; ++c) {
                aug[col * (dim + 1) + c] /= div;
            }
            for (int r = 0; r < dim; ++r) {
                if (r == col) {
                    continue;
                }
                const double f = aug[r * (dim + 1) + col];
                for (int c = col; c <= dim; ++c) {
                    aug[r * (dim + 1) + c] -= f * aug[col * (dim + 1) + c];
                }
            }
        }
        // Value at x=0 is coefficient of constant term
        return static_cast<float>(aug[0 * (dim + 1) + dim]);
    };

    for (int i = 0; i < n; ++i) {
        out[i] = fit_at(i);
    }
    return out;
}

void write_series_back(PoseTrack& track, int kpt_idx, bool axis_x,
                       const std::vector<float>& values,
                       const std::vector<SeriesPoint>& series) {
    for (size_t i = 0; i < track.samples.size() && i < values.size(); ++i) {
        auto& kps = track.samples[i].pose.keypoints;
        if (kpt_idx >= static_cast<int>(kps.size())) {
            kps.resize(kpt_idx + 1);
        }
        if (axis_x) {
            kps[kpt_idx].x = values[i];
        } else {
            kps[kpt_idx].y = values[i];
        }
        // Preserve / soften confidence
        if (i < series.size()) {
            kps[kpt_idx].confidence =
                std::max(kps[kpt_idx].confidence, series[i].conf);
        }
    }
}

// Smooth bbox with EMA on corners for nicer overlays.
void smooth_bbox_ema(PoseTrack& track, float alpha) {
    if (track.samples.empty()) {
        return;
    }
    cv::Rect2f prev = track.samples[0].pose.bbox;
    for (size_t i = 1; i < track.samples.size(); ++i) {
        auto& b = track.samples[i].pose.bbox;
        b.x = alpha * b.x + (1.f - alpha) * prev.x;
        b.y = alpha * b.y + (1.f - alpha) * prev.y;
        b.width = alpha * b.width + (1.f - alpha) * prev.width;
        b.height = alpha * b.height + (1.f - alpha) * prev.height;
        prev = b;
    }
}

}  // namespace

SmoothMethod parse_smooth_method(const std::string& name) {
    if (name == "none") {
        return SmoothMethod::None;
    }
    if (name == "ema") {
        return SmoothMethod::Ema;
    }
    if (name == "one_euro" || name == "oneeuro" || name == "1euro") {
        return SmoothMethod::OneEuro;
    }
    if (name == "kalman") {
        return SmoothMethod::Kalman;
    }
    if (name == "savgol" || name == "savitzky_golay") {
        return SmoothMethod::SavGol;
    }
    throw std::runtime_error("unknown smooth method: " + name +
                             " (use none|ema|one_euro|kalman|savgol)");
}

const char* smooth_method_name(SmoothMethod m) {
    switch (m) {
        case SmoothMethod::None:
            return "none";
        case SmoothMethod::Ema:
            return "ema";
        case SmoothMethod::OneEuro:
            return "one_euro";
        case SmoothMethod::Kalman:
            return "kalman";
        case SmoothMethod::SavGol:
            return "savgol";
    }
    return "unknown";
}

void smooth_tracks(std::vector<PoseTrack>& tracks, const SmoothConfig& cfg,
                   double /*fps_hint*/) {
    for (auto& track : tracks) {
        if (track.samples.empty()) {
            continue;
        }

        // Ensure chronological order
        std::sort(track.samples.begin(), track.samples.end(),
                  [](const PoseTrack::Sample& a, const PoseTrack::Sample& b) {
                      return a.frame_index < b.frame_index;
                  });

        // Infer keypoint count
        int num_kpts = 17;
        for (const auto& s : track.samples) {
            num_kpts = std::max(num_kpts,
                                static_cast<int>(s.pose.keypoints.size()));
        }

        for (int k = 0; k < num_kpts; ++k) {
            for (bool axis_x : {true, false}) {
                std::vector<SeriesPoint> series;
                extract_series(track, k, axis_x, cfg.min_keypoint_conf, series);
                interpolate_gaps(series, cfg.max_gap_frames);
                hold_edges(series);

                std::vector<float> smoothed;
                switch (cfg.method) {
                    case SmoothMethod::None:
                        smoothed.resize(series.size());
                        for (size_t i = 0; i < series.size(); ++i) {
                            smoothed[i] = series[i].v;
                        }
                        break;
                    case SmoothMethod::Ema:
                        smoothed = apply_ema(series, cfg.ema_alpha);
                        break;
                    case SmoothMethod::OneEuro:
                        smoothed = apply_one_euro(series, cfg);
                        break;
                    case SmoothMethod::Kalman:
                        smoothed = apply_kalman(series, cfg);
                        break;
                    case SmoothMethod::SavGol:
                        smoothed = apply_savgol(series, cfg.savgol_window,
                                               cfg.savgol_poly_order);
                        break;
                }
                write_series_back(track, k, axis_x, smoothed, series);
            }
        }

        // Light bbox smoothing for rendering stability
        if (cfg.method != SmoothMethod::None) {
            const float a = (cfg.method == SmoothMethod::Ema) ? cfg.ema_alpha
                                                             : 0.4f;
            smooth_bbox_ema(track, a);
        }
    }
}
