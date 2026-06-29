#pragma once

#include "visionlab/pose/types.hpp"

#include <string>
#include <vector>

// Temporal smoothing methods applied per keypoint coordinate (x and y separately)
// after multi-person tracking.
//
// Methods:
//   none     — pass-through
//   ema      — exponential moving average (online)
//   one_euro — 1€ filter (adaptive low-pass; good default for interactive pose)
//   kalman   — 1D constant-velocity Kalman per axis (online)
//   savgol   — Savitzky–Golay polynomial least squares (offline, whole track)
//
// Pipeline also:
//   1) drops / holds low-confidence keypoints
//   2) linear interpolation across short gaps (missing frames / low conf)
//   3) optional secondary pass of the chosen smoother

enum class SmoothMethod { None, Ema, OneEuro, Kalman, SavGol };

struct SmoothConfig {
    SmoothMethod method = SmoothMethod::OneEuro;

    // Shared
    float min_keypoint_conf = 0.2f;  // below this → treat as missing
    int max_gap_frames = 8;          // interpolate gaps up to this length

    // EMA
    float ema_alpha = 0.35f;  // 0..1, higher = less smooth / more responsive

    // One Euro Filter (Casiez et al.)
    float one_euro_min_cutoff = 1.0f;   // Hz
    float one_euro_beta = 0.007f;       // speed coefficient
    float one_euro_d_cutoff = 1.0f;     // derivative cutoff Hz

    // Kalman (constant velocity, per axis)
    float kalman_process_var = 8.0f;     // process noise variance (q)
    float kalman_measure_var = 25.0f;    // measurement noise variance (r)

    // Savitzky–Golay (offline)
    int savgol_window = 11;   // must be odd and >= poly_order+2
    int savgol_poly_order = 2;
};

SmoothMethod parse_smooth_method(const std::string& name);
const char* smooth_method_name(SmoothMethod m);

// Smooth every track in-place (samples ordered by frame_index).
void smooth_tracks(std::vector<PoseTrack>& tracks, const SmoothConfig& cfg,
                   double fps_hint);
