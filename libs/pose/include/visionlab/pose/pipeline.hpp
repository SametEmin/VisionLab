#pragma once

#include "visionlab/pose/estimator.hpp"
#include "visionlab/pose/smoother.hpp"
#include "visionlab/pose/tracker.hpp"
#include "visionlab/pose/types.hpp"

#include <string>
#include <vector>

struct PipelineConfig {
    PoseConfig detector;
    PoseTracker::Config tracker;
    SmoothConfig smooth;

    std::string model_path;
    std::string video_path;
    std::string out_video;       // optional rendered video with smoothed poses
    std::string out_csv;         // keypoint trajectories
    std::string out_json;        // full structured dump
    bool render_raw = false;     // also draw raw (unsmoothed) in a second color
    bool show = false;
    bool write_video = true;
};

struct PipelineResult {
    double fps = 0.0;
    int frame_count = 0;
    int width = 0;
    int height = 0;
    std::vector<FramePoses> raw_frames;     // detections per frame (with track ids)
    std::vector<PoseTrack> tracks_raw;      // trajectories before smoothing
    std::vector<PoseTrack> tracks_smooth;   // after smoothing
};

class PosePipeline {
public:
    explicit PosePipeline(PipelineConfig config);

    // Run full offline pipeline on config.video_path.
    PipelineResult run();

    // Export helpers (also called from run() when paths are set).
    static void export_csv(const std::string& path,
                           const std::vector<PoseTrack>& tracks, double fps);
    static void export_json(const std::string& path, const PipelineResult& result,
                            const SmoothConfig& smooth_cfg);
    static void render_video(const std::string& video_path,
                             const std::string& out_path,
                             const std::vector<PoseTrack>& tracks,
                             const std::vector<PoseTrack>* tracks_raw,
                             float kpt_threshold, bool show);

private:
    PipelineConfig config_;
};
