#pragma once

#include "visionlab/pose/types.hpp"

#include <vector>

// Greedy multi-object association by bounding-box IoU (or center distance fallback).
// Keeps short-term memory so a missed detection does not immediately kill a track.
class PoseTracker {
public:
    struct Config {
        float iou_threshold = 0.3f;
        float max_center_dist = 120.f;  // pixels, used if IoU is weak
        int max_age = 15;              // frames to keep track without a match
        int min_hits = 1;              // hits before track is "confirmed"
    };

    PoseTracker();
    explicit PoseTracker(Config config);

    // Assign track_id on each Pose in-place. Returns active confirmed tracks snapshot.
    void update(std::vector<Pose>& detections, int frame_index, double timestamp_sec);

    // Flush all tracks (including unfinished) as PoseTrack trajectories.
    std::vector<PoseTrack> finalize() const;

    // Call after each video is processed if you reuse the tracker.
    void reset();

private:
    struct InternalTrack {
        int id = 0;
        Pose last_pose;
        int last_frame = -1;
        int age = 0;   // frames since last match
        int hits = 0;
        PoseTrack trajectory;
        bool active = true;
    };

    static float iou(const cv::Rect2f& a, const cv::Rect2f& b);
    static float center_dist(const cv::Rect2f& a, const cv::Rect2f& b);

    Config config_;
    int next_id_ = 0;
    std::vector<InternalTrack> tracks_;
};
