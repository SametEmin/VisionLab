#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <string>
#include <vector>

// COCO 17-keypoint layout (YOLOv8-pose)
struct Keypoint {
    float x = 0.f;
    float y = 0.f;
    float confidence = 0.f;
};

struct Pose {
    std::vector<Keypoint> keypoints;  // typically 17
    cv::Rect2f bbox{};
    float score = 0.f;
    int track_id = -1;  // set by tracker; -1 = unassigned
};

struct FramePoses {
    int frame_index = 0;
    double timestamp_sec = 0.0;
    std::vector<Pose> poses;
};

// One person's trajectory across the whole video (after tracking).
struct PoseTrack {
    int track_id = 0;
    // Parallel to video frames; may be empty for frames where person was absent.
    // We store a pose per frame index we observed, plus the frame index.
    struct Sample {
        int frame_index = 0;
        double timestamp_sec = 0.0;
        Pose pose;
        bool valid = true;  // false = gap (interpolated or missing)
    };
    std::vector<Sample> samples;
};

inline const std::vector<std::pair<int, int>>& coco_skeleton() {
    static const std::vector<std::pair<int, int>> edges = {
        {0, 1},  {0, 2},  {1, 3},  {2, 4},  {5, 6},  {5, 7},  {7, 9},
        {6, 8},  {8, 10}, {5, 11}, {6, 12}, {11, 12}, {11, 13}, {13, 15},
        {12, 14}, {14, 16},
    };
    return edges;
}

inline const char* coco_keypoint_name(int i) {
    static const char* names[] = {
        "nose",        "left_eye",    "right_eye",  "left_ear",   "right_ear",
        "left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist",
        "right_wrist", "left_hip",    "right_hip",  "left_knee",  "right_knee",
        "left_ankle",  "right_ankle",
    };
    if (i < 0 || i >= 17) {
        return "unknown";
    }
    return names[i];
}
