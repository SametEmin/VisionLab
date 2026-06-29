#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include <string>
#include <vector>

// MediaPipe-style 21 hand landmarks (OpenCV Zoo ONNX) + rotation-robust tracking.
// Landmark 4 = thumb tip, 8 = index fingertip — used for pinch.
struct HandLandmark {
    cv::Point3f pt;  // x,y in full-frame pixels; z relative depth
};

struct HandResult {
    bool valid = false;
    int track_id = -1;
    float confidence = 0.f;
    float handedness = 0.f;
    const char* side_label = "";
    const char* source = "";  // "palm" | "roi_track" | "rot_search"
    cv::Rect2f bbox;
    cv::Point2f wrist;
    std::vector<HandLandmark> landmarks;  // 21
};

class HandTracker {
public:
    HandTracker(const std::string& palm_model_path,
                const std::string& handpose_model_path,
                float palm_score_thresh = 0.32f,
                float hand_conf_thresh = 0.42f);

    // Detect up to max_hands. Uses:
    //  1) Palm detector on 0/90/180/270° views (rotation-tolerant)
    //  2) Per-track ROI + multi-angle landmark search when palm fails
    //  3) Temporal hold of last landmarks for a few frames
    std::vector<HandResult> detect(const cv::Mat& bgr, int max_hands = 2);

    static void draw(cv::Mat& bgr, const std::vector<HandResult>& hands,
                     bool highlight_pinch, float pinch_ratio);

    static bool is_pinching(const HandResult& hand, float threshold_px);
    static float hand_scale(const HandResult& hand);
    static float pinch_threshold(const HandResult& hand, float pinch_ratio);

private:
    struct PalmDet {
        cv::Rect2f box;
        cv::Point2f landmarks[7];
        float score = 0.f;
    };

    struct TrackState {
        int id = 0;
        cv::Point2f wrist{0.f, 0.f};
        float handedness = 0.5f;
        int age = 0;  // frames since solid update
        int hits = 0;
        bool active = true;
        cv::Rect2f last_bbox;
        PalmDet last_palm{};
        bool has_palm = false;
        std::vector<cv::Point2f> smooth_xy;
        std::vector<cv::Point3f> last_landmarks;  // full 21 for hold
        float last_conf = 0.f;
        int hold_frames = 0;
    };

    // Palm net on a single orientation (image already in that orientation).
    std::vector<PalmDet> detect_palms_oriented(const cv::Mat& bgr) const;

    // Palm net on 0/90/180/270 and map boxes back to original frame.
    std::vector<PalmDet> detect_palms_multirot(const cv::Mat& bgr,
                                               int max_hands) const;

    HandResult estimate_hand(const cv::Mat& bgr, const PalmDet& palm,
                             float conf_override = -1.f) const;

    // Landmark-only path: square ROI in full frame, try several in-plane rotations.
    HandResult estimate_hand_roi_rotsearch(const cv::Mat& bgr, cv::Rect2f roi,
                                           float min_conf) const;

    void assign_and_fallback(const cv::Mat& bgr, std::vector<HandResult>& hands,
                             int max_hands);
    void smooth_landmarks(HandResult& hand, TrackState& tr, float alpha) const;
    static cv::Mat make_nhwc_blob(const cv::Mat& rgb_f32_hwc);
    static cv::Rect2f clamp_rect(cv::Rect2f r, int w, int h);
    static cv::Rect2f expand_rect(cv::Rect2f r, float scale, int w, int h);
    static PalmDet palm_from_bbox(const cv::Rect2f& box);

    // Map point from rotated image (k*90 CW) back to original.
    static cv::Point2f unrotate_point(cv::Point2f p, int rot90, int ow, int oh);
    static cv::Rect2f unrotate_rect(cv::Rect2f r, int rot90, int ow, int oh);

    cv::dnn::Net palm_net_;
    cv::dnn::Net hand_net_;
    float palm_score_thresh_;
    float hand_conf_thresh_;
    cv::Size palm_input_{192, 192};
    cv::Size hand_input_{224, 224};

    int next_track_id_ = 0;
    std::vector<TrackState> tracks_;
    float track_match_dist_ = 200.f;
    int track_max_age_ = 60;       // survive longer while rotating
    int max_hold_frames_ = 8;      // show last pose briefly if all else fails
    float landmark_ema_ = 0.50f;
    float roi_fallback_conf_ = 0.28f;  // lower bar for tracked ROI path
};

inline const std::vector<std::pair<int, int>>& hand_connections() {
    static const std::vector<std::pair<int, int>> c = {
        {0, 1},  {1, 2},  {2, 3},  {3, 4},  {0, 5},  {5, 6},  {6, 7},
        {7, 8},  {0, 9},  {9, 10}, {10, 11}, {11, 12}, {0, 13}, {13, 14},
        {14, 15}, {15, 16}, {0, 17}, {17, 18}, {18, 19}, {19, 20}, {5, 9},
        {9, 13}, {13, 17},
    };
    return c;
}
