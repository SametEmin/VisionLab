#include "visionlab/hand/gesture.hpp"

#include <cmath>

namespace {

constexpr float kExtendSlack = 0.22f;
constexpr float kCurlSlack = 0.12f;

float dist(const cv::Point3f& a, const cv::Point3f& b) {
    const float dx = a.x - b.x, dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

// Finger extended if tip is far from wrist relative to MCP–wrist (pip chain).
bool finger_extended(const HandResult& h, int tip, int pip, int mcp, float scale) {
    if (h.landmarks.size() <= static_cast<size_t>(std::max(tip, mcp))) {
        return false;
    }
    const auto& wrist = h.landmarks[0].pt;
    const auto& t = h.landmarks[tip].pt;
    const auto& m = h.landmarks[mcp].pt;
    const float tip_d = dist(t, wrist);
    const float mcp_d = dist(m, wrist);
    // Extended when tip is significantly farther from wrist than MCP
    return tip_d > mcp_d + kExtendSlack * scale;
}

bool finger_curled(const HandResult& h, int tip, int mcp, float scale) {
    if (h.landmarks.size() <= static_cast<size_t>(std::max(tip, mcp))) {
        return true;
    }
    const auto& wrist = h.landmarks[0].pt;
    const float tip_d = dist(h.landmarks[tip].pt, wrist);
    const float mcp_d = dist(h.landmarks[mcp].pt, wrist);
    return tip_d < mcp_d + kCurlSlack * scale;
}

}  // namespace

const char* gesture_name(HandGesture g) {
    switch (g) {
        case HandGesture::OpenPalm:
            return "open_palm";
        case HandGesture::Fist:
            return "fist";
        case HandGesture::Pinch:
            return "pinch";
        case HandGesture::Point:
            return "point";
        case HandGesture::Peace:
            return "peace";
        case HandGesture::ThumbsUp:
            return "thumbs_up";
        case HandGesture::Gun:
            return "gun";
        default:
            return "unknown";
    }
}

float mean_depth_z(const HandResult& hand) {
    if (hand.landmarks.empty()) {
        return 0.f;
    }
    float s = 0.f;
    for (const auto& lm : hand.landmarks) {
        s += lm.pt.z;
    }
    return s / static_cast<float>(hand.landmarks.size());
}

float tip_depth_vs_wrist(const HandResult& hand) {
    if (hand.landmarks.size() < 9) {
        return 0.f;
    }
    // Average z of fingertips 4,8,12,16,20 minus wrist z
    const float wz = hand.landmarks[0].pt.z;
    float s = 0.f;
    int n = 0;
    for (int i : {4, 8, 12, 16, 20}) {
        if (i < static_cast<int>(hand.landmarks.size())) {
            s += hand.landmarks[i].pt.z - wz;
            ++n;
        }
    }
    return n ? s / static_cast<float>(n) : 0.f;
}

HandGesture classify_gesture(const HandResult& hand, float pinch_ratio) {
    if (!hand.valid || hand.landmarks.size() < 21) {
        return HandGesture::Unknown;
    }
    const float scale = HandTracker::hand_scale(hand);
    const float pthr = HandTracker::pinch_threshold(hand, pinch_ratio);
    if (HandTracker::is_pinching(hand, pthr)) {
        return HandGesture::Pinch;
    }

    // Thumb: tip 4, mcp 2; Index 8/6/5; Middle 12/10/9; Ring 16/14/13; Pinky 20/18/17
    const bool th = finger_extended(hand, 4, 3, 2, scale);
    const bool ix = finger_extended(hand, 8, 7, 5, scale);
    const bool md = finger_extended(hand, 12, 11, 9, scale);
    const bool rg = finger_extended(hand, 16, 15, 13, scale);
    const bool pk = finger_extended(hand, 20, 19, 17, scale);

    const bool th_c = finger_curled(hand, 4, 2, scale);
    const bool ix_c = finger_curled(hand, 8, 5, scale);
    const bool md_c = finger_curled(hand, 12, 9, scale);
    const bool rg_c = finger_curled(hand, 16, 13, scale);
    const bool pk_c = finger_curled(hand, 20, 17, scale);

    const int ext = (th ? 1 : 0) + (ix ? 1 : 0) + (md ? 1 : 0) + (rg ? 1 : 0) +
                    (pk ? 1 : 0);

    if (ext >= 4) {
        return HandGesture::OpenPalm;
    }
    if (ix_c && md_c && rg_c && pk_c && (th_c || !th)) {
        // Fist: four fingers curled; thumb may tuck
        if (!ix && !md && !rg && !pk) {
            return HandGesture::Fist;
        }
    }
    if (th && !ix && !md && !rg && !pk) {
        return HandGesture::ThumbsUp;
    }
    if (ix && md && !rg && !pk) {
        return HandGesture::Peace;
    }
    if (ix && !md && !rg && !pk) {
        return HandGesture::Point;
    }
    if (th && ix && !md && !rg && !pk) {
        // Thumb+index extended, not pinching → gun / L
        return HandGesture::Gun;
    }
    if (ext == 0) {
        return HandGesture::Fist;
    }
    return HandGesture::Unknown;
}
