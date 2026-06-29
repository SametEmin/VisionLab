#pragma once

#include "visionlab/hand/tracker.hpp"

#include <string>

// High-level hand gestures from MediaPipe 21 landmarks.
enum class HandGesture {
    Unknown = 0,
    OpenPalm,
    Fist,
    Pinch,
    Point,      // index only
    Peace,      // index + middle
    ThumbsUp,
    Gun,        // index + thumb (L shape, not pinching)
};

const char* gesture_name(HandGesture g);

// Classify one hand. pinch_ratio used for pinch threshold vs hand_scale.
HandGesture classify_gesture(const HandResult& hand, float pinch_ratio = 0.30f);

// Mean landmark z (MediaPipe: more negative often = closer to camera; we use relative).
float mean_depth_z(const HandResult& hand);
// Wrist-relative depth of fingertips (positive = tip closer to camera than wrist, model-dependent).
float tip_depth_vs_wrist(const HandResult& hand);
