#pragma once

#include <opencv2/core.hpp>

#include <string>

// Visual filters applied to the full frame (or a zoomed ROI).
enum class FrameFilter {
    None = 0,
    Gray,
    Sepia,
    Edges,
    Invert,
    Blur,
    Cool,
    Warm,
    Count
};

const char* filter_name(FrameFilter f);
FrameFilter next_filter(FrameFilter f);
FrameFilter prev_filter(FrameFilter f);

// Apply filter in-place on BGR image.
void apply_filter(cv::Mat& bgr, FrameFilter f, int blur_ksize = 31);

// Digital zoom about image center; zoom >= 1. Returns cropped+resized to original size.
cv::Mat apply_zoom(const cv::Mat& bgr, float zoom);

// Per-hand effect roles (assigned by side_label L/R or track order).
enum class HandRoleEffect {
    None = 0,
    CycleFilter,     // open palm / peace advances filter
    ToggleBlur,      // pinch toggles global blur (legacy)
    DepthTint,       // z modulates cool/warm mix
    PointCursor,     // draw cursor at index tip
};
