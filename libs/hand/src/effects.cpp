#include "visionlab/hand/effects.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

const char* filter_name(FrameFilter f) {
    switch (f) {
        case FrameFilter::None:
            return "none";
        case FrameFilter::Gray:
            return "gray";
        case FrameFilter::Sepia:
            return "sepia";
        case FrameFilter::Edges:
            return "edges";
        case FrameFilter::Invert:
            return "invert";
        case FrameFilter::Blur:
            return "blur";
        case FrameFilter::Cool:
            return "cool";
        case FrameFilter::Warm:
            return "warm";
        default:
            return "?";
    }
}

FrameFilter next_filter(FrameFilter f) {
    int i = static_cast<int>(f) + 1;
    if (i >= static_cast<int>(FrameFilter::Count)) {
        i = 0;
    }
    return static_cast<FrameFilter>(i);
}

FrameFilter prev_filter(FrameFilter f) {
    int i = static_cast<int>(f) - 1;
    if (i < 0) {
        i = static_cast<int>(FrameFilter::Count) - 1;
    }
    return static_cast<FrameFilter>(i);
}

void apply_filter(cv::Mat& bgr, FrameFilter f, int blur_ksize) {
    if (f == FrameFilter::None || bgr.empty()) {
        return;
    }
    if (blur_ksize % 2 == 0) {
        ++blur_ksize;
    }
    switch (f) {
        case FrameFilter::Gray: {
            cv::Mat g;
            cv::cvtColor(bgr, g, cv::COLOR_BGR2GRAY);
            cv::cvtColor(g, bgr, cv::COLOR_GRAY2BGR);
            break;
        }
        case FrameFilter::Sepia: {
            cv::Mat m = (cv::Mat_<float>(3, 3) << 0.272, 0.534, 0.131, 0.349,
                         0.686, 0.168, 0.393, 0.769, 0.189);
            cv::transform(bgr, bgr, m);
            break;
        }
        case FrameFilter::Edges: {
            cv::Mat g, e;
            cv::cvtColor(bgr, g, cv::COLOR_BGR2GRAY);
            cv::Canny(g, e, 60, 150);
            cv::cvtColor(e, bgr, cv::COLOR_GRAY2BGR);
            break;
        }
        case FrameFilter::Invert:
            cv::bitwise_not(bgr, bgr);
            break;
        case FrameFilter::Blur:
            cv::GaussianBlur(bgr, bgr, cv::Size(blur_ksize, blur_ksize), 0);
            break;
        case FrameFilter::Cool:
            bgr.forEach<cv::Vec3b>([](cv::Vec3b& p, const int*) {
                p[0] = cv::saturate_cast<uchar>(p[0] * 1.15f);  // B
                p[2] = cv::saturate_cast<uchar>(p[2] * 0.90f);  // R
            });
            break;
        case FrameFilter::Warm:
            bgr.forEach<cv::Vec3b>([](cv::Vec3b& p, const int*) {
                p[2] = cv::saturate_cast<uchar>(p[2] * 1.15f);
                p[0] = cv::saturate_cast<uchar>(p[0] * 0.90f);
            });
            break;
        default:
            break;
    }
}

cv::Mat apply_zoom(const cv::Mat& bgr, float zoom) {
    zoom = std::max(1.f, std::min(zoom, 4.f));
    if (zoom <= 1.001f) {
        return bgr.clone();
    }
    const int w = bgr.cols;
    const int h = bgr.rows;
    const int nw = std::max(1, static_cast<int>(w / zoom));
    const int nh = std::max(1, static_cast<int>(h / zoom));
    const int x0 = (w - nw) / 2;
    const int y0 = (h - nh) / 2;
    cv::Mat crop = bgr(cv::Rect(x0, y0, nw, nh));
    cv::Mat out;
    cv::resize(crop, out, bgr.size(), 0, 0, cv::INTER_LINEAR);
    return out;
}
