#include "visionlab/platform/session_capture.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace fs = std::filesystem;

SessionCapture::SessionCapture(std::string out_dir) : dir_(std::move(out_dir)) {
    fs::create_directories(dir_);
    manifest_.open(dir_ + "/manifest.txt", std::ios::app);
    path_buf_.reserve(dir_.size() + 64);
    name_buf_.reserve(48);
}

std::string SessionCapture::save(const cv::Mat& bgr, std::string_view caption) {
    if (bgr.empty()) {
        return {};
    }
    ++count_;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    name_buf_.clear();
    {
        char tmp[64];
        std::snprintf(tmp, sizeof(tmp), "shot_%03d_%lld.jpg", count_,
                      static_cast<long long>(ms));
        name_buf_ = tmp;
    }
    path_buf_.assign(dir_);
    path_buf_.push_back('/');
    path_buf_.append(name_buf_);

    const cv::Mat* src = &bgr;
    cv::Mat gray_bgr;
    if (bgr.channels() == 1) {
        cv::cvtColor(bgr, gray_bgr, cv::COLOR_GRAY2BGR);
        src = &gray_bgr;
    }
    src->copyTo(canvas_);
    cv::rectangle(canvas_, cv::Rect(0, 0, canvas_.cols, 28), cv::Scalar(0, 0, 0),
                  -1);
    const std::string cap_vis(caption.substr(0, std::min<size_t>(90, caption.size())));
    cv::putText(canvas_, cap_vis, cv::Point(8, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 255, 255), 1);
    if (!cv::imwrite(path_buf_, canvas_)) {
        return {};
    }
    if (manifest_) {
        manifest_ << name_buf_ << '|';
        for (char c : caption) {
            manifest_.put((c == '\n' || c == '|') ? ' ' : c);
        }
        manifest_.put('\n');
        // flush only every few shots to cut syscalls
        if ((count_ & 3) == 0) {
            manifest_.flush();
        }
    }
    return path_buf_;
}
