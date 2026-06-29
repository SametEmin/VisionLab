#pragma once

#include <opencv2/core.hpp>

#include <fstream>
#include <string>
#include <string_view>

class SessionCapture {
public:
    explicit SessionCapture(std::string out_dir);

    // caption as string_view avoids temporary std::string at call sites when possible
    std::string save(const cv::Mat& bgr, std::string_view caption);

    const std::string& dir() const noexcept { return dir_; }
    int count() const noexcept { return count_; }

private:
    std::string dir_;
    int count_ = 0;
    std::ofstream manifest_;
    cv::Mat canvas_;  // reused caption overlay buffer
    std::string path_buf_;
    std::string name_buf_;
};
