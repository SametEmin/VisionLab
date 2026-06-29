#pragma once

#include "visionlab/pose/types.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

struct PoseConfig {
    int input_width = 640;
    int input_height = 640;
    float conf_threshold = 0.25f;
    float iou_threshold = 0.45f;
    float kpt_threshold = 0.3f;
    bool use_cuda = false;
};

class PoseEstimator {
public:
    explicit PoseEstimator(const std::string& model_path,
                           PoseConfig config = {});

    std::vector<Pose> infer(const cv::Mat& bgr);

    cv::Mat draw(const cv::Mat& bgr, const std::vector<Pose>& poses) const;

    const PoseConfig& config() const { return config_; }

private:
    cv::Mat letterbox(const cv::Mat& src, float& scale, int& pad_x,
                      int& pad_y) const;

    static std::vector<int> nms(const std::vector<cv::Rect2f>& boxes,
                                const std::vector<float>& scores,
                                float iou_thresh);

    PoseConfig config_;
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<const char*> input_name_ptrs_;
    std::vector<const char*> output_name_ptrs_;
    std::vector<int64_t> input_shape_;
};
