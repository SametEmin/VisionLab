#include "visionlab/pose/estimator.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float inter = (a & b).area();
    const float uni = a.area() + b.area() - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

}  // namespace

PoseEstimator::PoseEstimator(const std::string& model_path, PoseConfig config)
    : config_(std::move(config)),
      env_(ORT_LOGGING_LEVEL_WARNING, "pose_estimator") {
    session_options_.SetIntraOpNumThreads(4);
    session_options_.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);

#if defined(USE_CUDA)
    if (config_.use_cuda) {
        OrtCUDAProviderOptions cuda_opts{};
        session_options_.AppendExecutionProvider_CUDA(cuda_opts);
    }
#else
    if (config_.use_cuda) {
        std::cerr << "[warn] CUDA requested but this build has no CUDA EP; "
                     "using CPU.\n";
    }
#endif

#if defined(_WIN32)
    const std::wstring wpath(model_path.begin(), model_path.end());
    session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(),
                                              session_options_);
#else
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(),
                                              session_options_);
#endif

    Ort::AllocatorWithDefaultOptions allocator;

    const size_t n_in = session_->GetInputCount();
    input_names_.reserve(n_in);
    for (size_t i = 0; i < n_in; ++i) {
        auto name = session_->GetInputNameAllocated(i, allocator);
        input_names_.emplace_back(name.get());
    }
    for (const auto& n : input_names_) {
        input_name_ptrs_.push_back(n.c_str());
    }

    const size_t n_out = session_->GetOutputCount();
    output_names_.reserve(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        auto name = session_->GetOutputNameAllocated(i, allocator);
        output_names_.emplace_back(name.get());
    }
    for (const auto& n : output_names_) {
        output_name_ptrs_.push_back(n.c_str());
    }

    // Prefer dynamic shape from the model; fall back to config.
    auto type_info = session_->GetInputTypeInfo(0);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    input_shape_ = tensor_info.GetShape();
    // Expected NCHW: [1, 3, H, W] — use config when dims are dynamic (-1)
    if (input_shape_.size() == 4) {
        if (input_shape_[2] > 0) {
            config_.input_height = static_cast<int>(input_shape_[2]);
        }
        if (input_shape_[3] > 0) {
            config_.input_width = static_cast<int>(input_shape_[3]);
        }
    }
    input_shape_ = {1, 3, config_.input_height, config_.input_width};

    std::cout << "[pose] loaded " << model_path
              << "  input=" << config_.input_width << "x"
              << config_.input_height << "\n";
}

cv::Mat PoseEstimator::letterbox(const cv::Mat& src, float& scale,
                                 int& pad_x, int& pad_y) const {
    const int tw = config_.input_width;
    const int th = config_.input_height;
    scale = std::min(static_cast<float>(tw) / src.cols,
                     static_cast<float>(th) / src.rows);
    const int nw = static_cast<int>(std::round(src.cols * scale));
    const int nh = static_cast<int>(std::round(src.rows * scale));
    pad_x = (tw - nw) / 2;
    pad_y = (th - nh) / 2;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh));

    cv::Mat out(th, tw, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(out(cv::Rect(pad_x, pad_y, nw, nh)));
    return out;
}

std::vector<int> PoseEstimator::nms(const std::vector<cv::Rect2f>& boxes,
                                    const std::vector<float>& scores,
                                    float iou_thresh) {
    std::vector<int> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<int> keep;
    std::vector<char> suppressed(order.size(), 0);
    for (size_t i = 0; i < order.size(); ++i) {
        const int idx = order[i];
        if (suppressed[idx]) {
            continue;
        }
        keep.push_back(idx);
        for (size_t j = i + 1; j < order.size(); ++j) {
            const int jdx = order[j];
            if (suppressed[jdx]) {
                continue;
            }
            if (iou(boxes[idx], boxes[jdx]) > iou_thresh) {
                suppressed[jdx] = 1;
            }
        }
    }
    return keep;
}

std::vector<Pose> PoseEstimator::infer(const cv::Mat& bgr) {
    if (bgr.empty()) {
        throw std::runtime_error("empty input image");
    }

    float scale = 1.f;
    int pad_x = 0, pad_y = 0;
    cv::Mat lb = letterbox(bgr, scale, pad_x, pad_y);

    // BGR -> RGB, HWC -> CHW, normalize to [0,1]
    cv::Mat rgb;
    cv::cvtColor(lb, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

    const int H = config_.input_height;
    const int W = config_.input_width;
    std::vector<float> input_tensor(1 * 3 * H * W);
    // CHW
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(input_tensor.data() + c * H * W, channels[c].ptr<float>(),
                    H * W * sizeof(float));
    }

    Ort::MemoryInfo mem =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(
        mem, input_tensor.data(), input_tensor.size(), input_shape_.data(),
        input_shape_.size());

    auto outputs = session_->Run(Ort::RunOptions{nullptr},
                                 input_name_ptrs_.data(), &input, 1,
                                 output_name_ptrs_.data(),
                                 output_name_ptrs_.size());

    // YOLOv8-pose output is typically [1, 56, N] where
    // 56 = 4 (box xywh) + 1 (score) + 17*3 (kpt x,y,conf)
    // OR [1, N, 56] depending on export. Detect layout by shape.
    float* data = outputs[0].GetTensorMutableData<float>();
    auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();

    int num_attrs = 0;
    int num_preds = 0;
    bool attrs_first = true;  // [1, 56, N]

    if (shape.size() == 3) {
        // shape[0] is batch
        if (shape[1] < shape[2]) {
            // [1, 56, N]
            num_attrs = static_cast<int>(shape[1]);
            num_preds = static_cast<int>(shape[2]);
            attrs_first = true;
        } else {
            // [1, N, 56]
            num_preds = static_cast<int>(shape[1]);
            num_attrs = static_cast<int>(shape[2]);
            attrs_first = false;
        }
    } else if (shape.size() == 2) {
        // [N, 56]
        num_preds = static_cast<int>(shape[0]);
        num_attrs = static_cast<int>(shape[1]);
        attrs_first = false;
    } else {
        throw std::runtime_error("unexpected output rank " +
                                 std::to_string(shape.size()));
    }

    const int num_kpts = (num_attrs - 5) / 3;  // expect 17
    if (num_kpts <= 0) {
        throw std::runtime_error("cannot parse keypoint count from attrs=" +
                                 std::to_string(num_attrs));
    }

    auto at = [&](int pred, int attr) -> float {
        if (attrs_first) {
            // data[attr * num_preds + pred]
            return data[attr * num_preds + pred];
        }
        // data[pred * num_attrs + attr]
        return data[pred * num_attrs + attr];
    };

    std::vector<cv::Rect2f> boxes;
    std::vector<float> scores;
    std::vector<std::vector<Keypoint>> all_kpts;
    boxes.reserve(num_preds);
    scores.reserve(num_preds);
    all_kpts.reserve(num_preds);

    for (int i = 0; i < num_preds; ++i) {
        const float score = at(i, 4);
        if (score < config_.conf_threshold) {
            continue;
        }

        // xywh center format in letterboxed space
        const float cx = at(i, 0);
        const float cy = at(i, 1);
        const float w = at(i, 2);
        const float h = at(i, 3);

        cv::Rect2f box(cx - w * 0.5f, cy - h * 0.5f, w, h);

        std::vector<Keypoint> kpts(num_kpts);
        for (int k = 0; k < num_kpts; ++k) {
            const int base = 5 + k * 3;
            kpts[k].x = at(i, base + 0);
            kpts[k].y = at(i, base + 1);
            kpts[k].confidence = at(i, base + 2);
        }

        boxes.push_back(box);
        scores.push_back(score);
        all_kpts.push_back(std::move(kpts));
    }

    const auto keep = nms(boxes, scores, config_.iou_threshold);

    // Map letterbox coords -> original image
    const float inv_scale = 1.f / scale;
    std::vector<Pose> poses;
    poses.reserve(keep.size());

    for (int idx : keep) {
        Pose pose;
        pose.score = scores[idx];

        auto map_xy = [&](float x, float y) -> std::pair<float, float> {
            const float ox = (x - static_cast<float>(pad_x)) * inv_scale;
            const float oy = (y - static_cast<float>(pad_y)) * inv_scale;
            return {ox, oy};
        };

        auto [bx, by] = map_xy(boxes[idx].x, boxes[idx].y);
        auto [bx2, by2] =
            map_xy(boxes[idx].x + boxes[idx].width,
                   boxes[idx].y + boxes[idx].height);
        pose.bbox = cv::Rect2f(bx, by, bx2 - bx, by2 - by);

        pose.keypoints.resize(all_kpts[idx].size());
        for (size_t k = 0; k < all_kpts[idx].size(); ++k) {
            auto [kx, ky] = map_xy(all_kpts[idx][k].x, all_kpts[idx][k].y);
            pose.keypoints[k].x = kx;
            pose.keypoints[k].y = ky;
            pose.keypoints[k].confidence = all_kpts[idx][k].confidence;
        }
        poses.push_back(std::move(pose));
    }

    return poses;
}

cv::Mat PoseEstimator::draw(const cv::Mat& bgr,
                            const std::vector<Pose>& poses) const {
    cv::Mat vis = bgr.clone();
    const auto& edges = coco_skeleton();

    // Distinct colors per joint for readability
    static const cv::Scalar kpt_color(0, 255, 255);
    static const cv::Scalar bone_color(0, 255, 0);
    static const cv::Scalar box_color(255, 128, 0);

    for (const auto& pose : poses) {
        // Bounding box
        cv::rectangle(vis, pose.bbox, box_color, 2);
        const std::string label =
            cv::format("person %.2f", pose.score);
        cv::putText(vis, label,
                    cv::Point(static_cast<int>(pose.bbox.x),
                              std::max(0, static_cast<int>(pose.bbox.y) - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1);

        // Bones
        for (const auto& [a, b] : edges) {
            if (a >= static_cast<int>(pose.keypoints.size()) ||
                b >= static_cast<int>(pose.keypoints.size())) {
                continue;
            }
            const auto& ka = pose.keypoints[a];
            const auto& kb = pose.keypoints[b];
            if (ka.confidence < config_.kpt_threshold ||
                kb.confidence < config_.kpt_threshold) {
                continue;
            }
            cv::line(vis,
                     cv::Point(static_cast<int>(ka.x), static_cast<int>(ka.y)),
                     cv::Point(static_cast<int>(kb.x), static_cast<int>(kb.y)),
                     bone_color, 2, cv::LINE_AA);
        }

        // Joints
        for (const auto& kp : pose.keypoints) {
            if (kp.confidence < config_.kpt_threshold) {
                continue;
            }
            cv::circle(vis,
                       cv::Point(static_cast<int>(kp.x), static_cast<int>(kp.y)),
                       3, kpt_color, -1, cv::LINE_AA);
        }
    }
    return vis;
}
