#include "visionlab/pose/pipeline.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {

cv::Mat draw_tracks_on_frame(const cv::Mat& bgr, int frame_index,
                             const std::vector<PoseTrack>& tracks,
                             const cv::Scalar& bone_color,
                             const cv::Scalar& kpt_color,
                             const cv::Scalar& box_color, float kpt_thresh,
                             int thickness) {
    cv::Mat vis = bgr;
    const auto& edges = coco_skeleton();

    for (const auto& tr : tracks) {
        // Find sample for this frame (tracks are sparse — binary search)
        auto it = std::lower_bound(
            tr.samples.begin(), tr.samples.end(), frame_index,
            [](const PoseTrack::Sample& s, int f) { return s.frame_index < f; });
        if (it == tr.samples.end() || it->frame_index != frame_index) {
            continue;
        }
        const Pose& pose = it->pose;

        cv::rectangle(vis, pose.bbox, box_color, thickness);
        cv::putText(vis, cv::format("id=%d %.2f", tr.track_id, pose.score),
                    cv::Point(static_cast<int>(pose.bbox.x),
                              std::max(0, static_cast<int>(pose.bbox.y) - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1);

        for (const auto& [a, b] : edges) {
            if (a >= static_cast<int>(pose.keypoints.size()) ||
                b >= static_cast<int>(pose.keypoints.size())) {
                continue;
            }
            const auto& ka = pose.keypoints[a];
            const auto& kb = pose.keypoints[b];
            if (ka.confidence < kpt_thresh || kb.confidence < kpt_thresh) {
                continue;
            }
            cv::line(vis,
                     cv::Point(static_cast<int>(ka.x), static_cast<int>(ka.y)),
                     cv::Point(static_cast<int>(kb.x), static_cast<int>(kb.y)),
                     bone_color, thickness, cv::LINE_AA);
        }
        for (const auto& kp : pose.keypoints) {
            if (kp.confidence < kpt_thresh) {
                continue;
            }
            cv::circle(vis,
                       cv::Point(static_cast<int>(kp.x), static_cast<int>(kp.y)),
                       3, kpt_color, -1, cv::LINE_AA);
        }
    }
    return vis;
}

// Escape JSON string
std::string json_escape(const std::string& s) {
    std::ostringstream o;
    for (char c : s) {
        switch (c) {
            case '"':
                o << "\\\"";
                break;
            case '\\':
                o << "\\\\";
                break;
            case '\n':
                o << "\\n";
                break;
            default:
                o << c;
        }
    }
    return o.str();
}

void write_track_json(std::ostream& os, const PoseTrack& tr) {
    os << "    {\n"
       << "      \"track_id\": " << tr.track_id << ",\n"
       << "      \"samples\": [\n";
    for (size_t i = 0; i < tr.samples.size(); ++i) {
        const auto& s = tr.samples[i];
        os << "        {\n"
           << "          \"frame\": " << s.frame_index << ",\n"
           << "          \"t\": " << s.timestamp_sec << ",\n"
           << "          \"score\": " << s.pose.score << ",\n"
           << "          \"bbox\": [" << s.pose.bbox.x << ", " << s.pose.bbox.y
           << ", " << s.pose.bbox.width << ", " << s.pose.bbox.height << "],\n"
           << "          \"keypoints\": [";
        for (size_t k = 0; k < s.pose.keypoints.size(); ++k) {
            const auto& kp = s.pose.keypoints[k];
            if (k) {
                os << ", ";
            }
            os << "[" << kp.x << ", " << kp.y << ", " << kp.confidence << "]";
        }
        os << "]\n"
           << "        }";
        if (i + 1 < tr.samples.size()) {
            os << ",";
        }
        os << "\n";
    }
    os << "      ]\n"
       << "    }";
}

}  // namespace

PosePipeline::PosePipeline(PipelineConfig config)
    : config_(std::move(config)) {}

PipelineResult PosePipeline::run() {
    if (config_.model_path.empty() || config_.video_path.empty()) {
        throw std::runtime_error("model_path and video_path are required");
    }

    PoseEstimator estimator(config_.model_path, config_.detector);
    PoseTracker tracker(config_.tracker);

    cv::VideoCapture cap(config_.video_path);
    if (!cap.isOpened()) {
        throw std::runtime_error("failed to open video: " + config_.video_path);
    }

    PipelineResult result;
    result.fps = cap.get(cv::CAP_PROP_FPS);
    if (result.fps < 1.0) {
        result.fps = 30.0;
    }
    result.width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    result.height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const int n_hint = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    if (n_hint > 0) {
        result.raw_frames.reserve(n_hint);
    }

    std::cout << "[pipeline] extract poses from " << config_.video_path
              << " (" << result.width << "x" << result.height << " @ "
              << result.fps << " fps)\n";

    cv::Mat frame;
    int frame_index = 0;
    const auto t0 = std::chrono::steady_clock::now();

    while (cap.read(frame)) {
        if (frame.empty()) {
            break;
        }
        const double t_sec = frame_index / result.fps;
        auto poses = estimator.infer(frame);
        tracker.update(poses, frame_index, t_sec);

        FramePoses fp;
        fp.frame_index = frame_index;
        fp.timestamp_sec = t_sec;
        fp.poses = std::move(poses);
        result.raw_frames.push_back(std::move(fp));

        ++frame_index;
        if (frame_index % 30 == 0) {
            std::cout << "  frame " << frame_index << "\r" << std::flush;
        }
    }
    result.frame_count = frame_index;
    const auto t1 = std::chrono::steady_clock::now();
    const double extract_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "\n[pipeline] extracted " << result.frame_count
              << " frames in " << extract_ms << " ms (avg "
              << (extract_ms / std::max(1, result.frame_count)) << " ms/frame)\n";

    result.tracks_raw = tracker.finalize();
    std::cout << "[pipeline] tracks: " << result.tracks_raw.size() << "\n";

    result.tracks_smooth = result.tracks_raw;  // deep copy samples
    smooth_tracks(result.tracks_smooth, config_.smooth, result.fps);
    std::cout << "[pipeline] smoothed with "
              << smooth_method_name(config_.smooth.method) << "\n";

    if (!config_.out_csv.empty()) {
        export_csv(config_.out_csv, result.tracks_smooth, result.fps);
        std::cout << "[pipeline] wrote " << config_.out_csv << "\n";
    }
    if (!config_.out_json.empty()) {
        export_json(config_.out_json, result, config_.smooth);
        std::cout << "[pipeline] wrote " << config_.out_json << "\n";
    }
    if (config_.write_video && !config_.out_video.empty()) {
        const std::vector<PoseTrack>* raw_ptr =
            config_.render_raw ? &result.tracks_raw : nullptr;
        render_video(config_.video_path, config_.out_video,
                     result.tracks_smooth, raw_ptr,
                     config_.detector.kpt_threshold, config_.show);
        std::cout << "[pipeline] wrote " << config_.out_video << "\n";
    }

    return result;
}

void PosePipeline::export_csv(const std::string& path,
                              const std::vector<PoseTrack>& tracks, double fps) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("cannot write csv: " + path);
    }
    ofs << "track_id,frame,time_sec,score,bbox_x,bbox_y,bbox_w,bbox_h";
    for (int k = 0; k < 17; ++k) {
        ofs << ',' << coco_keypoint_name(k) << "_x," << coco_keypoint_name(k)
            << "_y," << coco_keypoint_name(k) << "_conf";
    }
    ofs << "\n";
    ofs << std::fixed << std::setprecision(4);

    for (const auto& tr : tracks) {
        for (const auto& s : tr.samples) {
            ofs << tr.track_id << ',' << s.frame_index << ','
                << s.timestamp_sec << ',' << s.pose.score << ','
                << s.pose.bbox.x << ',' << s.pose.bbox.y << ','
                << s.pose.bbox.width << ',' << s.pose.bbox.height;
            for (int k = 0; k < 17; ++k) {
                float x = 0, y = 0, c = 0;
                if (k < static_cast<int>(s.pose.keypoints.size())) {
                    x = s.pose.keypoints[k].x;
                    y = s.pose.keypoints[k].y;
                    c = s.pose.keypoints[k].confidence;
                }
                ofs << ',' << x << ',' << y << ',' << c;
            }
            ofs << "\n";
        }
    }
    (void)fps;
}

void PosePipeline::export_json(const std::string& path,
                               const PipelineResult& result,
                               const SmoothConfig& smooth_cfg) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("cannot write json: " + path);
    }
    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n"
        << "  \"fps\": " << result.fps << ",\n"
        << "  \"frame_count\": " << result.frame_count << ",\n"
        << "  \"width\": " << result.width << ",\n"
        << "  \"height\": " << result.height << ",\n"
        << "  \"smooth_method\": \"" << smooth_method_name(smooth_cfg.method)
        << "\",\n"
        << "  \"tracks_smooth\": [\n";
    for (size_t i = 0; i < result.tracks_smooth.size(); ++i) {
        write_track_json(ofs, result.tracks_smooth[i]);
        if (i + 1 < result.tracks_smooth.size()) {
            ofs << ",";
        }
        ofs << "\n";
    }
    ofs << "  ],\n"
        << "  \"tracks_raw\": [\n";
    for (size_t i = 0; i < result.tracks_raw.size(); ++i) {
        write_track_json(ofs, result.tracks_raw[i]);
        if (i + 1 < result.tracks_raw.size()) {
            ofs << ",";
        }
        ofs << "\n";
    }
    ofs << "  ]\n"
        << "}\n";
    (void)json_escape;
}

void PosePipeline::render_video(const std::string& video_path,
                                const std::string& out_path,
                                const std::vector<PoseTrack>& tracks,
                                const std::vector<PoseTrack>* tracks_raw,
                                float kpt_threshold, bool show) {
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        throw std::runtime_error("failed to open video for render: " +
                                 video_path);
    }
    const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
    const int w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));

    cv::VideoWriter writer(out_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           fps, cv::Size(w, h));
    if (!writer.isOpened()) {
        throw std::runtime_error("failed to open video writer: " + out_path);
    }

    // Ensure tracks sorted for binary search
    auto sorted = tracks;
    for (auto& tr : sorted) {
        std::sort(tr.samples.begin(), tr.samples.end(),
                  [](const PoseTrack::Sample& a, const PoseTrack::Sample& b) {
                      return a.frame_index < b.frame_index;
                  });
    }
    std::vector<PoseTrack> sorted_raw;
    if (tracks_raw) {
        sorted_raw = *tracks_raw;
        for (auto& tr : sorted_raw) {
            std::sort(tr.samples.begin(), tr.samples.end(),
                      [](const PoseTrack::Sample& a,
                         const PoseTrack::Sample& b) {
                          return a.frame_index < b.frame_index;
                      });
        }
    }

    cv::Mat frame;
    int fi = 0;
    while (cap.read(frame)) {
        if (tracks_raw) {
            // Raw in muted red
            draw_tracks_on_frame(frame, fi, sorted_raw, cv::Scalar(80, 80, 200),
                                 cv::Scalar(80, 80, 220),
                                 cv::Scalar(60, 60, 180), kpt_threshold, 1);
        }
        // Smoothed in green / cyan
        draw_tracks_on_frame(frame, fi, sorted, cv::Scalar(0, 220, 0),
                             cv::Scalar(0, 255, 255), cv::Scalar(255, 128, 0),
                             kpt_threshold, 2);

        cv::putText(frame, cv::format("frame %d", fi), cv::Point(10, 28),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);
        writer.write(frame);
        if (show) {
            cv::imshow("pose_pipeline", frame);
            if (cv::waitKey(1) == 27) {
                break;
            }
        }
        ++fi;
    }
}
