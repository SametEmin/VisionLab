// MCP (Model Context Protocol) server in C++ — stdio + Content-Length framing.
// VisionLab-fork contributions: open PRs against SametEmin/VisionLab (see docs/CONTRIBUTING_MCP.md).
// Tools accept video file paths and produce annotated outputs (pose / hands),
// matching the offline behavior of pose_pipeline and hand processing.
//
// Run:
//   ./build/mcp_video_server
// Configure MCP client with command = that binary, cwd = project root.
//
// Depends: nlohmann_json, OpenCV, ONNX Runtime (pose), existing pipeline code.

#include "visionlab/hand/effects.hpp"
#include "visionlab/hand/gesture.hpp"
#include "visionlab/hand/smooth.hpp"
#include "visionlab/hand/tracker.hpp"
#include "visionlab/pose/pipeline.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <algorithm>
#include <map>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

std::string read_message() {
    // MCP stdio: headers ending with \r\n\r\n, then body of Content-Length bytes
    std::string headers;
    std::string line;
    int content_length = -1;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            break;
        }
        headers += line;
        headers += '\n';
        const std::string key = "Content-Length:";
        if (line.size() >= key.size() &&
            line.compare(0, key.size(), key) == 0) {
            content_length = std::stoi(line.substr(key.size()));
        }
    }
    if (content_length < 0) {
        // Fallback: treat first non-empty line as full JSON (dev convenience)
        if (!headers.empty()) {
            // last header line might be JSON if client sent NDJSON
            auto pos = headers.find('{');
            if (pos != std::string::npos) {
                return headers.substr(pos);
            }
        }
        return {};
    }
    std::string body(static_cast<size_t>(content_length), '\0');
    std::cin.read(body.data(), content_length);
    return body;
}

void write_message(const json& msg) {
    const std::string body = msg.dump();
    std::cout << "Content-Length: " << body.size() << "\r\n\r\n" << body
              << std::flush;
}

json tool_result_text(const std::string& text, bool is_error = false) {
    json content = json::array();
    content.push_back({{"type", "text"}, {"text", text}});
    json result = {{"content", content}};
    if (is_error) {
        result["isError"] = true;
    }
    return result;
}

json make_response(const json& id, const json& result) {
    return {{"jsonrpc", "2.0"}, {"id", id}, {"result", result}};
}

json make_error(const json& id, int code, const std::string& message) {
    return {{"jsonrpc", "2.0"},
            {"id", id},
            {"error", {{"code", code}, {"message", message}}}};
}

// --- Tool: process_pose_video ---
json run_pose_video(const json& args) {
    const std::string video = args.value("video_path", "");
    if (video.empty() || !fs::exists(video)) {
        return tool_result_text("video_path missing or not found: " + video,
                                true);
    }
    std::string model = args.value(
        "model_path", "models/yolov8n-pose.onnx");
    if (!fs::exists(model)) {
        model = "models/yolov8n-pose.onnx";
    }
    if (!fs::exists(model)) {
        return tool_result_text("pose model not found: " + model, true);
    }

    const std::string stem = fs::path(video).stem().string();
    const std::string out_dir = args.value("out_dir", "mcp_out");
    fs::create_directories(out_dir);

    PipelineConfig cfg;
    cfg.model_path = model;
    cfg.video_path = video;
    cfg.out_video = out_dir + "/" + stem + "_pose_smooth.mp4";
    cfg.out_csv = out_dir + "/" + stem + "_poses.csv";
    cfg.out_json = out_dir + "/" + stem + "_poses.json";
    cfg.write_video = args.value("write_video", true);
    cfg.render_raw = args.value("render_raw", false);
    cfg.show = false;
    cfg.detector.conf_threshold = args.value("conf", 0.25f);
    cfg.smooth.method = parse_smooth_method(args.value("smooth", "one_euro"));

    const auto t0 = std::chrono::steady_clock::now();
    PosePipeline pipe(cfg);
    PipelineResult res = pipe.run();
    const auto t1 = std::chrono::steady_clock::now();
    const double sec =
        std::chrono::duration<double>(t1 - t0).count();

    std::ostringstream oss;
    oss << "Pose pipeline complete\n"
        << "  frames: " << res.frame_count << "\n"
        << "  tracks: " << res.tracks_smooth.size() << "\n"
        << "  fps_src: " << res.fps << "\n"
        << "  size: " << res.width << "x" << res.height << "\n"
        << "  smooth: " << smooth_method_name(cfg.smooth.method) << "\n"
        << "  elapsed_s: " << sec << "\n"
        << "  out_video: " << cfg.out_video << "\n"
        << "  out_csv: " << cfg.out_csv << "\n"
        << "  out_json: " << cfg.out_json << "\n";

    json structured = {
        {"frame_count", res.frame_count},
        {"tracks", res.tracks_smooth.size()},
        {"fps", res.fps},
        {"width", res.width},
        {"height", res.height},
        {"out_video", cfg.out_video},
        {"out_csv", cfg.out_csv},
        {"out_json", cfg.out_json},
        {"smooth", smooth_method_name(cfg.smooth.method)},
    };
    oss << "\nJSON:\n" << structured.dump(2);
    return tool_result_text(oss.str());
}

// --- Tool: process_hand_video (landmarks + optional filters overlay) ---
json run_hand_video(const json& args) {
    const std::string video = args.value("video_path", "");
    if (video.empty() || !fs::exists(video)) {
        return tool_result_text("video_path missing or not found: " + video,
                                true);
    }
    const std::string palm = args.value(
        "palm_model", "models/hand/palm_detection_mediapipe_2023feb.onnx");
    const std::string hand = args.value(
        "hand_model", "models/hand/handpose_estimation_mediapipe_2023feb.onnx");
    if (!fs::exists(palm) || !fs::exists(hand)) {
        return tool_result_text("hand models not found under models/hand/", true);
    }

    const std::string stem = fs::path(video).stem().string();
    const std::string out_dir = args.value("out_dir", "mcp_out");
    fs::create_directories(out_dir);
    const std::string out_video = out_dir + "/" + stem + "_hands.mp4";
    const bool apply_gray = args.value("filter_gray", false);
    const std::string smooth_s = args.value("smooth", "one_euro");
    JointSmoothMethod sm = JointSmoothMethod::OneEuro;
    if (smooth_s == "kalman") {
        sm = JointSmoothMethod::Kalman;
    } else if (smooth_s == "none") {
        sm = JointSmoothMethod::None;
    }

    HandTracker tracker(palm, hand);
    std::map<int, HandJointSmoother> smoothers;

    cv::VideoCapture cap(video);
    if (!cap.isOpened()) {
        return tool_result_text("failed to open video", true);
    }
    const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
    const int w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    cv::VideoWriter writer(out_video, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           fps, cv::Size(w, h));
    if (!writer.isOpened()) {
        return tool_result_text("failed to open writer: " + out_video, true);
    }

    int frames = 0;
    int max_hands_seen = 0;
    double t_acc = 0.0;
    cv::Mat frame;
    const auto t0 = std::chrono::steady_clock::now();
    while (cap.read(frame)) {
        if (frame.empty()) {
            break;
        }
        const double t_sec = frames / fps;
        const auto a = std::chrono::steady_clock::now();
        auto hands = tracker.detect(frame, 2);
        for (auto& hh : hands) {
            if (!smoothers.count(hh.track_id)) {
                smoothers.emplace(hh.track_id, HandJointSmoother(sm));
            }
            smoothers[hh.track_id].apply(hh, t_sec);
        }
        const auto b = std::chrono::steady_clock::now();
        t_acc += std::chrono::duration<double, std::milli>(b - a).count();
        max_hands_seen =
            std::max(max_hands_seen, static_cast<int>(hands.size()));

        cv::Mat display = frame.clone();
        if (apply_gray) {
            apply_filter(display, FrameFilter::Gray);
        }
        HandTracker::draw(display, hands, true, 0.30f);
        for (const auto& hh : hands) {
            const HandGesture g = classify_gesture(hh, 0.30f);
            cv::putText(display,
                        cv::format("#%d %s z=%.1f", hh.track_id, gesture_name(g),
                                   mean_depth_z(hh)),
                        cv::Point(static_cast<int>(hh.bbox.x),
                                  static_cast<int>(hh.bbox.y) - 8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255),
                        1);
        }
        writer.write(display);
        ++frames;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double wall =
        std::chrono::duration<double>(t1 - t0).count();

    std::ostringstream oss;
    oss << "Hand video processing complete\n"
        << "  frames: " << frames << "\n"
        << "  max_hands_in_frame: " << max_hands_seen << "\n"
        << "  avg_detect_ms: " << (frames ? t_acc / frames : 0) << "\n"
        << "  wall_s: " << wall << "\n"
        << "  out_video: " << out_video << "\n";
    json structured = {{"frames", frames},
                       {"max_hands", max_hands_seen},
                       {"out_video", out_video},
                       {"avg_detect_ms", frames ? t_acc / frames : 0.0}};
    oss << "\nJSON:\n" << structured.dump(2);
    return tool_result_text(oss.str());
}

json tools_list() {
    return {
        {"tools",
         json::array(
             {json{{"name", "process_pose_video"},
                   {"description",
                    "Run C++ pose estimation + temporal smoothing on a video "
                    "(YOLOv8-pose ONNX). Writes smoothed overlay video, CSV, "
                    "and JSON trajectories."},
                   {"inputSchema",
                    {{"type", "object"},
                     {"properties",
                      {{"video_path",
                        {{"type", "string"},
                         {"description", "Absolute or project-relative video path"}}},
                       {"model_path",
                        {{"type", "string"},
                         {"description", "ONNX pose model (default models/yolov8n-pose.onnx)"}}},
                       {"out_dir", {{"type", "string"}, {"default", "mcp_out"}}},
                       {"smooth",
                        {{"type", "string"},
                         {"description", "none|ema|one_euro|kalman|savgol"},
                         {"default", "one_euro"}}},
                       {"conf", {{"type", "number"}, {"default", 0.25}}},
                       {"write_video", {{"type", "boolean"}, {"default", true}}},
                       {"render_raw", {{"type", "boolean"}, {"default", false}}}}},
                     {"required", json::array({"video_path"})}}}},
              json{{"name", "process_hand_video"},
                   {"description",
                    "Run C++ MediaPipe-style hand tracking on a video, draw "
                    "skeletons/gestures, optional gray filter, write MP4."},
                   {"inputSchema",
                    {{"type", "object"},
                     {"properties",
                      {{"video_path", {{"type", "string"}}},
                       {"out_dir", {{"type", "string"}, {"default", "mcp_out"}}},
                       {"smooth",
                        {{"type", "string"},
                         {"description", "one_euro|kalman|none"},
                         {"default", "one_euro"}}},
                       {"filter_gray", {{"type", "boolean"}, {"default", false}}},
                       {"palm_model", {{"type", "string"}}},
                       {"hand_model", {{"type", "string"}}}}},
                     {"required", json::array({"video_path"})}}}},
              json{{"name", "ping"},
                   {"description", "Health check; returns server identity."},
                   {"inputSchema",
                    {{"type", "object"}, {"properties", json::object()}}}}})}};
}

json handle_request(const json& req) {
    const std::string method = req.value("method", "");
    json id = nullptr;
    if (req.contains("id")) {
        id = req["id"];
    }

    if (method == "initialize") {
        return make_response(
            id, {{"protocolVersion", "2024-11-05"},
                 {"capabilities", {{"tools", json::object()}}},
                 {"serverInfo",
                  {{"name", "cpp-video-mcp"}, {"version", "1.0.0"}}}});
    }
    if (method == "notifications/initialized" || method == "initialized") {
        return json();  // no response for notifications
    }
    if (method == "tools/list") {
        return make_response(id, tools_list());
    }
    if (method == "tools/call") {
        const json params = req.value("params", json::object());
        const std::string name = params.value("name", "");
        const json args = params.value("arguments", json::object());
        try {
            if (name == "process_pose_video") {
                return make_response(id, run_pose_video(args));
            }
            if (name == "process_hand_video") {
                return make_response(id, run_hand_video(args));
            }
            if (name == "ping") {
                return make_response(
                    id, tool_result_text("cpp-video-mcp ok (C++17, OpenCV, ORT)"));
            }
            return make_response(
                id, tool_result_text("unknown tool: " + name, true));
        } catch (const std::exception& ex) {
            return make_response(id, tool_result_text(ex.what(), true));
        }
    }
    if (method == "ping") {
        // some clients ping at root
        return make_response(id, json::object());
    }

    // Notifications without id
    if (id.is_null()) {
        return json();
    }
    return make_error(id, -32601, "Method not found: " + method);
}

}  // namespace

int main() {
    // Critical for VS Code / MCP hosts: no block buffering on stdio pipes
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stdin, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    std::ios::sync_with_stdio(true);
    std::cout << std::unitbuf;
    // Log to stderr only — stdout is MCP traffic
    std::cerr << "[mcp_video_server] C++ MCP server starting (stdio)\n";
    std::cerr << "[mcp_video_server] tools: process_pose_video, "
                 "process_hand_video, ping\n";

    while (std::cin.good()) {
        const std::string raw = read_message();
        if (raw.empty()) {
            if (std::cin.eof()) {
                break;
            }
            continue;
        }
        try {
            const json req = json::parse(raw);
            // batch not supported
            if (req.is_array()) {
                for (const auto& item : req) {
                    json resp = handle_request(item);
                    if (!resp.is_null() && !resp.empty()) {
                        write_message(resp);
                    }
                }
            } else {
                json resp = handle_request(req);
                if (!resp.is_null() && !resp.empty()) {
                    write_message(resp);
                }
            }
        } catch (const std::exception& ex) {
            std::cerr << "[mcp_video_server] parse/handle error: " << ex.what()
                      << "\n";
            write_message(make_error(nullptr, -32700, ex.what()));
        }
    }
    std::cerr << "[mcp_video_server] exit\n";
    return 0;
}
