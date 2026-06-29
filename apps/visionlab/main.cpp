// VisionLab — macOS C++ app. Live mode: blur + zoom + grayscale only.
// Improved multi-orient hand detection.

#include "visionlab/core/paths.hpp"
#include "visionlab/hand/effects.hpp"
#include "visionlab/hand/gesture.hpp"
#include "visionlab/hand/smooth.hpp"
#include "visionlab/hand/tracker.hpp"
#include "visionlab/platform/macos_dialogs.hpp"
#include "visionlab/pose/pipeline.hpp"
#include "visionlab/platform/session_capture.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const char* kWinMenu = "VisionLab";
const char* kWinLive = "VisionLab — Live";

void draw_menu(cv::Mat& canvas, int highlight) {
    canvas.setTo(cv::Scalar(28, 28, 32));
    cv::putText(canvas, "VisionLab", cv::Point(40, 56),
                cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(0, 220, 255), 2);
    cv::putText(canvas, "Hands: pinch = blur | two hands = zoom | G = gray filter",
                cv::Point(40, 92), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(180, 180, 180), 1);

    const char* items[] = {
        "1  Live camera  (blur + zoom + optional gray)",
        "2  Process video — body pose",
        "3  Process video — hands",
        "4  Open outputs in Finder",
        "5  Build PDF from screenshots",
        "Q  Quit",
    };
    for (int i = 0; i < 6; ++i) {
        const cv::Scalar col =
            (highlight == i) ? cv::Scalar(0, 255, 180) : cv::Scalar(220, 220, 220);
        cv::putText(canvas, items[i], cv::Point(48, 150 + i * 42),
                    cv::FONT_HERSHEY_SIMPLEX, 0.58, col, 1);
    }
}

// Stable pinch edge detector
class PinchEdge {
public:
    bool update(bool pinching) {
        if (pinching) {
            ++hold_;
            if (!latched_ && hold_ >= 4) {
                latched_ = true;
                return true;
            }
        } else {
            hold_ = 0;
            latched_ = false;
        }
        return false;
    }

private:
    int hold_ = 0;
    bool latched_ = false;
};

void run_live_hands() {
    const std::string palm =
        visionlab_model("models/hand/palm_detection_mediapipe_2023feb.onnx");
    const std::string hand =
        visionlab_model("models/hand/handpose_estimation_mediapipe_2023feb.onnx");
    if (!fs::exists(palm) || !fs::exists(hand)) {
        macos_alert("Missing models",
                    "Hand ONNX models not found in Resources/models/hand/");
        return;
    }

    // Lower thresholds + multirot inside tracker for better detections
    HandTracker tracker(palm, hand, 0.30f, 0.40f);

    const std::string shots = visionlab_ensure_dir("report_shots");
    {
        std::ofstream wipe(shots + "/manifest.txt", std::ios::trunc);
    }
    SessionCapture capture(shots);

    // One Euro on joints for stable landmarks / pinch
    std::map<int, HandJointSmoother> smoothers;
    const JointSmoothMethod smooth_m = JointSmoothMethod::OneEuro;

    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        macos_alert("Camera",
                    "Cannot open camera. Check System Settings → Privacy → Camera.");
        return;
    }
    // Slightly higher res helps landmarks
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 960);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 540);
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);

    bool blur_on = false;
    bool gray_on = false;  // single filter
    float zoom = 1.f;
    float zoom_baseline = -1.f;
    const int blur_k = 45;
    // Slightly generous pinch (was vague / missed)
    const float pinch_ratio = 0.38f;
    PinchEdge pinch_edge;
    std::string pending_snap;
    int zoom_cd = 0;

    const double t0 =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();

    cv::namedWindow(kWinLive, cv::WINDOW_AUTOSIZE);
    cv::Mat frame;
    while (true) {
        if (!cap.read(frame) || frame.empty()) {
            continue;
        }
        const double t_sec =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count() -
            t0;

        auto hands = tracker.detect(frame, 2);
        for (auto& h : hands) {
            if (!smoothers.count(h.track_id)) {
                smoothers.emplace(h.track_id, HandJointSmoother(smooth_m));
            }
            smoothers[h.track_id].apply(h, t_sec);
        }

        // Any hand pinching? (simple, reliable control)
        bool any_pinch = false;
        for (const auto& h : hands) {
            const float thr = HandTracker::pinch_threshold(h, pinch_ratio);
            if (HandTracker::is_pinching(h, thr)) {
                any_pinch = true;
                break;
            }
        }
        if (pinch_edge.update(any_pinch)) {
            blur_on = !blur_on;
            pending_snap = blur_on ? "blur ON" : "blur OFF";
        }

        // Two-hand zoom (kept)
        if (hands.size() >= 2) {
            const float dx = hands[0].wrist.x - hands[1].wrist.x;
            const float dy = hands[0].wrist.y - hands[1].wrist.y;
            const float dist = std::sqrt(dx * dx + dy * dy);
            if (zoom_baseline < 0.f && dist > 50.f) {
                zoom_baseline = dist;
            }
            if (zoom_baseline > 50.f) {
                zoom = std::max(1.f, std::min(3.0f, dist / zoom_baseline));
            }
        } else {
            zoom_baseline = -1.f;
            zoom = 1.f + (zoom - 1.f) * 0.90f;
            if (zoom < 1.02f) {
                zoom = 1.f;
            }
        }

        cv::Mat display = apply_zoom(frame, zoom);
        if (gray_on) {
            apply_filter(display, FrameFilter::Gray);
        }
        if (blur_on) {
            cv::GaussianBlur(display, display, cv::Size(blur_k, blur_k), 0);
        }

        HandTracker::draw(display, hands, true, pinch_ratio);
        // Simple labels: track id only (no vague multi-gesture names)
        for (const auto& h : hands) {
            const bool p =
                HandTracker::is_pinching(h, HandTracker::pinch_threshold(h, pinch_ratio));
            cv::putText(display,
                        cv::format("hand #%d%s", h.track_id, p ? " PINCH" : ""),
                        cv::Point(static_cast<int>(h.bbox.x),
                                  std::max(20, static_cast<int>(h.bbox.y) - 8)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
        }

        cv::putText(display,
                    cv::format("blur=%s  gray=%s  zoom=%.2f  hands=%zu  | q menu  g gray  p shot",
                               blur_on ? "ON" : "off", gray_on ? "ON" : "off", zoom,
                               hands.size()),
                    cv::Point(8, 28), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    cv::Scalar(0, 255, 255), 1);
        cv::putText(display, "Pinch thumb+index = toggle blur | Two hands apart = zoom",
                    cv::Point(8, display.rows - 12), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                    cv::Scalar(200, 200, 200), 1);

        if (!pending_snap.empty()) {
            capture.save(display, pending_snap);
            pending_snap.clear();
        } else if (hands.size() >= 2 && zoom > 1.12f && --zoom_cd <= 0) {
            capture.save(display, cv::format("zoom x%.2f", zoom));
            zoom_cd = 50;
        }

        cv::imshow(kWinLive, display);
        const int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') {
            capture.save(display, "live end");
            break;
        }
        if (key == 'g' || key == 'G') {
            gray_on = !gray_on;
            capture.save(display, gray_on ? "gray ON" : "gray OFF");
        }
        if (key == 'p' || key == 'P') {
            capture.save(display, "manual shot");
        }
        if (key == 'b' || key == 'B') {
            blur_on = !blur_on;
        }
        if (key == 'z' || key == 'Z') {
            zoom = 1.f;
            zoom_baseline = -1.f;
        }
    }
    cv::destroyWindow(kWinLive);

    const fs::path pdf_bin = visionlab_resource_root() / "bin" / "report_pdf";
    const fs::path pdf_dev = fs::path("build") / "report_pdf";
    std::string pdf_cmd;
    const std::string shots_path = shots;
    if (fs::exists(pdf_bin)) {
        pdf_cmd = pdf_bin.string() + " --shots \"" + shots_path + "\" --out \"" +
                  (visionlab_resource_root() / "project_report.pdf").string() + "\"";
    } else if (fs::exists(pdf_dev)) {
        pdf_cmd = pdf_dev.string() + " --shots \"" + shots_path +
                  "\" --out project_report.pdf";
    }
    if (!pdf_cmd.empty()) {
        std::system(pdf_cmd.c_str());
        const auto pdf_path = visionlab_resource_root() / "project_report.pdf";
        if (fs::exists(pdf_path)) {
            macos_open_path(pdf_path.string().c_str());
        } else if (fs::exists("project_report.pdf")) {
            macos_open_path("project_report.pdf");
        }
    }
}

void run_pose_video() {
    const std::string video = macos_open_video_dialog();
    if (video.empty()) {
        return;
    }
    std::string model = visionlab_model("models/yolov8n-pose.onnx");
    if (!fs::exists(model)) {
        macos_alert("Missing model", "models/yolov8n-pose.onnx not found");
        return;
    }
    const std::string out_dir = visionlab_ensure_dir("mcp_out");
    const std::string stem = fs::path(video).stem().string();
    PipelineConfig cfg;
    cfg.model_path = model;
    cfg.video_path = video;
    cfg.out_video = out_dir + "/" + stem + "_pose_smooth.mp4";
    cfg.out_csv = out_dir + "/" + stem + "_poses.csv";
    cfg.out_json = out_dir + "/" + stem + "_poses.json";
    cfg.write_video = true;
    cfg.show = false;
    cfg.smooth.method = SmoothMethod::OneEuro;
    try {
        PosePipeline pipe(cfg);
        PipelineResult res = pipe.run();
        std::ostringstream msg;
        msg << "Frames: " << res.frame_count
            << "\nTracks: " << res.tracks_smooth.size() << "\n\n"
            << cfg.out_video;
        macos_alert("Pose done", msg.str().c_str());
        macos_reveal_in_finder(cfg.out_video.c_str());
        macos_open_path(cfg.out_video.c_str());
    } catch (const std::exception& ex) {
        macos_alert("Pose error", ex.what());
    }
}

void run_hand_video() {
    const std::string video = macos_open_video_dialog();
    if (video.empty()) {
        return;
    }
    const std::string palm =
        visionlab_model("models/hand/palm_detection_mediapipe_2023feb.onnx");
    const std::string handm =
        visionlab_model("models/hand/handpose_estimation_mediapipe_2023feb.onnx");
    if (!fs::exists(palm) || !fs::exists(handm)) {
        macos_alert("Missing models", "Hand models not in Resources");
        return;
    }
    const std::string out_dir = visionlab_ensure_dir("mcp_out");
    const std::string stem = fs::path(video).stem().string();
    const std::string out_video = out_dir + "/" + stem + "_hands.mp4";
    try {
        HandTracker tracker(palm, handm, 0.30f, 0.40f);
        cv::VideoCapture cap(video);
        if (!cap.isOpened()) {
            macos_alert("Error", "Cannot open video");
            return;
        }
        const double fps = std::max(1.0, cap.get(cv::CAP_PROP_FPS));
        const int w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        const int h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        cv::VideoWriter writer(out_video,
                               cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                               cv::Size(w, h));
        cv::Mat frame;
        int n = 0;
        while (cap.read(frame)) {
            auto hands = tracker.detect(frame, 2);
            HandTracker::draw(frame, hands, true, 0.38f);
            writer.write(frame);
            ++n;
            if ((n % 30) == 0) {
                cv::waitKey(1);
            }
        }
        std::ostringstream msg;
        msg << "Frames: " << n << "\n" << out_video;
        macos_alert("Hands done", msg.str().c_str());
        macos_reveal_in_finder(out_video.c_str());
        macos_open_path(out_video.c_str());
    } catch (const std::exception& ex) {
        macos_alert("Hand video error", ex.what());
    }
}

void open_outputs() {
    macos_reveal_in_finder(visionlab_ensure_dir("mcp_out").c_str());
}

void build_pdf() {
    const std::string shots = visionlab_ensure_dir("report_shots");
    fs::path pdf_bin = visionlab_resource_root() / "bin" / "report_pdf";
    if (!fs::exists(pdf_bin)) {
        pdf_bin = fs::path("build") / "report_pdf";
    }
    if (!fs::exists(pdf_bin)) {
        macos_alert("PDF", "report_pdf not found");
        return;
    }
    const std::string out_pdf =
        (visionlab_resource_root() / "project_report.pdf").string();
    std::system((pdf_bin.string() + " --shots \"" + shots + "\" --out \"" +
                 out_pdf + "\"")
                    .c_str());
    if (fs::exists(out_pdf)) {
        macos_open_path(out_pdf.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--live") {
        run_live_hands();
        return 0;
    }

    const auto root = visionlab_resource_root();
    std::error_code ec;
    fs::current_path(root, ec);

    int sel = 0;
    cv::Mat menu(480, 800, CV_8UC3);
    cv::namedWindow(kWinMenu, cv::WINDOW_AUTOSIZE);

    while (true) {
        draw_menu(menu, sel);
        cv::imshow(kWinMenu, menu);
        const int key = cv::waitKey(30);
        if (key == 27 || key == 'q' || key == 'Q') {
            break;
        }
        auto run = [&](int mode) {
            cv::destroyWindow(kWinMenu);
            switch (mode) {
                case 0:
                    run_live_hands();
                    break;
                case 1:
                    run_pose_video();
                    break;
                case 2:
                    run_hand_video();
                    break;
                case 3:
                    open_outputs();
                    break;
                case 4:
                    build_pdf();
                    break;
            }
            cv::namedWindow(kWinMenu, cv::WINDOW_AUTOSIZE);
        };
        if (key == '1') {
            run(0);
        } else if (key == '2') {
            run(1);
        } else if (key == '3') {
            run(2);
        } else if (key == '4') {
            open_outputs();
        } else if (key == '5') {
            build_pdf();
        }
    }
    cv::destroyAllWindows();
    return 0;
}
