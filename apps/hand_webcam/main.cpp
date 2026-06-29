#include "visionlab/hand/effects.hpp"
#include "visionlab/hand/gesture.hpp"
#include "visionlab/hand/smooth.hpp"
#include "visionlab/hand/tracker.hpp"
#include "visionlab/platform/session_capture.hpp"
#include "visionlab/hand/async_detect.hpp"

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
#include <memory>
#include <string>
#include <string_view>
#include <vector>

// Gestures, per-hand effects, two-hand zoom, filters, One Euro / Kalman on x,y,z,
// depth HUD. Screenshots on feature use + key P; PDF via report_pdf on exit.

namespace fs = std::filesystem;

namespace {

void print_usage(const char* argv0) {
    std::cerr
        << "hand_webcam — gestures, filters, zoom, smoothing, depth, screenshots\n\n"
        << "Usage: " << argv0 << " [--camera N] [--width W] [--height H]\n"
        << "         [--palm path] [--hand path] [--smooth one_euro|kalman|none]\n"
        << "         [--shots dir]   screenshot folder (default report_shots)\n\n"
        << "Gestures:\n"
        << "  L open_palm / peace  -> next/prev filter (+ screenshot)\n"
        << "  L pinch              -> toggle blur overlay\n"
        << "  R pinch              -> toggle edge boost\n"
        << "  R hand depth (z)     -> warm/cool bias\n"
        << "  Two hands            -> zoom; fist resets zoom\n\n"
        << "Keys: q quit | f/F filter | s smooth | z zoom reset | b blur | p screenshot\n"
        << "On quit: builds project_report.pdf with C++ report_pdf (libharu)\n";
}

struct Args {
    int camera = 0;
    int width = 640;
    int height = 480;
    std::string palm = "models/hand/palm_detection_mediapipe_2023feb.onnx";
    std::string hand = "models/hand/handpose_estimation_mediapipe_2023feb.onnx";
    float pinch_ratio = 0.30f;
    std::string smooth = "one_euro";
    std::string shots_dir = "report_shots";
    bool async = true;  // overlap DNN with display (C++ thread)
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* n) {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing ") + n);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--camera") {
            a.camera = std::stoi(need("--camera"));
        } else if (arg == "--width") {
            a.width = std::stoi(need("--width"));
        } else if (arg == "--height") {
            a.height = std::stoi(need("--height"));
        } else if (arg == "--palm") {
            a.palm = need("--palm");
        } else if (arg == "--hand") {
            a.hand = need("--hand");
        } else if (arg == "--pinch-ratio") {
            a.pinch_ratio = std::stof(need("--pinch-ratio"));
        } else if (arg == "--smooth") {
            a.smooth = need("--smooth");
        } else if (arg == "--shots") {
            a.shots_dir = need("--shots");
        } else if (arg == "--async") {
            a.async = true;
        } else if (arg == "--sync") {
            a.async = false;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--backend" || arg == "--model") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                ++i;
            }
        } else {
            throw std::runtime_error("unknown: " + arg);
        }
    }
    return a;
}

JointSmoothMethod parse_smooth(const std::string& s) {
    if (s == "kalman") {
        return JointSmoothMethod::Kalman;
    }
    if (s == "none") {
        return JointSmoothMethod::None;
    }
    return JointSmoothMethod::OneEuro;
}

const char* smooth_name(JointSmoothMethod m) {
    switch (m) {
        case JointSmoothMethod::Kalman:
            return "kalman";
        case JointSmoothMethod::None:
            return "none";
        default:
            return "one_euro";
    }
}

class EdgeGesture {
public:
    explicit EdgeGesture(int hold_frames = 3) : need_(hold_frames) {}
    bool fire(bool active_now) {
        if (active_now) {
            ++cnt_;
            if (!latched_ && cnt_ >= need_) {
                latched_ = true;
                return true;
            }
        } else {
            cnt_ = 0;
            latched_ = false;
        }
        return false;
    }

private:
    int need_ = 3;
    int cnt_ = 0;
    bool latched_ = false;
};

bool is_left(const HandResult& h) {
    if (h.side_label && h.side_label[0] == 'L') {
        return true;
    }
    if (h.side_label && h.side_label[0] == 'R') {
        return false;
    }
    return h.handedness < 0.5f;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse(argc, argv);
        HandTracker tracker(args.palm, args.hand);

        fs::create_directories(args.shots_dir);
        {
            std::ofstream wipe(args.shots_dir + "/manifest.txt", std::ios::trunc);
        }
        SessionCapture capture(args.shots_dir);
        auto snap = [&](const cv::Mat& img, std::string_view caption) {
            const std::string p = capture.save(img, caption);
            if (!p.empty()) {
                std::cout << "[shot] " << caption << " -> " << p << "\n";
            }
        };

        JointSmoothMethod smooth_m = parse_smooth(args.smooth);
        std::map<int, HandJointSmoother> smoothers;

        cv::VideoCapture cap(args.camera);
        if (!cap.isOpened()) {
            throw std::runtime_error("cannot open webcam");
        }
        cap.set(cv::CAP_PROP_FRAME_WIDTH, args.width);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, args.height);
        cap.set(cv::CAP_PROP_BUFFERSIZE, 1);

        FrameFilter filter = FrameFilter::None;
        bool blur_overlay = false;
        bool edge_boost = false;
        float zoom = 1.f;
        float zoom_baseline = -1.f;
        int blur_k = 41;
        std::string pending_snap;
        int zoom_shot_cooldown = 0;

        EdgeGesture edge_l_open(4), edge_l_peace(4), edge_l_pinch(3);
        EdgeGesture edge_r_pinch(3);
        EdgeGesture edge_fist(5);

        const double t0_app =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();

        std::cout << "[hand_webcam] features + screenshots -> " << args.shots_dir
                  << "\n  mode=" << (args.async ? "async(C++ thread)" : "sync")
                  << "  Try gestures; P=shot; q=quit+PDF.\n";

        // Opening frame note (black) so PDF has at least intro if user quits fast
        {
            cv::Mat intro(480, 640, CV_8UC3, cv::Scalar(30, 30, 30));
            cv::putText(intro, "Session start - try features, press P",
                        cv::Point(40, 240), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                        cv::Scalar(0, 255, 255), 2);
            snap(intro, "Session start");
        }

        // Async worker lifetime must end before `tracker` is destroyed (RAII).
        std::unique_ptr<AsyncHandDetect> async_det;
        if (args.async) {
            async_det = std::make_unique<AsyncHandDetect>(tracker, 2);
        }
        std::vector<HandResult> hands;
        hands.reserve(2);

        cv::Mat frame;
        while (cap.read(frame) && !frame.empty()) {
            const double t_sec =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count() -
                t0_app;

            // Prefer move for hands; keep last frame results if async worker is busy
            if (args.async) {
                async_det->submit(frame);
                std::vector<HandResult> updated;
                if (async_det->latest(updated)) {
                    hands = std::move(updated);
                }
            } else {
                hands = tracker.detect(frame, 2);
            }
            for (auto& h : hands) {
                if (!smoothers.count(h.track_id)) {
                    smoothers.emplace(h.track_id, HandJointSmoother(smooth_m));
                }
                smoothers[h.track_id].apply(h, t_sec);
            }

            struct HG {
                HandResult* h;
                HandGesture g;
                bool left;
            };
            std::vector<HG> classified;
            classified.reserve(hands.size());
            for (auto& h : hands) {
                classified.push_back(
                    {&h, classify_gesture(h, args.pinch_ratio), is_left(h)});
            }

            bool any_fist = false;
            for (const auto& c : classified) {
                const bool pinch = c.g == HandGesture::Pinch;
                const bool open = c.g == HandGesture::OpenPalm;
                const bool peace = c.g == HandGesture::Peace;
                const bool fist = c.g == HandGesture::Fist;
                any_fist = any_fist || fist;

                if (c.left) {
                    if (edge_l_open.fire(open)) {
                        filter = next_filter(filter);
                        pending_snap = std::string("L open_palm -> filter ") +
                                       filter_name(filter);
                        std::cout << "[L] " << pending_snap << "\n";
                    }
                    if (edge_l_peace.fire(peace)) {
                        filter = prev_filter(filter);
                        pending_snap = std::string("L peace -> filter ") +
                                       filter_name(filter);
                        std::cout << "[L] " << pending_snap << "\n";
                    }
                    if (edge_l_pinch.fire(pinch)) {
                        blur_overlay = !blur_overlay;
                        pending_snap = blur_overlay ? "L pinch -> blur ON"
                                                    : "L pinch -> blur OFF";
                        std::cout << "[L] " << pending_snap << "\n";
                    }
                } else {
                    if (edge_r_pinch.fire(pinch)) {
                        edge_boost = !edge_boost;
                        pending_snap = edge_boost ? "R pinch -> edges ON"
                                                  : "R pinch -> edges OFF";
                        std::cout << "[R] " << pending_snap << "\n";
                    }
                }
            }
            if (edge_fist.fire(any_fist && !classified.empty())) {
                zoom = 1.f;
                zoom_baseline = -1.f;
                pending_snap = "Fist -> zoom reset";
            }

            if (hands.size() >= 2) {
                const float dx = hands[0].wrist.x - hands[1].wrist.x;
                const float dy = hands[0].wrist.y - hands[1].wrist.y;
                const float dist = std::sqrt(dx * dx + dy * dy);
                if (zoom_baseline < 0.f && dist > 40.f) {
                    zoom_baseline = dist;
                }
                if (zoom_baseline > 40.f) {
                    zoom = std::max(1.f, std::min(3.5f, dist / zoom_baseline));
                }
            } else {
                zoom_baseline = -1.f;
                zoom = 1.f + (zoom - 1.f) * 0.92f;
                if (zoom < 1.02f) {
                    zoom = 1.f;
                }
            }

            float depth_bias = 0.f;
            for (const auto& c : classified) {
                if (!c.left) {
                    const float depth_raw = mean_depth_z(*c.h);
                    depth_bias =
                        std::max(-1.f, std::min(1.f, depth_raw / 80.f));
                    const float closer = std::max(0.f, -depth_raw);
                    blur_k = 21 + static_cast<int>(closer / 4.f) * 2;
                    blur_k = std::min(61, std::max(15, blur_k | 1));
                }
            }

            cv::Mat display = apply_zoom(frame, zoom);
            apply_filter(display, filter, 31);
            if (depth_bias > 0.15f) {
                apply_filter(display, FrameFilter::Warm, 31);
            } else if (depth_bias < -0.15f) {
                apply_filter(display, FrameFilter::Cool, 31);
            }
            if (blur_overlay) {
                cv::Mat blurred;
                cv::GaussianBlur(display, blurred, cv::Size(blur_k, blur_k), 0);
                display = blurred;
            }
            if (edge_boost) {
                cv::Mat edges = display.clone();
                apply_filter(edges, FrameFilter::Edges, 31);
                cv::addWeighted(display, 0.55, edges, 0.45, 0, display);
            }

            HandTracker::draw(display, hands, true, args.pinch_ratio);
            for (const auto& c : classified) {
                const auto& h = *c.h;
                const std::string lab = cv::format(
                    "#%d %s %s z=%.1f", h.track_id, c.left ? "L" : "R",
                    gesture_name(c.g), mean_depth_z(h));
                cv::putText(display, lab,
                            cv::Point(static_cast<int>(h.bbox.x),
                                      static_cast<int>(h.bbox.y + h.bbox.height +
                                                       18)),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45,
                            c.left ? cv::Scalar(0, 255, 0)
                                   : cv::Scalar(255, 128, 0),
                            1);
                if (c.g == HandGesture::Point && h.landmarks.size() > 8) {
                    const auto& tip = h.landmarks[8].pt;
                    cv::drawMarker(display,
                                   cv::Point(cvRound(tip.x), cvRound(tip.y)),
                                   cv::Scalar(0, 255, 255), cv::MARKER_CROSS,
                                   24, 2);
                }
                const float z = mean_depth_z(h);
                const int bar = static_cast<int>(
                    std::max(0.f, std::min(100.f, 50.f - z * 0.5f)));
                cv::rectangle(display,
                              cv::Rect(static_cast<int>(h.bbox.x),
                                       static_cast<int>(h.bbox.y) - 12, bar, 6),
                              cv::Scalar(200, 200, 0), -1);
            }

            cv::putText(display,
                        cv::format("filter=%s zoom=%.2f smooth=%s blur=%s "
                                   "edges=%s depth=%.2f shots=%d",
                                   filter_name(filter), zoom,
                                   smooth_name(smooth_m),
                                   blur_overlay ? "ON" : "off",
                                   edge_boost ? "ON" : "off", depth_bias,
                                   capture.count()),
                        cv::Point(8, 24), cv::FONT_HERSHEY_SIMPLEX, 0.48,
                        cv::Scalar(0, 255, 255), 1);
            cv::putText(display,
                        "P=screenshot | feature changes auto-shot | q=quit+PDF",
                        cv::Point(8, display.rows - 12), cv::FONT_HERSHEY_SIMPLEX,
                        0.42, cv::Scalar(220, 220, 220), 1);

            if (!pending_snap.empty()) {
                snap(display, pending_snap);
                pending_snap.clear();
            } else if (hands.size() >= 2 && zoom > 1.15f) {
                if (--zoom_shot_cooldown <= 0) {
                    snap(display, cv::format("Two-hand zoom x%.2f", zoom));
                    zoom_shot_cooldown = 45;
                }
            }

            cv::imshow("hand_webcam", display);
            const int key = cv::waitKey(1);
            if (key == 27 || key == 'q' || key == 'Q') {
                snap(display, "Session end (quit)");
                break;
            }
            if (key == 'f') {
                filter = next_filter(filter);
                snap(display, std::string("Key f -> filter ") + filter_name(filter));
            }
            if (key == 'F') {
                filter = prev_filter(filter);
                snap(display, std::string("Key F -> filter ") + filter_name(filter));
            }
            if (key == 'b' || key == 'B') {
                blur_overlay = !blur_overlay;
                snap(display, blur_overlay ? "Key b -> blur ON" : "Key b -> blur OFF");
            }
            if (key == 'z' || key == 'Z') {
                zoom = 1.f;
                zoom_baseline = -1.f;
                snap(display, "Key z -> zoom reset");
            }
            if (key == 's' || key == 'S') {
                if (smooth_m == JointSmoothMethod::OneEuro) {
                    smooth_m = JointSmoothMethod::Kalman;
                } else if (smooth_m == JointSmoothMethod::Kalman) {
                    smooth_m = JointSmoothMethod::None;
                } else {
                    smooth_m = JointSmoothMethod::OneEuro;
                }
                smoothers.clear();
                snap(display, std::string("Key s -> smooth ") + smooth_name(smooth_m));
            }
            if (key == 'p' || key == 'P') {
                snap(display, "Manual screenshot (P)");
            }
        }

        std::cout << "[hand_webcam] saved " << capture.count()
                  << " shots in " << args.shots_dir << "\n"
                  << "Building PDF with libharu (report_pdf)...\n";
        const std::string cmd = std::string("./build/report_pdf --shots ") +
                                args.shots_dir + " --out project_report.pdf";
        const int rc = std::system(cmd.c_str());
        if (rc != 0) {
            std::cout << "PDF helper failed (rc=" << rc
                      << "). Run: ./build/report_pdf --shots " << args.shots_dir
                      << " --out project_report.pdf\n";
        } else {
            std::cout << "Wrote project_report.pdf\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n\n";
        print_usage(argv[0]);
        return 1;
    }
}
