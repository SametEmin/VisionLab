#include "visionlab/pose/estimator.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* argv0) {
    std::cerr
        << "Usage:\n"
        << "  " << argv0
        << " --model <path.onnx> --image <path> [--out result.jpg]\n"
        << "  " << argv0
        << " --model <path.onnx> --video <path> [--out result.mp4]\n"
        << "  " << argv0
        << " --model <path.onnx> --webcam [device_id]\n"
        << "\nOptions:\n"
        << "  --conf <f>     person confidence threshold (default 0.25)\n"
        << "  --iou <f>      NMS IoU threshold (default 0.45)\n"
        << "  --kpt <f>      keypoint draw threshold (default 0.3)\n"
        << "  --imgsz <n>    model input size, square (default 640)\n"
        << "  --cuda         try CUDA execution provider\n"
        << "  --no-show      do not open a display window\n";
}

struct Args {
    std::string model;
    std::string image;
    std::string video;
    std::string out;
    int webcam = -1;  // -1 = not used; >=0 = device id
    PoseConfig config;
    bool show = true;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") +
                                         name);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            a.model = need("--model");
        } else if (arg == "--image") {
            a.image = need("--image");
        } else if (arg == "--video") {
            a.video = need("--video");
        } else if (arg == "--out") {
            a.out = need("--out");
        } else if (arg == "--webcam") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                a.webcam = std::stoi(argv[++i]);
            } else {
                a.webcam = 0;
            }
        } else if (arg == "--conf") {
            a.config.conf_threshold = std::stof(need("--conf"));
        } else if (arg == "--iou") {
            a.config.iou_threshold = std::stof(need("--iou"));
        } else if (arg == "--kpt") {
            a.config.kpt_threshold = std::stof(need("--kpt"));
        } else if (arg == "--imgsz") {
            const int s = std::stoi(need("--imgsz"));
            a.config.input_width = s;
            a.config.input_height = s;
        } else if (arg == "--cuda") {
            a.config.use_cuda = true;
        } else if (arg == "--no-show") {
            a.show = false;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (a.model.empty()) {
        throw std::runtime_error("--model is required");
    }
    const int modes =
        (!a.image.empty()) + (!a.video.empty()) + (a.webcam >= 0);
    if (modes != 1) {
        throw std::runtime_error(
            "specify exactly one of --image, --video, or --webcam");
    }
    return a;
}

double run_image(PoseEstimator& est, const Args& args) {
    cv::Mat img = cv::imread(args.image);
    if (img.empty()) {
        throw std::runtime_error("failed to read image: " + args.image);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto poses = est.infer(img);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "detected " << poses.size() << " person(s) in " << ms
              << " ms\n";
    for (size_t i = 0; i < poses.size(); ++i) {
        std::cout << "  [" << i << "] score=" << poses[i].score
                  << " bbox=(" << poses[i].bbox.x << "," << poses[i].bbox.y
                  << "," << poses[i].bbox.width << "x" << poses[i].bbox.height
                  << ") kpts=" << poses[i].keypoints.size() << "\n";
    }

    cv::Mat vis = est.draw(img, poses);
    const std::string out =
        args.out.empty() ? "pose_result.jpg" : args.out;
    cv::imwrite(out, vis);
    std::cout << "wrote " << out << "\n";

    if (args.show) {
        cv::imshow("pose", vis);
        std::cout << "press any key to quit\n";
        cv::waitKey(0);
    }
    return ms;
}

void run_stream(PoseEstimator& est, cv::VideoCapture& cap, const Args& args,
                const std::string& source_label) {
    if (!cap.isOpened()) {
        throw std::runtime_error("failed to open " + source_label);
    }

    cv::VideoWriter writer;
    if (!args.out.empty()) {
        const double fps = cap.get(cv::CAP_PROP_FPS);
        const int w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        const int h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        writer.open(args.out,
                    cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                    fps > 1.0 ? fps : 25.0, cv::Size(w, h));
        if (!writer.isOpened()) {
            std::cerr << "[warn] could not open video writer for " << args.out
                      << "\n";
        }
    }

    cv::Mat frame;
    int frames = 0;
    double total_ms = 0.0;

    while (cap.read(frame)) {
        if (frame.empty()) {
            break;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto poses = est.infer(frame);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_ms += ms;
        ++frames;

        cv::Mat vis = est.draw(frame, poses);
        cv::putText(vis, cv::format("%.1f ms  (%.1f FPS)", ms, 1000.0 / ms),
                    cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                    cv::Scalar(0, 255, 255), 2);

        if (writer.isOpened()) {
            writer.write(vis);
        }
        if (args.show) {
            cv::imshow("pose", vis);
            const int key = cv::waitKey(1);
            if (key == 27 || key == 'q') {  // ESC or q
                break;
            }
        }
    }

    if (frames > 0) {
        std::cout << "processed " << frames << " frames, avg "
                  << (total_ms / frames) << " ms/frame ("
                  << (1000.0 * frames / total_ms) << " FPS)\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        PoseEstimator estimator(args.model, args.config);

        if (!args.image.empty()) {
            run_image(estimator, args);
        } else if (!args.video.empty()) {
            cv::VideoCapture cap(args.video);
            run_stream(estimator, cap, args, args.video);
        } else {
            cv::VideoCapture cap(args.webcam);
            run_stream(estimator, cap, args,
                       "webcam " + std::to_string(args.webcam));
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n\n";
        print_usage(argv[0]);
        return 1;
    }
}
