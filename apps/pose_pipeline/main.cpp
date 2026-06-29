#include "visionlab/pose/pipeline.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* argv0) {
    std::cerr
        << "Pose extraction + temporal smoothing pipeline\n\n"
        << "Usage:\n"
        << "  " << argv0
        << " --model <pose.onnx> --video <in.mp4> [options]\n\n"
        << "Outputs (defaults under current dir if --video given):\n"
        << "  --out-video <path>   rendered video (default: <video>_smooth.mp4)\n"
        << "  --out-csv <path>     smoothed keypoints CSV\n"
        << "  --out-json <path>    full tracks JSON (raw + smooth)\n"
        << "  --no-video           skip video render\n"
        << "  --render-raw         overlay raw (red) + smooth (green)\n"
        << "  --show               display while rendering\n\n"
        << "Smoothing (--smooth method):\n"
        << "  none | ema | one_euro (default) | kalman | savgol\n\n"
        << "Smoother params:\n"
        << "  --ema-alpha <f>           EMA blend (default 0.35)\n"
        << "  --euro-min-cutoff <f>     1€ min cutoff Hz (default 1.0)\n"
        << "  --euro-beta <f>           1€ beta (default 0.007)\n"
        << "  --kalman-q <f>            process variance (default 8)\n"
        << "  --kalman-r <f>            measure variance (default 25)\n"
        << "  --savgol-window <n>       odd window (default 11)\n"
        << "  --savgol-order <n>        polynomial order (default 2)\n"
        << "  --min-kpt-conf <f>        treat below as missing (default 0.2)\n"
        << "  --max-gap <n>             interpolate up to N frames (default 8)\n\n"
        << "Detector:\n"
        << "  --conf --iou --kpt --imgsz --cuda  (same as pose_estimate)\n";
}

struct Cli {
    PipelineConfig cfg;
    bool out_video_set = false;
    bool out_csv_set = false;
    bool out_json_set = false;
};

Cli parse(int argc, char** argv) {
    Cli cli;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* n) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + n);
            }
            return argv[++i];
        };
        if (a == "--model") {
            cli.cfg.model_path = need("--model");
        } else if (a == "--video") {
            cli.cfg.video_path = need("--video");
        } else if (a == "--out-video") {
            cli.cfg.out_video = need("--out-video");
            cli.out_video_set = true;
        } else if (a == "--out-csv") {
            cli.cfg.out_csv = need("--out-csv");
            cli.out_csv_set = true;
        } else if (a == "--out-json") {
            cli.cfg.out_json = need("--out-json");
            cli.out_json_set = true;
        } else if (a == "--no-video") {
            cli.cfg.write_video = false;
        } else if (a == "--render-raw") {
            cli.cfg.render_raw = true;
        } else if (a == "--show") {
            cli.cfg.show = true;
        } else if (a == "--smooth") {
            cli.cfg.smooth.method = parse_smooth_method(need("--smooth"));
        } else if (a == "--ema-alpha") {
            cli.cfg.smooth.ema_alpha = std::stof(need("--ema-alpha"));
        } else if (a == "--euro-min-cutoff") {
            cli.cfg.smooth.one_euro_min_cutoff =
                std::stof(need("--euro-min-cutoff"));
        } else if (a == "--euro-beta") {
            cli.cfg.smooth.one_euro_beta = std::stof(need("--euro-beta"));
        } else if (a == "--kalman-q") {
            cli.cfg.smooth.kalman_process_var = std::stof(need("--kalman-q"));
        } else if (a == "--kalman-r") {
            cli.cfg.smooth.kalman_measure_var = std::stof(need("--kalman-r"));
        } else if (a == "--savgol-window") {
            cli.cfg.smooth.savgol_window = std::stoi(need("--savgol-window"));
        } else if (a == "--savgol-order") {
            cli.cfg.smooth.savgol_poly_order = std::stoi(need("--savgol-order"));
        } else if (a == "--min-kpt-conf") {
            cli.cfg.smooth.min_keypoint_conf = std::stof(need("--min-kpt-conf"));
        } else if (a == "--max-gap") {
            cli.cfg.smooth.max_gap_frames = std::stoi(need("--max-gap"));
        } else if (a == "--conf") {
            cli.cfg.detector.conf_threshold = std::stof(need("--conf"));
        } else if (a == "--iou") {
            cli.cfg.detector.iou_threshold = std::stof(need("--iou"));
        } else if (a == "--kpt") {
            cli.cfg.detector.kpt_threshold = std::stof(need("--kpt"));
        } else if (a == "--imgsz") {
            const int s = std::stoi(need("--imgsz"));
            cli.cfg.detector.input_width = s;
            cli.cfg.detector.input_height = s;
        } else if (a == "--cuda") {
            cli.cfg.detector.use_cuda = true;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + a);
        }
    }
    if (cli.cfg.model_path.empty() || cli.cfg.video_path.empty()) {
        throw std::runtime_error("--model and --video are required");
    }

    // Default output names from video stem
    auto stem = [](std::string p) {
        const auto slash = p.find_last_of("/\\");
        if (slash != std::string::npos) {
            p = p.substr(slash + 1);
        }
        const auto dot = p.find_last_of('.');
        if (dot != std::string::npos) {
            p = p.substr(0, dot);
        }
        return p;
    };
    const std::string base = stem(cli.cfg.video_path);
    if (!cli.out_video_set && cli.cfg.write_video) {
        cli.cfg.out_video = base + "_smooth.mp4";
    }
    if (!cli.out_csv_set) {
        cli.cfg.out_csv = base + "_poses.csv";
    }
    if (!cli.out_json_set) {
        cli.cfg.out_json = base + "_poses.json";
    }
    return cli;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Cli cli = parse(argc, argv);
        PosePipeline pipeline(cli.cfg);
        const PipelineResult result = pipeline.run();

        std::cout << "\nDone.\n"
                  << "  frames:  " << result.frame_count << "\n"
                  << "  tracks:  " << result.tracks_smooth.size() << "\n"
                  << "  method:  " << smooth_method_name(cli.cfg.smooth.method)
                  << "\n";
        if (!cli.cfg.out_csv.empty()) {
            std::cout << "  csv:     " << cli.cfg.out_csv << "\n";
        }
        if (!cli.cfg.out_json.empty()) {
            std::cout << "  json:    " << cli.cfg.out_json << "\n";
        }
        if (!cli.cfg.out_video.empty() && cli.cfg.write_video) {
            std::cout << "  video:   " << cli.cfg.out_video << "\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n\n";
        print_usage(argv[0]);
        return 1;
    }
}
