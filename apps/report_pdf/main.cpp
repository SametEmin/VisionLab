// Build a project PDF with libharu: overview text + screenshots from manifest.
// Usage:
//   report_pdf --shots report_shots --out project_report.pdf
//
// Requires libharu (hpdf). Images must be JPEG (libharu loads JPEG natively).

#include <hpdf.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void error_handler(HPDF_STATUS error_no, HPDF_STATUS detail_no, void* /*user*/) {
    std::cerr << "libharu error: " << std::hex << error_no << " detail "
              << detail_no << std::dec << "\n";
}

struct Shot {
    std::string path;
    std::string caption;
};

std::vector<Shot> load_manifest(const std::string& dir) {
    std::vector<Shot> shots;
    const std::string man = dir + "/manifest.txt";
    std::ifstream in(man);
    if (!in) {
        // Fallback: all jpgs in dir
        for (auto& e : fs::directory_iterator(dir)) {
            if (e.path().extension() == ".jpg" || e.path().extension() == ".jpeg") {
                shots.push_back({e.path().string(), e.path().filename().string()});
            }
        }
        std::sort(shots.begin(), shots.end(),
                  [](const Shot& a, const Shot& b) { return a.path < b.path; });
        return shots;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const auto bar = line.find('|');
        std::string file = bar == std::string::npos ? line : line.substr(0, bar);
        std::string cap =
            bar == std::string::npos ? file : line.substr(bar + 1);
        shots.push_back({dir + "/" + file, cap});
    }
    return shots;
}

void add_wrapped_text(HPDF_Page page, HPDF_Font font, float font_size,
                      float left, float top, float width, float leading,
                      const std::string& text) {
    HPDF_Page_SetFontAndSize(page, font, font_size);
    std::istringstream iss(text);
    std::string word;
    std::string line;
    float y = top;
    auto flush = [&]() {
        if (line.empty()) {
            return;
        }
        HPDF_Page_BeginText(page);
        HPDF_Page_TextOut(page, left, y, line.c_str());
        HPDF_Page_EndText(page);
        y -= leading;
        line.clear();
    };
    while (iss >> word) {
        const std::string trial = line.empty() ? word : line + " " + word;
        const float tw =
            HPDF_Page_TextWidth(page, trial.c_str());
        if (tw > width && !line.empty()) {
            flush();
            line = word;
        } else {
            line = trial;
        }
        if (y < 50) {
            break;
        }
    }
    flush();
}

void add_title_page(HPDF_Doc pdf, HPDF_Font font) {
    HPDF_Page page = HPDF_AddPage(pdf);
    HPDF_Page_SetSize(page, HPDF_PAGE_SIZE_A4, HPDF_PAGE_PORTRAIT);
    const float W = HPDF_Page_GetWidth(page);
    const float H = HPDF_Page_GetHeight(page);

    HPDF_Page_SetFontAndSize(page, font, 22);
    HPDF_Page_BeginText(page);
    HPDF_Page_TextOut(page, 50, H - 80, "C++ Hand Tracking & Pose Inference");
    HPDF_Page_EndText(page);

    HPDF_Page_SetFontAndSize(page, font, 12);
    HPDF_Page_BeginText(page);
    HPDF_Page_TextOut(page, 50, H - 110, "Project report (generated with libharu / C++)");
    HPDF_Page_EndText(page);

    const std::string body =
        "This project is a C++ computer-vision toolkit for real-time hand "
        "interaction and offline human pose estimation.\n\n"
        "Hand webcam app (hand_webcam):\n"
        "- Captures the camera with OpenCV VideoCapture.\n"
        "- Detects hands using MediaPipe-style ONNX models (palm detector + "
        "21 hand landmarks) via OpenCV DNN.\n"
        "- Multi-hand tracking with stable IDs; ROI fallback when palms fail "
        "during rotation.\n"
        "- Gestures: open palm, fist, pinch, point, peace, thumbs up, gun.\n"
        "- Per-hand effects: left hand cycles image filters and toggles blur; "
        "right hand uses depth (z) for warm/cool tint and edge boost.\n"
        "- Two-hand zoom from wrist distance; digital crop-and-resize zoom.\n"
        "- Filters: gray, sepia, edges, invert, blur, cool, warm.\n"
        "- Joint smoothing: One Euro filter or Kalman on x, y, and z.\n"
        "- 3D relative depth z from the landmark model for HUD and tinting.\n"
        "- Session screenshots are saved when you try features (or press P).\n\n"
        "Body pose tools:\n"
        "- pose_estimate: YOLOv8-pose ONNX with ONNX Runtime (image/video/webcam).\n"
        "- pose_pipeline: extract poses, IoU track people, temporal smooth "
        "(One Euro / Kalman / EMA / Savitzky-Golay), export CSV/JSON/video.\n\n"
        "Build: CMake, C++17, OpenCV, ONNX Runtime (pose targets), libharu (this PDF).\n"
        "The following pages contain screenshots captured while exercising "
        "new features in hand_webcam.";

    // Simple multi-paragraph layout
    float y = H - 150;
    std::istringstream paras(body);
    std::string para;
    while (std::getline(paras, para)) {
        if (para.empty()) {
            y -= 10;
            continue;
        }
        // word wrap
        HPDF_Page_SetFontAndSize(page, font, 11);
        std::istringstream ws(para);
        std::string word, line;
        while (ws >> word) {
            std::string trial = line.empty() ? word : line + " " + word;
            if (HPDF_Page_TextWidth(page, trial.c_str()) > W - 100 && !line.empty()) {
                HPDF_Page_BeginText(page);
                HPDF_Page_TextOut(page, 50, y, line.c_str());
                HPDF_Page_EndText(page);
                y -= 16;
                line = word;
            } else {
                line = trial;
            }
        }
        if (!line.empty()) {
            HPDF_Page_BeginText(page);
            HPDF_Page_TextOut(page, 50, y, line.c_str());
            HPDF_Page_EndText(page);
            y -= 16;
        }
        y -= 6;
        if (y < 60) {
            break;
        }
    }
}

void add_shot_page(HPDF_Doc pdf, HPDF_Font font, const Shot& shot, int index,
                   int total) {
    HPDF_Page page = HPDF_AddPage(pdf);
    HPDF_Page_SetSize(page, HPDF_PAGE_SIZE_A4, HPDF_PAGE_PORTRAIT);
    const float W = HPDF_Page_GetWidth(page);
    const float H = HPDF_Page_GetHeight(page);

    HPDF_Page_SetFontAndSize(page, font, 14);
    HPDF_Page_BeginText(page);
    char title[128];
    std::snprintf(title, sizeof(title), "Screenshot %d / %d", index, total);
    HPDF_Page_TextOut(page, 50, H - 50, title);
    HPDF_Page_EndText(page);

    HPDF_Page_SetFontAndSize(page, font, 10);
    HPDF_Page_BeginText(page);
    const std::string cap = shot.caption.substr(0, 120);
    HPDF_Page_TextOut(page, 50, H - 70, cap.c_str());
    HPDF_Page_EndText(page);

    if (!fs::exists(shot.path)) {
        HPDF_Page_BeginText(page);
        HPDF_Page_TextOut(page, 50, H - 100, "(image file missing)");
        HPDF_Page_EndText(page);
        return;
    }

    HPDF_Image img = HPDF_LoadJpegImageFromFile(pdf, shot.path.c_str());
    if (!img) {
        HPDF_Page_BeginText(page);
        HPDF_Page_TextOut(page, 50, H - 100, "(failed to load JPEG)");
        HPDF_Page_EndText(page);
        return;
    }
    const HPDF_UINT iw = HPDF_Image_GetWidth(img);
    const HPDF_UINT ih = HPDF_Image_GetHeight(img);
    const float max_w = W - 100;
    const float max_h = H - 140;
    float scale = std::min(max_w / static_cast<float>(iw),
                           max_h / static_cast<float>(ih));
    const float dw = iw * scale;
    const float dh = ih * scale;
    const float x = (W - dw) / 2.f;
    const float y = 60.f;
    HPDF_Page_DrawImage(page, img, x, y, dw, dh);
}

}  // namespace

int main(int argc, char** argv) {
    std::string shots_dir = "report_shots";
    std::string out_pdf = "project_report.pdf";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* n) {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing ") + n);
            }
            return std::string(argv[++i]);
        };
        if (a == "--shots") {
            shots_dir = need("--shots");
        } else if (a == "--out") {
            out_pdf = need("--out");
        } else if (a == "-h" || a == "--help") {
            std::cout << "Usage: report_pdf [--shots dir] [--out file.pdf]\n";
            return 0;
        }
    }

    try {
        auto shots = load_manifest(shots_dir);
        HPDF_Doc pdf = HPDF_New(error_handler, nullptr);
        if (!pdf) {
            std::cerr << "cannot create PDF\n";
            return 1;
        }
        HPDF_SetCompressionMode(pdf, HPDF_COMP_ALL);
        HPDF_Font font = HPDF_GetFont(pdf, "Helvetica", nullptr);

        add_title_page(pdf, font);
        const int n = static_cast<int>(shots.size());
        if (n == 0) {
            HPDF_Page page = HPDF_AddPage(pdf);
            HPDF_Page_SetSize(page, HPDF_PAGE_SIZE_A4, HPDF_PAGE_PORTRAIT);
            HPDF_Page_SetFontAndSize(page, font, 12);
            HPDF_Page_BeginText(page);
            HPDF_Page_TextOut(page, 50, HPDF_Page_GetHeight(page) - 80,
                              "No screenshots found. Run hand_webcam and press P "
                              "or trigger features, then re-run report_pdf.");
            HPDF_Page_EndText(page);
        } else {
            for (int i = 0; i < n; ++i) {
                add_shot_page(pdf, font, shots[i], i + 1, n);
            }
        }

        HPDF_SaveToFile(pdf, out_pdf.c_str());
        HPDF_Free(pdf);
        std::cout << "Wrote " << out_pdf << " with " << n << " screenshot page(s)\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
