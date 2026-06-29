#include "visionlab/hand/tracker.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "visionlab/hand/palm_anchors.inc"

namespace {

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

float dist2(const cv::Point2f& a, const cv::Point2f& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return dx * dx + dy * dy;
}

cv::Point2f transform_point(const cv::Mat& m23, float x, float y) {
    return {static_cast<float>(m23.at<double>(0, 0) * x + m23.at<double>(0, 1) * y +
                               m23.at<double>(0, 2)),
            static_cast<float>(m23.at<double>(1, 0) * x + m23.at<double>(1, 1) * y +
                               m23.at<double>(1, 2))};
}

cv::Mat invert_affine_2x3(const cv::Mat& m) {
    const double r00 = m.at<double>(0, 0), r01 = m.at<double>(0, 1),
                 r02 = m.at<double>(0, 2);
    const double r10 = m.at<double>(1, 0), r11 = m.at<double>(1, 1),
                 r12 = m.at<double>(1, 2);
    cv::Mat inv = cv::Mat::zeros(2, 3, CV_64F);
    inv.at<double>(0, 0) = r00;
    inv.at<double>(0, 1) = r10;
    inv.at<double>(1, 0) = r01;
    inv.at<double>(1, 1) = r11;
    inv.at<double>(0, 2) = -(r00 * r02 + r10 * r12);
    inv.at<double>(1, 2) = -(r01 * r02 + r11 * r12);
    return inv;
}

cv::Scalar track_color(int id) {
    static const cv::Scalar palette[] = {
        {0, 220, 0}, {255, 128, 0}, {0, 200, 255},
        {255, 0, 255}, {0, 128, 255}, {255, 255, 0},
    };
    const int n = static_cast<int>(sizeof(palette) / sizeof(palette[0]));
    return palette[((id % n) + n) % n];
}

// Rotate BGR image k*90 degrees clockwise.
cv::Mat rotate90_cw(const cv::Mat& src, int k) {
    k = ((k % 4) + 4) % 4;
    if (k == 0) {
        return src;
    }
    cv::Mat dst;
    if (k == 1) {
        cv::rotate(src, dst, cv::ROTATE_90_CLOCKWISE);
    } else if (k == 2) {
        cv::rotate(src, dst, cv::ROTATE_180);
    } else {
        cv::rotate(src, dst, cv::ROTATE_90_COUNTERCLOCKWISE);
    }
    return dst;
}

}  // namespace

cv::Point2f HandTracker::unrotate_point(cv::Point2f p, int rot90, int ow,
                                        int oh) {
    // p is in image rotated rot90*90 CW from original size ow x oh
    rot90 = ((rot90 % 4) + 4) % 4;
    if (rot90 == 0) {
        return p;
    }
    if (rot90 == 1) {
        // rotated is oh x ow; (x,y)_rot <- (y, ow-1-x)_orig => orig: x = ow-1-y_rot, y = x_rot
        return {static_cast<float>(ow - 1) - p.y, p.x};
    }
    if (rot90 == 2) {
        return {static_cast<float>(ow - 1) - p.x, static_cast<float>(oh - 1) - p.y};
    }
    // rot90 == 3: rotated is oh x ow; orig x = y_rot, y = oh-1-x_rot
    return {p.y, static_cast<float>(oh - 1) - p.x};
}

cv::Rect2f HandTracker::unrotate_rect(cv::Rect2f r, int rot90, int ow, int oh) {
    const cv::Point2f c1 = unrotate_point({r.x, r.y}, rot90, ow, oh);
    const cv::Point2f c2 =
        unrotate_point({r.x + r.width, r.y + r.height}, rot90, ow, oh);
    const float x1 = std::min(c1.x, c2.x);
    const float y1 = std::min(c1.y, c2.y);
    const float x2 = std::max(c1.x, c2.x);
    const float y2 = std::max(c1.y, c2.y);
    return {x1, y1, x2 - x1, y2 - y1};
}

cv::Rect2f HandTracker::clamp_rect(cv::Rect2f r, int w, int h) {
    float x1 = std::max(0.f, r.x);
    float y1 = std::max(0.f, r.y);
    float x2 = std::min(static_cast<float>(w), r.x + r.width);
    float y2 = std::min(static_cast<float>(h), r.y + r.height);
    if (x2 <= x1 + 1.f) {
        x2 = x1 + 1.f;
    }
    if (y2 <= y1 + 1.f) {
        y2 = y1 + 1.f;
    }
    return {x1, y1, x2 - x1, y2 - y1};
}

cv::Rect2f HandTracker::expand_rect(cv::Rect2f r, float scale, int w, int h) {
    const cv::Point2f c(r.x + r.width * 0.5f, r.y + r.height * 0.5f);
    const float nw = r.width * scale;
    const float nh = r.height * scale;
    return clamp_rect({c.x - nw * 0.5f, c.y - nh * 0.5f, nw, nh}, w, h);
}

HandTracker::PalmDet HandTracker::palm_from_bbox(const cv::Rect2f& box) {
    PalmDet p;
    p.box = box;
    p.score = 0.5f;
    // Synthetic 7 palm points from box (enough to orient handpose crop)
    const float x1 = box.x, y1 = box.y;
    const float x2 = box.x + box.width, y2 = box.y + box.height;
    const float cx = (x1 + x2) * 0.5f;
    const float cy = (y1 + y2) * 0.5f;
    p.landmarks[0] = {cx, y2 - box.height * 0.15f};  // palm base
    p.landmarks[1] = {x1 + box.width * 0.25f, cy};
    p.landmarks[2] = {cx, y1 + box.height * 0.25f};  // middle base (up)
    p.landmarks[3] = {x2 - box.width * 0.25f, cy};
    p.landmarks[4] = {cx, cy};
    p.landmarks[5] = {x1 + box.width * 0.2f, y2 - box.height * 0.2f};
    p.landmarks[6] = {x2 - box.width * 0.2f, y2 - box.height * 0.2f};
    return p;
}

HandTracker::HandTracker(const std::string& palm_model_path,
                         const std::string& handpose_model_path,
                         float palm_score_thresh, float hand_conf_thresh)
    : palm_score_thresh_(palm_score_thresh),
      hand_conf_thresh_(hand_conf_thresh) {
    palm_net_ = cv::dnn::readNet(palm_model_path);
    hand_net_ = cv::dnn::readNet(handpose_model_path);
    if (palm_net_.empty() || hand_net_.empty()) {
        throw std::runtime_error("failed to load hand ONNX models");
    }
    palm_net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    palm_net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    hand_net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    hand_net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

cv::Mat HandTracker::make_nhwc_blob(const cv::Mat& rgb_f32_hwc) {
    CV_Assert(rgb_f32_hwc.type() == CV_32FC3);
    // Prefer single allocation: ensure continuous then one NHWC clone for DNN lifetime
    cv::Mat cont = rgb_f32_hwc.isContinuous() ? rgb_f32_hwc : rgb_f32_hwc.clone();
    const int sizes[4] = {1, cont.rows, cont.cols, 3};
    cv::Mat blob(4, sizes, CV_32F);
    // memcpy once into owned storage (avoids dangling pointer into temporaries)
    std::memcpy(blob.ptr<float>(), cont.ptr<float>(),
                static_cast<size_t>(cont.total()) * cont.elemSize());
    return blob;
}

std::vector<HandTracker::PalmDet> HandTracker::detect_palms_oriented(
    const cv::Mat& bgr) const {
    const int img_h = bgr.rows;
    const int img_w = bgr.cols;
    const float ratio = std::min(static_cast<float>(palm_input_.width) / img_w,
                                 static_cast<float>(palm_input_.height) / img_h);

    cv::Mat resized;
    cv::resize(bgr, resized,
               cv::Size(std::max(1, static_cast<int>(img_w * ratio)),
                        std::max(1, static_cast<int>(img_h * ratio))));
    const int pad_h = palm_input_.height - resized.rows;
    const int pad_w = palm_input_.width - resized.cols;
    const int pad_left = pad_w / 2;
    const int pad_top = pad_h / 2;
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, pad_top, pad_h - pad_top, pad_left,
                       pad_w - pad_left, cv::BORDER_CONSTANT, cv::Scalar());

    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);
    cv::Mat blob = make_nhwc_blob(rgb);

    // Const-correctness: OpenCV setInput is non-const on Net
    cv::dnn::Net& palm = const_cast<cv::dnn::Net&>(palm_net_);
    palm.setInput(blob);
    std::vector<cv::Mat> outs;
    palm.forward(outs, palm.getUnconnectedOutLayersNames());

    cv::Mat regressors =
        outs[0].reshape(1, static_cast<int>(outs[0].total() / 18));
    cv::Mat scores_mat = outs[1].reshape(1, static_cast<int>(outs[1].total()));

    const float scale = static_cast<float>(std::max(img_w, img_h));
    const float pad_bias_x =
        static_cast<float>(static_cast<int>(pad_left / ratio));
    const float pad_bias_y =
        static_cast<float>(static_cast<int>(pad_top / ratio));
    const float in_w = static_cast<float>(palm_input_.width);
    const float in_h = static_cast<float>(palm_input_.height);

    std::vector<cv::Rect2d> boxes;
    std::vector<float> confidences;
    std::vector<std::array<cv::Point2f, 7>> all_lms;

    for (int i = 0; i < kPalmAnchorCount && i < regressors.rows; ++i) {
        const float score = sigmoid(scores_mat.at<float>(i, 0));
        if (score < palm_score_thresh_) {
            continue;
        }
        const float* row = regressors.ptr<float>(i);
        const float ax = kPalmAnchors[i][0];
        const float ay = kPalmAnchors[i][1];
        const float cx = row[0] / in_w + ax;
        const float cy = row[1] / in_h + ay;
        const float bw = row[2] / in_w;
        const float bh = row[3] / in_h;
        const float x1 = (cx - bw * 0.5f) * scale - pad_bias_x;
        const float y1 = (cy - bh * 0.5f) * scale - pad_bias_y;
        const float x2 = (cx + bw * 0.5f) * scale - pad_bias_x;
        const float y2 = (cy + bh * 0.5f) * scale - pad_bias_y;

        std::array<cv::Point2f, 7> lms{};
        for (int k = 0; k < 7; ++k) {
            const float lx = row[4 + k * 2] / in_w + ax;
            const float ly = row[4 + k * 2 + 1] / in_h + ay;
            lms[k].x = lx * scale - pad_bias_x;
            lms[k].y = ly * scale - pad_bias_y;
        }
        boxes.emplace_back(x1, y1, std::max(1.f, x2 - x1),
                           std::max(1.f, y2 - y1));
        confidences.push_back(score);
        all_lms.push_back(lms);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, confidences, palm_score_thresh_, 0.25f, keep, 1.f,
                      12);

    std::vector<PalmDet> palms;
    for (int idx : keep) {
        PalmDet p;
        p.box = cv::Rect2f(static_cast<float>(boxes[idx].x),
                           static_cast<float>(boxes[idx].y),
                           static_cast<float>(boxes[idx].width),
                           static_cast<float>(boxes[idx].height));
        p.score = confidences[idx];
        for (int k = 0; k < 7; ++k) {
            p.landmarks[k] = all_lms[idx][k];
        }
        palms.push_back(p);
    }
    return palms;
}

std::vector<HandTracker::PalmDet> HandTracker::detect_palms_multirot(
    const cv::Mat& bgr, int max_hands) const {
    const int ow = bgr.cols;
    const int oh = bgr.rows;
    std::vector<PalmDet> merged;

    for (int rot = 0; rot < 4; ++rot) {
        cv::Mat view = rotate90_cw(bgr, rot);
        auto palms = detect_palms_oriented(view);
        for (auto& p : palms) {
            // Map box + landmarks back to original orientation
            p.box = unrotate_rect(p.box, rot, ow, oh);
            for (int k = 0; k < 7; ++k) {
                p.landmarks[k] = unrotate_point(p.landmarks[k], rot, ow, oh);
            }
            // Slight preference for upright (rot=0) when scores tie later
            if (rot != 0) {
                p.score *= 0.98f;
            }
            merged.push_back(p);
        }
    }

    // NMS in original frame across all orientations
    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    for (const auto& p : merged) {
        boxes.emplace_back(p.box.x, p.box.y, p.box.width, p.box.height);
        scores.push_back(p.score);
    }
    std::vector<int> keep;
    if (!boxes.empty()) {
        cv::dnn::NMSBoxes(boxes, scores, palm_score_thresh_ * 0.9f, 0.3f, keep,
                          1.f, max_hands * 4);
    }

    std::vector<int> ordered = keep;
    std::sort(ordered.begin(), ordered.end(),
              [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<PalmDet> out;
    for (int idx : ordered) {
        if (static_cast<int>(out.size()) >= max_hands) {
            break;
        }
        const cv::Point2f c(merged[idx].box.x + merged[idx].box.width * 0.5f,
                            merged[idx].box.y + merged[idx].box.height * 0.5f);
        bool close = false;
        for (const auto& e : out) {
            const cv::Point2f ec(e.box.x + e.box.width * 0.5f,
                                 e.box.y + e.box.height * 0.5f);
            const float sep =
                0.30f * std::max(e.box.width, std::max(e.box.height, 40.f));
            if (std::sqrt(dist2(c, ec)) < sep) {
                close = true;
                break;
            }
        }
        if (!close) {
            out.push_back(merged[idx]);
        }
    }
    return out;
}

struct CropPadResult {
    cv::Mat image;
    cv::Point2f bias;
    int side = 0;
};

static CropPadResult crop_and_pad(const cv::Mat& image, cv::Point2f tl,
                                  cv::Point2f br, bool for_rotation) {
    CropPadResult r;
    cv::Point2f wh = br - tl;
    const cv::Point2f shift =
        for_rotation ? cv::Point2f(0.f, 0.f) : cv::Point2f(0.f, -0.4f);
    const float enlarge = for_rotation ? 4.f : 3.f;
    tl += cv::Point2f(shift.x * wh.x, shift.y * wh.y);
    br += cv::Point2f(shift.x * wh.x, shift.y * wh.y);
    const cv::Point2f center = (tl + br) * 0.5f;
    wh = br - tl;
    const cv::Point2f half = wh * (enlarge * 0.5f);
    tl = center - half;
    br = center + half;

    const int x1 = std::max(0, static_cast<int>(std::floor(tl.x)));
    const int y1 = std::max(0, static_cast<int>(std::floor(tl.y)));
    const int x2 = std::min(image.cols, static_cast<int>(std::ceil(br.x)));
    const int y2 = std::min(image.rows, static_cast<int>(std::ceil(br.y)));

    cv::Mat crop =
        image(cv::Rect(x1, y1, std::max(1, x2 - x1), std::max(1, y2 - y1)))
            .clone();

    const float side_f =
        for_rotation ? std::sqrt(static_cast<float>(crop.rows * crop.rows +
                                                    crop.cols * crop.cols))
                     : static_cast<float>(std::max(crop.rows, crop.cols));
    r.side = std::max(1, static_cast<int>(std::ceil(side_f)));
    const int pad_h = r.side - crop.rows;
    const int pad_w = r.side - crop.cols;
    const int left = pad_w / 2;
    const int top = pad_h / 2;
    cv::copyMakeBorder(crop, r.image, top, pad_h - top, left, pad_w - left,
                       cv::BORDER_CONSTANT, cv::Scalar());
    r.bias = {static_cast<float>(x1 - left), static_cast<float>(y1 - top)};
    return r;
}

HandResult HandTracker::estimate_hand(const cv::Mat& bgr, const PalmDet& palm,
                                      float conf_override) const {
    HandResult out;
    const float conf_min =
        conf_override > 0.f ? conf_override : hand_conf_thresh_;

    cv::Point2f tl(palm.box.x, palm.box.y);
    cv::Point2f br(palm.box.x + palm.box.width, palm.box.y + palm.box.height);

    CropPadResult stage1 = crop_and_pad(bgr, tl, br, true);
    cv::Mat image_rgb;
    cv::cvtColor(stage1.image, image_rgb, cv::COLOR_BGR2RGB);

    cv::Point2f palm_lms[7];
    for (int i = 0; i < 7; ++i) {
        palm_lms[i] = palm.landmarks[i] - stage1.bias;
    }
    tl = cv::Point2f(palm.box.x, palm.box.y) - stage1.bias;
    br = cv::Point2f(palm.box.x + palm.box.width,
                     palm.box.y + palm.box.height) -
         stage1.bias;

    const cv::Point2f p1 = palm_lms[0];
    const cv::Point2f p2 = palm_lms[2];
    float radians = static_cast<float>(
        CV_PI / 2.0 - std::atan2(-(p2.y - p1.y), p2.x - p1.x));
    radians -= 2.f * static_cast<float>(CV_PI) *
               std::floor((radians + static_cast<float>(CV_PI)) /
                          (2.f * static_cast<float>(CV_PI)));
    const float angle_deg = radians * 180.f / static_cast<float>(CV_PI);

    const cv::Point2f center_palm = (tl + br) * 0.5f;
    const cv::Mat rotation_matrix =
        cv::getRotationMatrix2D(center_palm, angle_deg, 1.0);
    cv::Mat rotated;
    cv::warpAffine(image_rgb, rotated, rotation_matrix, image_rgb.size(),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar());

    cv::Point2f rot_lms[7];
    for (int i = 0; i < 7; ++i) {
        rot_lms[i] =
            transform_point(rotation_matrix, palm_lms[i].x, palm_lms[i].y);
    }
    cv::Point2f rtl = rot_lms[0], rbr = rot_lms[0];
    for (int i = 1; i < 7; ++i) {
        rtl.x = std::min(rtl.x, rot_lms[i].x);
        rtl.y = std::min(rtl.y, rot_lms[i].y);
        rbr.x = std::max(rbr.x, rot_lms[i].x);
        rbr.y = std::max(rbr.y, rot_lms[i].y);
    }

    CropPadResult stage2 = crop_and_pad(rotated, rtl, rbr, false);
    cv::Mat resized;
    cv::resize(stage2.image, resized, hand_input_, 0, 0, cv::INTER_LINEAR);
    resized.convertTo(resized, CV_32F, 1.0 / 255.0);
    cv::Mat blob = make_nhwc_blob(resized);

    cv::dnn::Net& hand = const_cast<cv::dnn::Net&>(hand_net_);
    hand.setInput(blob);
    std::vector<cv::Mat> outs;
    hand.forward(outs, hand.getUnconnectedOutLayersNames());

    const float conf = outs[1].at<float>(0, 0);
    if (conf < conf_min) {
        return out;
    }

    const float in_w = static_cast<float>(hand_input_.width);
    const float in_h = static_cast<float>(hand_input_.height);
    const float side = static_cast<float>(stage2.side);
    const float sx = side / in_w;
    const float sy = side / in_h;
    const cv::Mat inv_rot = invert_affine_2x3(rotation_matrix);

    out.landmarks.resize(21);
    float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
    cv::Mat lm_mat = outs[0].reshape(1, 21);
    for (int i = 0; i < 21; ++i) {
        const float lx = lm_mat.at<float>(i, 0);
        const float ly = lm_mat.at<float>(i, 1);
        const float lz = lm_mat.at<float>(i, 2);
        const float cx = lx * sx;
        const float cy = ly * sy;
        const float rx = cx + stage2.bias.x;
        const float ry = cy + stage2.bias.y;
        const cv::Point2f s1 = transform_point(inv_rot, rx, ry);
        const float fx = s1.x + stage1.bias.x;
        const float fy = s1.y + stage1.bias.y;
        out.landmarks[i].pt = {fx, fy, lz * sx};
        minx = std::min(minx, fx);
        miny = std::min(miny, fy);
        maxx = std::max(maxx, fx);
        maxy = std::max(maxy, fy);
    }

    out.wrist = {out.landmarks[0].pt.x, out.landmarks[0].pt.y};
    out.bbox = {minx, miny, std::max(1.f, maxx - minx),
                std::max(1.f, maxy - miny)};
    {
        const float mx = out.bbox.width * 0.08f;
        const float my = out.bbox.height * 0.08f;
        out.bbox.x -= mx;
        out.bbox.y -= my;
        out.bbox.width += 2 * mx;
        out.bbox.height += 2 * my;
    }
    out.confidence = conf;
    out.handedness = outs[2].at<float>(0, 0);
    out.side_label = out.handedness >= 0.5f ? "R" : "L";
    out.source = "palm";
    out.valid = true;
    return out;
}

HandResult HandTracker::estimate_hand_roi_rotsearch(const cv::Mat& bgr,
                                                    cv::Rect2f roi,
                                                    float min_conf) const {
    // Build a square ROI, run landmark net on 0/90/180/270 in-plane rotations
    // of the crop, pick highest confidence. Pure C++ OpenCV DNN — no palm net.
    HandResult best;
    roi = clamp_rect(roi, bgr.cols, bgr.rows);
    const float side = std::max(roi.width, roi.height) * 1.15f;
    const cv::Point2f c(roi.x + roi.width * 0.5f, roi.y + roi.height * 0.5f);
    roi = clamp_rect({c.x - side * 0.5f, c.y - side * 0.5f, side, side},
                     bgr.cols, bgr.rows);

    const int x0 = static_cast<int>(roi.x);
    const int y0 = static_cast<int>(roi.y);
    const int rw = std::max(1, static_cast<int>(roi.width));
    const int rh = std::max(1, static_cast<int>(roi.height));
    cv::Mat crop = bgr(cv::Rect(x0, y0, rw, rh)).clone();

    for (int rot = 0; rot < 4; ++rot) {
        cv::Mat view = rotate90_cw(crop, rot);
        cv::Mat rgb;
        cv::cvtColor(view, rgb, cv::COLOR_BGR2RGB);
        cv::Mat resized;
        cv::resize(rgb, resized, hand_input_, 0, 0, cv::INTER_LINEAR);
        resized.convertTo(resized, CV_32F, 1.0 / 255.0);
        cv::Mat blob = make_nhwc_blob(resized);

        cv::dnn::Net& hand = const_cast<cv::dnn::Net&>(hand_net_);
        hand.setInput(blob);
        std::vector<cv::Mat> outs;
        hand.forward(outs, hand.getUnconnectedOutLayersNames());
        const float conf = outs[1].at<float>(0, 0);
        if (conf < min_conf || (best.valid && conf <= best.confidence)) {
            continue;
        }

        // Landmarks in rotated crop pixel space (view is rw/rh swapped possibly)
        const float vw = static_cast<float>(view.cols);
        const float vh = static_cast<float>(view.rows);
        const float sx = vw / static_cast<float>(hand_input_.width);
        const float sy = vh / static_cast<float>(hand_input_.height);

        HandResult cand;
        cand.landmarks.resize(21);
        float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
        cv::Mat lm_mat = outs[0].reshape(1, 21);
        for (int i = 0; i < 21; ++i) {
            float lx = lm_mat.at<float>(i, 0) * sx;
            float ly = lm_mat.at<float>(i, 1) * sy;
            // Map from rotated crop back to unrotated crop
            cv::Point2f pc = unrotate_point({lx, ly}, rot, rw, rh);
            const float fx = pc.x + static_cast<float>(x0);
            const float fy = pc.y + static_cast<float>(y0);
            cand.landmarks[i].pt = {fx, fy, lm_mat.at<float>(i, 2) * sx};
            minx = std::min(minx, fx);
            miny = std::min(miny, fy);
            maxx = std::max(maxx, fx);
            maxy = std::max(maxy, fy);
        }
        cand.wrist = {cand.landmarks[0].pt.x, cand.landmarks[0].pt.y};
        cand.bbox = {minx, miny, std::max(1.f, maxx - minx),
                     std::max(1.f, maxy - miny)};
        cand.confidence = conf;
        cand.handedness = outs[2].at<float>(0, 0);
        cand.side_label = cand.handedness >= 0.5f ? "R" : "L";
        cand.source = "rot_search";
        cand.valid = true;
        best = std::move(cand);
    }
    return best;
}

void HandTracker::smooth_landmarks(HandResult& hand, TrackState& tr,
                                   float alpha) const {
    if (tr.smooth_xy.size() != hand.landmarks.size()) {
        tr.smooth_xy.resize(hand.landmarks.size());
        tr.last_landmarks.resize(hand.landmarks.size());
        for (size_t i = 0; i < hand.landmarks.size(); ++i) {
            tr.smooth_xy[i] = {hand.landmarks[i].pt.x, hand.landmarks[i].pt.y};
            tr.last_landmarks[i] = hand.landmarks[i].pt;
        }
        return;
    }
    for (size_t i = 0; i < hand.landmarks.size(); ++i) {
        tr.smooth_xy[i].x =
            alpha * hand.landmarks[i].pt.x + (1.f - alpha) * tr.smooth_xy[i].x;
        tr.smooth_xy[i].y =
            alpha * hand.landmarks[i].pt.y + (1.f - alpha) * tr.smooth_xy[i].y;
        hand.landmarks[i].pt.x = tr.smooth_xy[i].x;
        hand.landmarks[i].pt.y = tr.smooth_xy[i].y;
        tr.last_landmarks[i] = hand.landmarks[i].pt;
    }
    if (!hand.landmarks.empty()) {
        hand.wrist = {hand.landmarks[0].pt.x, hand.landmarks[0].pt.y};
    }
}

void HandTracker::assign_and_fallback(const cv::Mat& bgr,
                                      std::vector<HandResult>& hands,
                                      int max_hands) {
    for (auto& tr : tracks_) {
        if (tr.active) {
            ++tr.age;
        }
    }

    const int n_h = static_cast<int>(hands.size());
    const int n_t = static_cast<int>(tracks_.size());
    std::vector<char> hand_used(n_h, 0);
    std::vector<char> track_used(n_t, 0);

    struct Cand {
        int h, t;
        float cost;
    };
    std::vector<Cand> cands;
    for (int h = 0; h < n_h; ++h) {
        for (int t = 0; t < n_t; ++t) {
            if (!tracks_[t].active) {
                continue;
            }
            float d = std::sqrt(dist2(hands[h].wrist, tracks_[t].wrist));
            d += 35.f * std::fabs(hands[h].handedness - tracks_[t].handedness);
            if (d < track_match_dist_ * 1.6f) {
                cands.push_back({h, t, d});
            }
        }
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.cost < b.cost; });

    auto commit = [&](int h, TrackState& tr, const char* src) {
        hands[h].track_id = tr.id;
        hands[h].source = src;
        tr.wrist = hands[h].wrist;
        tr.handedness = hands[h].handedness;
        tr.last_bbox = hands[h].bbox;
        tr.last_conf = hands[h].confidence;
        tr.age = 0;
        tr.hold_frames = 0;
        ++tr.hits;
        smooth_landmarks(hands[h], tr, landmark_ema_);
        // Refresh synthetic palm from landmarks for next ROI fallback
        tr.last_palm = palm_from_bbox(expand_rect(hands[h].bbox, 1.2f, bgr.cols,
                                                    bgr.rows));
        tr.has_palm = true;
    };

    for (const auto& c : cands) {
        if (hand_used[c.h] || track_used[c.t]) {
            continue;
        }
        hand_used[c.h] = 1;
        track_used[c.t] = 1;
        commit(c.h, tracks_[c.t], hands[c.h].source ? hands[c.h].source : "palm");
    }

    for (int h = 0; h < n_h; ++h) {
        if (hand_used[h]) {
            continue;
        }
        TrackState tr;
        tr.id = next_track_id_++;
        tr.active = true;
        hands[h].track_id = tr.id;
        commit(h, tr, hands[h].source ? hands[h].source : "palm");
        tracks_.push_back(std::move(tr));
    }

    // --- Fallback for tracks not updated: ROI + rotation search (C++ only) ---
    for (int t = 0; t < static_cast<int>(tracks_.size()); ++t) {
        auto& tr = tracks_[t];
        if (!tr.active || track_used.size() > static_cast<size_t>(t) &&
                              t < n_t && track_used[t]) {
            // track_used only sized to old n_t; new tracks are always "used"
            if (t < n_t && track_used[t]) {
                continue;
            }
            if (t >= n_t) {
                continue;  // brand new this frame
            }
        }
        if (t < n_t && track_used[t]) {
            continue;
        }
        if (!tr.active) {
            continue;
        }
        if (static_cast<int>(hands.size()) >= max_hands) {
            // Prefer hold over dropping identity
        }

        cv::Rect2f roi = tr.last_bbox.area() > 1.f
                             ? expand_rect(tr.last_bbox, 1.45f, bgr.cols, bgr.rows)
                             : expand_rect({tr.wrist.x - 80.f, tr.wrist.y - 80.f,
                                            160.f, 160.f},
                                           1.f, bgr.cols, bgr.rows);

        HandResult fb =
            estimate_hand_roi_rotsearch(bgr, roi, roi_fallback_conf_);
        if (!fb.valid && tr.has_palm) {
            // Try classic palm pipeline on last palm box (looser conf)
            PalmDet pp = tr.last_palm;
            pp.box = expand_rect(pp.box, 1.3f, bgr.cols, bgr.rows);
            fb = estimate_hand(bgr, pp, roi_fallback_conf_);
            if (fb.valid) {
                fb.source = "roi_track";
            }
        }
        if (fb.valid) {
            fb.track_id = tr.id;
            if (!fb.source || !*fb.source) {
                fb.source = "roi_track";
            }
            smooth_landmarks(fb, tr, landmark_ema_);
            tr.wrist = fb.wrist;
            tr.handedness = fb.handedness;
            tr.last_bbox = fb.bbox;
            tr.last_conf = fb.confidence;
            tr.age = 0;
            tr.hold_frames = 0;
            tr.last_palm = palm_from_bbox(fb.bbox);
            tr.has_palm = true;
            ++tr.hits;
            // Replace or append
            bool replaced = false;
            for (auto& h : hands) {
                if (h.track_id == tr.id) {
                    h = fb;
                    replaced = true;
                    break;
                }
            }
            if (!replaced && static_cast<int>(hands.size()) < max_hands) {
                hands.push_back(std::move(fb));
            } else if (!replaced) {
                // Replace lowest confidence if this is better
                auto it = std::min_element(
                    hands.begin(), hands.end(),
                    [](const HandResult& a, const HandResult& b) {
                        return a.confidence < b.confidence;
                    });
                if (it != hands.end() && fb.confidence > it->confidence * 0.9f) {
                    *it = std::move(fb);
                }
            }
            continue;
        }

        // Temporal hold: keep last skeleton briefly so it doesn't "pop off"
        if (!tr.last_landmarks.empty() && tr.hold_frames < max_hold_frames_) {
            ++tr.hold_frames;
            HandResult hold;
            hold.valid = true;
            hold.track_id = tr.id;
            hold.confidence = tr.last_conf * 0.85f;
            hold.handedness = tr.handedness;
            hold.side_label = tr.handedness >= 0.5f ? "R" : "L";
            hold.source = "hold";
            hold.landmarks.resize(tr.last_landmarks.size());
            float minx = 1e9f, miny = 1e9f, maxx = -1e9f, maxy = -1e9f;
            for (size_t i = 0; i < tr.last_landmarks.size(); ++i) {
                hold.landmarks[i].pt = tr.last_landmarks[i];
                minx = std::min(minx, tr.last_landmarks[i].x);
                miny = std::min(miny, tr.last_landmarks[i].y);
                maxx = std::max(maxx, tr.last_landmarks[i].x);
                maxy = std::max(maxy, tr.last_landmarks[i].y);
            }
            hold.wrist = tr.wrist;
            hold.bbox = tr.last_bbox.area() > 1.f
                            ? tr.last_bbox
                            : cv::Rect2f(minx, miny, maxx - minx, maxy - miny);
            bool has = false;
            for (const auto& h : hands) {
                if (h.track_id == tr.id) {
                    has = true;
                    break;
                }
            }
            if (!has && static_cast<int>(hands.size()) < max_hands) {
                hands.push_back(std::move(hold));
            }
        }
    }

    for (auto& tr : tracks_) {
        if (tr.age > track_max_age_) {
            tr.active = false;
        }
    }

    if (static_cast<int>(hands.size()) > max_hands) {
        std::sort(hands.begin(), hands.end(),
                  [](const HandResult& a, const HandResult& b) {
                      return a.confidence > b.confidence;
                  });
        hands.resize(max_hands);
    }
}

std::vector<HandResult> HandTracker::detect(const cv::Mat& bgr, int max_hands) {
    std::vector<HandResult> hands;
    hands.reserve(static_cast<size_t>(max_hands) + 2);
    // Multi-orientation palm (0/90/180/270) improves recall when hands rotate.
    auto palms = detect_palms_multirot(bgr, max_hands);
    if (palms.empty()) {
        palms = detect_palms_oriented(bgr);
    }
    if (static_cast<int>(palms.size()) > max_hands) {
        std::partial_sort(palms.begin(), palms.begin() + max_hands, palms.end(),
                          [](const PalmDet& a, const PalmDet& b) {
                              return a.score > b.score;
                          });
        palms.resize(static_cast<size_t>(max_hands));
    }
    for (const auto& palm : palms) {
        HandResult h = estimate_hand(bgr, palm);
        if (h.valid) {
            h.source = "palm";
            hands.push_back(std::move(h));
        }
    }
    assign_and_fallback(bgr, hands, max_hands);
    return hands;
}

float HandTracker::hand_scale(const HandResult& hand) {
    if (hand.landmarks.size() < 10) {
        return 100.f;
    }
    const auto& a = hand.landmarks[0].pt;
    const auto& b = hand.landmarks[9].pt;
    float s = std::sqrt(dist2({a.x, a.y}, {b.x, b.y}));
    if (hand.landmarks.size() > 12) {
        const auto& tip = hand.landmarks[12].pt;
        s = std::max(s, std::sqrt(dist2({a.x, a.y}, {tip.x, tip.y})) * 0.55f);
    }
    return std::max(35.f, s);
}

float HandTracker::pinch_threshold(const HandResult& hand, float pinch_ratio) {
    return hand_scale(hand) * pinch_ratio;
}

bool HandTracker::is_pinching(const HandResult& hand, float threshold_px) {
    if (!hand.valid || hand.landmarks.size() < 9) {
        return false;
    }
    const auto& thumb = hand.landmarks[4].pt;
    const auto& index = hand.landmarks[8].pt;
    return std::sqrt(dist2({thumb.x, thumb.y}, {index.x, index.y})) <
           threshold_px;
}

void HandTracker::draw(cv::Mat& bgr, const std::vector<HandResult>& hands,
                       bool highlight_pinch, float pinch_ratio) {
    for (const auto& hand : hands) {
        if (!hand.valid) {
            continue;
        }
        const float pthresh = pinch_threshold(hand, pinch_ratio);
        const bool pinch = is_pinching(hand, pthresh);
        const cv::Scalar col = track_color(hand.track_id);
        const cv::Scalar bone =
            pinch && highlight_pinch ? cv::Scalar(0, 0, 255) : col;

        cv::rectangle(bgr, hand.bbox, col, 2);
        const std::string label = cv::format(
            "Hand #%d %s [%s] %.2f", hand.track_id,
            hand.side_label ? hand.side_label : "?",
            hand.source ? hand.source : "?", hand.confidence);
        cv::putText(bgr, label,
                    cv::Point(static_cast<int>(hand.bbox.x),
                              std::max(18, static_cast<int>(hand.bbox.y) - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, col, 2);

        for (const auto& [a, b] : hand_connections()) {
            if (a >= static_cast<int>(hand.landmarks.size()) ||
                b >= static_cast<int>(hand.landmarks.size())) {
                continue;
            }
            const auto& pa = hand.landmarks[a].pt;
            const auto& pb = hand.landmarks[b].pt;
            cv::line(bgr, {cvRound(pa.x), cvRound(pa.y)},
                     {cvRound(pb.x), cvRound(pb.y)}, bone, 2, cv::LINE_AA);
        }
        for (const auto& lm : hand.landmarks) {
            cv::circle(bgr, {cvRound(lm.pt.x), cvRound(lm.pt.y)}, 4,
                       cv::Scalar(0, 255, 255), -1, cv::LINE_AA);
        }
        if (hand.landmarks.size() > 8) {
            const auto& t = hand.landmarks[4].pt;
            const auto& ix = hand.landmarks[8].pt;
            cv::circle(bgr, {cvRound(t.x), cvRound(t.y)}, 9,
                       cv::Scalar(255, 128, 0), 2, cv::LINE_AA);
            cv::circle(bgr, {cvRound(ix.x), cvRound(ix.y)}, 9,
                       cv::Scalar(255, 0, 255), 2, cv::LINE_AA);
            if (pinch) {
                cv::line(bgr, {cvRound(t.x), cvRound(t.y)},
                         {cvRound(ix.x), cvRound(ix.y)}, cv::Scalar(0, 0, 255),
                         3, cv::LINE_AA);
            }
        }
    }
}
