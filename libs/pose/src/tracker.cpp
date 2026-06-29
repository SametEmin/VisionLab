#include "visionlab/pose/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

PoseTracker::PoseTracker() : config_() {}

PoseTracker::PoseTracker(Config config) : config_(std::move(config)) {}

float PoseTracker::iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float inter = (a & b).area();
    const float uni = a.area() + b.area() - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

float PoseTracker::center_dist(const cv::Rect2f& a, const cv::Rect2f& b) {
    const cv::Point2f ca(a.x + a.width * 0.5f, a.y + a.height * 0.5f);
    const cv::Point2f cb(b.x + b.width * 0.5f, b.y + b.height * 0.5f);
    const float dx = ca.x - cb.x;
    const float dy = ca.y - cb.y;
    return std::sqrt(dx * dx + dy * dy);
}

void PoseTracker::reset() {
    tracks_.clear();
    next_id_ = 0;
}

void PoseTracker::update(std::vector<Pose>& detections, int frame_index,
                         double timestamp_sec) {
    const int n_det = static_cast<int>(detections.size());
    const int n_trk = static_cast<int>(tracks_.size());

    std::vector<char> det_used(n_det, 0);
    std::vector<char> trk_used(n_trk, 0);

    // Build cost: prefer high IoU; fall back to center distance.
    struct Cand {
        int t = 0;
        int d = 0;
        float score = 0.f;  // higher is better
    };
    std::vector<Cand> cands;
    cands.reserve(n_trk * n_det);

    for (int t = 0; t < n_trk; ++t) {
        if (!tracks_[t].active) {
            continue;
        }
        for (int d = 0; d < n_det; ++d) {
            const float ov = iou(tracks_[t].last_pose.bbox, detections[d].bbox);
            const float dist =
                center_dist(tracks_[t].last_pose.bbox, detections[d].bbox);
            float score = ov;
            if (ov < config_.iou_threshold) {
                if (dist > config_.max_center_dist) {
                    continue;
                }
                // Map distance into a weak score so close centers still match.
                score = 0.01f + (1.f - dist / config_.max_center_dist) * 0.29f;
            }
            cands.push_back({t, d, score});
        }
    }

    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.score > b.score; });

    for (const auto& c : cands) {
        if (trk_used[c.t] || det_used[c.d]) {
            continue;
        }
        trk_used[c.t] = 1;
        det_used[c.d] = 1;

        auto& tr = tracks_[c.t];
        detections[c.d].track_id = tr.id;
        tr.last_pose = detections[c.d];
        tr.last_frame = frame_index;
        tr.age = 0;
        ++tr.hits;

        PoseTrack::Sample s;
        s.frame_index = frame_index;
        s.timestamp_sec = timestamp_sec;
        s.pose = detections[c.d];
        s.valid = true;
        tr.trajectory.samples.push_back(std::move(s));
    }

    // Unmatched detections → new tracks
    for (int d = 0; d < n_det; ++d) {
        if (det_used[d]) {
            continue;
        }
        InternalTrack tr;
        tr.id = next_id_++;
        detections[d].track_id = tr.id;
        tr.last_pose = detections[d];
        tr.last_frame = frame_index;
        tr.age = 0;
        tr.hits = 1;
        tr.trajectory.track_id = tr.id;

        PoseTrack::Sample s;
        s.frame_index = frame_index;
        s.timestamp_sec = timestamp_sec;
        s.pose = detections[d];
        s.valid = true;
        tr.trajectory.samples.push_back(std::move(s));
        tracks_.push_back(std::move(tr));
    }

    // Age unmatched tracks
    for (int t = 0; t < static_cast<int>(tracks_.size()); ++t) {
        if (!tracks_[t].active) {
            continue;
        }
        if (trk_used.size() > static_cast<size_t>(t) && trk_used[t]) {
            continue;
        }
        // New tracks created this frame are always "matched" via det_used path;
        // only pre-existing unmatched get aged. Tracks appended after loop have
        // indices >= old n_trk — skip aging those.
        if (t >= n_trk) {
            continue;
        }
        ++tracks_[t].age;
        if (tracks_[t].age > config_.max_age) {
            tracks_[t].active = false;
        }
    }
}

std::vector<PoseTrack> PoseTracker::finalize() const {
    std::vector<PoseTrack> out;
    out.reserve(tracks_.size());
    for (const auto& tr : tracks_) {
        if (tr.hits < config_.min_hits) {
            continue;
        }
        if (tr.trajectory.samples.empty()) {
            continue;
        }
        out.push_back(tr.trajectory);
    }
    return out;
}
