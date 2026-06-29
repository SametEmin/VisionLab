#pragma once

#include "visionlab/hand/tracker.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// Double-buffered async hand detection (C++11/17 concurrency).
// UI thread swaps in latest results without blocking on DNN every frame.
class AsyncHandDetect {
public:
    explicit AsyncHandDetect(HandTracker& tracker, int max_hands = 2)
        : tracker_(tracker), max_hands_(max_hands) {
        worker_ = std::thread([this] { loop(); });
    }

    ~AsyncHandDetect() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
            has_job_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    AsyncHandDetect(const AsyncHandDetect&) = delete;
    AsyncHandDetect& operator=(const AsyncHandDetect&) = delete;

    // Non-blocking: copies frame into job slot and wakes worker if idle.
    void submit(const cv::Mat& bgr) {
        if (bgr.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        bgr.copyTo(job_frame_);
        has_job_ = true;
        pending_ = true;
        cv_.notify_one();
    }

    // Latest completed results (move-friendly). Returns false if never ready.
    bool latest(std::vector<HandResult>& out) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!has_result_) {
            return false;
        }
        out = result_;  // copy small vector of hands (2 max) — cheap vs DNN
        return true;
    }

    // Steal results with move.
    bool take(std::vector<HandResult>& out) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!has_result_) {
            return false;
        }
        out = std::move(result_);
        has_result_ = false;
        result_.clear();
        return true;
    }

    bool busy() const { return pending_.load(std::memory_order_relaxed); }

private:
    void loop() {
        cv::Mat local;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] { return has_job_ || stop_; });
                if (stop_) {
                    return;
                }
                job_frame_.copyTo(local);
                has_job_ = false;
            }
            // Run DNN outside lock (main C++ win: overlap capture/draw with infer)
            std::vector<HandResult> hands = tracker_.detect(local, max_hands_);
            {
                std::lock_guard<std::mutex> lock(mu_);
                result_ = std::move(hands);
                has_result_ = true;
                pending_ = false;
            }
        }
    }

    HandTracker& tracker_;
    int max_hands_ = 2;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    cv::Mat job_frame_;
    std::vector<HandResult> result_;
    bool has_job_ = false;
    bool has_result_ = false;
    bool stop_ = false;
    std::atomic<bool> pending_{false};
};
