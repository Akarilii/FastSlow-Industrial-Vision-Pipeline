#include "trt_detector.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace fs = std::filesystem;

static const std::vector<std::string> kClassNames = {
    "falsecopper", "missinghole", "mousebite", "opencircuit",
    "pinhole", "scratch", "shortcircuit", "spur"
};

static void draw_detections(cv::Mat& img, const std::vector<Detection>& dets) {
    for (const auto& d : dets) {
        cv::rectangle(img, d.box, cv::Scalar(0, 0, 255), 2);
        std::string label = (d.class_id < static_cast<int>(kClassNames.size())
                                 ? kClassNames[d.class_id]
                                 : std::to_string(d.class_id)) +
                            " " + cv::format("%.2f", d.confidence);
        cv::putText(img, label,
                    cv::Point(static_cast<int>(d.box.x), std::max(12, static_cast<int>(d.box.y) - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 255), 1);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage:\n"
                  << "  Benchmark dir: " << argv[0] << " <engine_path> <img_dir> [warmup=50] [iters=500]\n"
                  << "  Single image : " << argv[0] << " <engine_path> <img_path> --vis <out_img>\n";
        return 1;
    }

    std::string engine_path = argv[1];
    std::string target_path = argv[2];

    try {
        // Single image visualization & accuracy alignment mode
        if (argc >= 5 && std::string(argv[3]) == "--vis") {
            std::string out_img = argv[4];
            TrtYoloDetector detector(engine_path, 0.25f, 0.45f);
            cv::Mat img = cv::imread(target_path);
            if (img.empty()) {
                std::cerr << "Failed to read image: " << target_path << std::endl;
                return 1;
            }
            FrameTiming timing;
            auto dets = detector.infer(img, &timing);
            std::cout << "Detections (" << dets.size() << ") | Total=" << std::fixed
                      << std::setprecision(3) << timing.total_ms << " ms\n";
            for (const auto& d : dets) {
                std::cout << "  cls=" << d.class_id << " (" << kClassNames[d.class_id]
                          << ") conf=" << std::setprecision(4) << d.confidence
                          << " xyxy=[" << std::setprecision(1)
                          << d.box.x << ", " << d.box.y << ", "
                          << (d.box.x + d.box.width) << ", " << (d.box.y + d.box.height) << "]\n";
            }
            draw_detections(img, dets);
            cv::imwrite(out_img, img);
            std::cout << "Saved visualization to: " << out_img << std::endl;
            return 0;
        }

        // Directory benchmark mode
        int warmup_iters = (argc >= 4) ? std::stoi(argv[3]) : 50;
        int bench_iters = (argc >= 5) ? std::stoi(argv[4]) : 500;

        std::vector<std::string> img_paths;
        for (const auto& entry : fs::directory_iterator(target_path)) {
            if (!entry.is_regular_file()) continue;
            auto ext = entry.path().extension().string();
            if (ext == ".jpg" || ext == ".png" || ext == ".jpeg") {
                img_paths.push_back(entry.path().string());
            }
        }
        std::sort(img_paths.begin(), img_paths.end());
        if (img_paths.empty()) {
            std::cerr << "No images found in: " << target_path << std::endl;
            return 1;
        }

        // Preload up to bench_iters images into RAM so disk I/O does not pollute inference latency
        int preload_n = std::min(static_cast<int>(img_paths.size()), bench_iters);
        std::vector<cv::Mat> imgs;
        imgs.reserve(preload_n);
        for (int i = 0; i < preload_n; ++i) {
            imgs.push_back(cv::imread(img_paths[i]));
        }

        TrtYoloDetector detector(engine_path, 0.25f, 0.45f);

        // Warmup
        for (int i = 0; i < warmup_iters; ++i) {
            detector.infer(imgs[i % preload_n]);
        }

        // Timed benchmark
        std::vector<double> pre_ms, inf_ms, post_ms, tot_ms;
        pre_ms.reserve(bench_iters);
        inf_ms.reserve(bench_iters);
        post_ms.reserve(bench_iters);
        tot_ms.reserve(bench_iters);

        for (int i = 0; i < bench_iters; ++i) {
            FrameTiming t;
            detector.infer(imgs[i % preload_n], &t);
            pre_ms.push_back(t.preprocess_ms);
            inf_ms.push_back(t.inference_ms);
            post_ms.push_back(t.postprocess_ms);
            tot_ms.push_back(t.total_ms);
        }

        auto mean = [](const std::vector<double>& v) {
            return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
        };
        std::vector<double> sorted_tot = tot_ms;
        std::sort(sorted_tot.begin(), sorted_tot.end());
        double p99 = sorted_tot[static_cast<size_t>(sorted_tot.size() * 0.99)];

        double avg_pre = mean(pre_ms);
        double avg_inf = mean(inf_ms);
        double avg_post = mean(post_ms);
        double avg_tot = mean(tot_ms);
        double fps = 1000.0 / avg_tot;

        std::cout << std::fixed << std::setprecision(3)
                  << "=== C++ TensorRT Benchmark (" << bench_iters << " iters, warmup=" << warmup_iters << ") ===\n"
                  << "  Preprocess  : " << avg_pre << " ms\n"
                  << "  Inference   : " << avg_inf << " ms (H2D + enqueueV3 + D2H)\n"
                  << "  Postprocess : " << avg_post << " ms\n"
                  << "  Total Avg   : " << avg_tot << " ms\n"
                  << "  Total P99   : " << p99 << " ms\n"
                  << "  Throughput  : " << std::setprecision(1) << fps << " FPS\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
