#include "trt_detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err = (call);                                                        \
        if (err != cudaSuccess) {                                                        \
            throw std::runtime_error(std::string("CUDA error: ") +                       \
                                     cudaGetErrorString(err));                           \
        }                                                                                \
    } while (0)

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) {
        std::cerr << "[TRT] " << msg << std::endl;
    }
}

TrtYoloDetector::TrtYoloDetector(const std::string& engine_path,
                                 float conf_thresh,
                                 float iou_thresh)
    : conf_thresh_(conf_thresh), iou_thresh_(iou_thresh) {
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.good()) {
        throw std::runtime_error("Failed to open TensorRT engine: " + engine_path);
    }
    size_t size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();

    runtime_ = nvinfer1::createInferRuntime(logger_);
    if (!runtime_) {
        throw std::runtime_error("Failed to create TensorRT IRuntime");
    }
    engine_ = runtime_->deserializeCudaEngine(engine_data.data(), size);
    if (!engine_) {
        throw std::runtime_error("Failed to deserialize TensorRT engine");
    }
    context_ = engine_->createExecutionContext();
    if (!context_) {
        throw std::runtime_error("Failed to create IExecutionContext");
    }

    int nb_io = engine_->getNbIOTensors();
    for (int i = 0; i < nb_io; ++i) {
        const char* name = engine_->getIOTensorName(i);
        auto mode = engine_->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_name_ = name;
        } else {
            output_name_ = name;
        }
    }

    auto in_dims = engine_->getTensorShape(input_name_.c_str());
    auto out_dims = engine_->getTensorShape(output_name_.c_str());
    input_h_ = in_dims.d[2];
    input_w_ = in_dims.d[3];
    num_channels_ = out_dims.d[1];
    num_anchors_ = out_dims.d[2];
    num_classes_ = num_channels_ - 4;

    input_bytes_ = static_cast<size_t>(1) * 3 * input_h_ * input_w_ * sizeof(float);
    output_bytes_ = static_cast<size_t>(1) * num_channels_ * num_anchors_ * sizeof(float);

    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUDA_CHECK(cudaEventCreate(&ev_start_));
    CUDA_CHECK(cudaEventCreate(&ev_stop_));
    CUDA_CHECK(cudaMalloc(&device_input_, input_bytes_));
    CUDA_CHECK(cudaMalloc(&device_output_, output_bytes_));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&host_input_), input_bytes_));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&host_output_), output_bytes_));

    context_->setTensorAddress(input_name_.c_str(), device_input_);
    context_->setTensorAddress(output_name_.c_str(), device_output_);

    std::cout << "[TrtYoloDetector] Loaded " << engine_path
              << " | Input: [1, 3, " << input_h_ << ", " << input_w_ << "]"
              << " | Output: [1, " << num_channels_ << ", " << num_anchors_ << "]"
              << " (nc=" << num_classes_ << ")" << std::endl;
}

TrtYoloDetector::~TrtYoloDetector() {
    if (ev_start_) cudaEventDestroy(ev_start_);
    if (ev_stop_) cudaEventDestroy(ev_stop_);
    if (stream_) cudaStreamDestroy(stream_);
    if (device_input_) cudaFree(device_input_);
    if (device_output_) cudaFree(device_output_);
    if (host_input_) cudaFreeHost(host_input_);
    if (host_output_) cudaFreeHost(host_output_);
    if (context_) delete context_;
    if (engine_) delete engine_;
    if (runtime_) delete runtime_;
}

void TrtYoloDetector::preprocess(const cv::Mat& bgr_img, float& scale, int& pad_x, int& pad_y) {
    int orig_w = bgr_img.cols;
    int orig_h = bgr_img.rows;

    scale = std::min(static_cast<float>(input_w_) / orig_w,
                     static_cast<float>(input_h_) / orig_h);
    int new_w = static_cast<int>(std::round(orig_w * scale));
    int new_h = static_cast<int>(std::round(orig_h * scale));

    pad_x = (input_w_ - new_w) / 2;
    pad_y = (input_h_ - new_h) / 2;

    cv::Mat resized;
    if (orig_w != new_w || orig_h != new_h) {
        cv::resize(bgr_img, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = bgr_img;
    }

    cv::Mat padded;
    if (new_w != input_w_ || new_h != input_h_) {
        int pad_right = input_w_ - new_w - pad_x;
        int pad_bottom = input_h_ - new_h - pad_y;
        cv::copyMakeBorder(resized, padded, pad_y, pad_bottom, pad_x, pad_right,
                           cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    } else {
        padded = resized;
    }

    const int plane_size = input_h_ * input_w_;
    float* r_ptr = host_input_;
    float* g_ptr = host_input_ + plane_size;
    float* b_ptr = host_input_ + 2 * plane_size;

    const float inv255 = 1.0f / 255.0f;
    for (int y = 0; y < input_h_; ++y) {
        const cv::Vec3b* row = padded.ptr<cv::Vec3b>(y);
        int row_offset = y * input_w_;
        for (int x = 0; x < input_w_; ++x) {
            int idx = row_offset + x;
            b_ptr[idx] = row[x][0] * inv255;
            g_ptr[idx] = row[x][1] * inv255;
            r_ptr[idx] = row[x][2] * inv255;
        }
    }
}

std::vector<Detection> TrtYoloDetector::postprocess(float scale,
                                                    int pad_x,
                                                    int pad_y,
                                                    int orig_w,
                                                    int orig_h) {
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;
    boxes.reserve(256);
    scores.reserve(256);
    class_ids.reserve(256);

    const float* cx_ptr = host_output_;
    const float* cy_ptr = host_output_ + num_anchors_;
    const float* w_ptr = host_output_ + 2 * num_anchors_;
    const float* h_ptr = host_output_ + 3 * num_anchors_;

    for (int i = 0; i < num_anchors_; ++i) {
        int best_cls = -1;
        float best_score = conf_thresh_;
        for (int c = 0; c < num_classes_; ++c) {
            float sc = host_output_[(4 + c) * num_anchors_ + i];
            if (sc > best_score) {
                best_score = sc;
                best_cls = c;
            }
        }
        if (best_cls < 0) continue;

        float cx = cx_ptr[i];
        float cy = cy_ptr[i];
        float w = w_ptr[i];
        float h = h_ptr[i];

        float x1 = (cx - 0.5f * w - pad_x) / scale;
        float y1 = (cy - 0.5f * h - pad_y) / scale;
        float x2 = (cx + 0.5f * w - pad_x) / scale;
        float y2 = (cy + 0.5f * h - pad_y) / scale;

        x1 = std::clamp(x1, 0.0f, static_cast<float>(orig_w));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(orig_h));
        x2 = std::clamp(x2, 0.0f, static_cast<float>(orig_w));
        y2 = std::clamp(y2, 0.0f, static_cast<float>(orig_h));

        boxes.emplace_back(static_cast<int>(std::round(x1)),
                           static_cast<int>(std::round(y1)),
                           static_cast<int>(std::round(x2 - x1)),
                           static_cast<int>(std::round(y2 - y1)));
        scores.push_back(best_score);
        class_ids.push_back(best_cls);
    }

    std::vector<cv::Rect> offset_boxes;
    offset_boxes.reserve(boxes.size());
    for (size_t i = 0; i < boxes.size(); ++i) {
        int offset = class_ids[i] * 4096;
        offset_boxes.emplace_back(boxes[i].x + offset, boxes[i].y + offset,
                                  boxes[i].width, boxes[i].height);
    }

    std::vector<int> keep_indices;
    cv::dnn::NMSBoxes(offset_boxes, scores, conf_thresh_, iou_thresh_, keep_indices);

    std::vector<Detection> detections;
    detections.reserve(keep_indices.size());
    for (int idx : keep_indices) {
        Detection det;
        det.class_id = class_ids[idx];
        det.confidence = scores[idx];
        det.box = cv::Rect2f(static_cast<float>(boxes[idx].x),
                             static_cast<float>(boxes[idx].y),
                             static_cast<float>(boxes[idx].width),
                             static_cast<float>(boxes[idx].height));
        detections.push_back(det);
    }
    return detections;
}

std::vector<Detection> TrtYoloDetector::infer(const cv::Mat& bgr_img, FrameTiming* timing) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    float scale = 1.0f;
    int pad_x = 0, pad_y = 0;
    preprocess(bgr_img, scale, pad_x, pad_y);
    auto t1 = Clock::now();

    CUDA_CHECK(cudaMemcpyAsync(device_input_, host_input_, input_bytes_,
                               cudaMemcpyHostToDevice, stream_));
    if (timing) {
        CUDA_CHECK(cudaEventRecord(ev_start_, stream_));
    }
    if (!context_->enqueueV3(stream_)) {
        throw std::runtime_error("TensorRT enqueueV3 failed");
    }
    if (timing) {
        CUDA_CHECK(cudaEventRecord(ev_stop_, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(host_output_, device_output_, output_bytes_,
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    auto t2 = Clock::now();

    auto dets = postprocess(scale, pad_x, pad_y, bgr_img.cols, bgr_img.rows);
    auto t3 = Clock::now();

    if (timing) {
        float gpu_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev_start_, ev_stop_));
        timing->preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing->gpu_compute_ms = static_cast<double>(gpu_ms);
        timing->inference_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        timing->postprocess_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        timing->total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
    }
    return dets;
}
