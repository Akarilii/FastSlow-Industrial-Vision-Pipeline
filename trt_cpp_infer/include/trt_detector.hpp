#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>

#include <memory>
#include <string>
#include <vector>

struct Detection {
    int class_id;
    float confidence;
    cv::Rect2f box; // x1, y1, width, height in original image coordinates
};

struct FrameTiming {
    double preprocess_ms = 0.0;
    double gpu_compute_ms = 0.0; // Pure enqueueV3 GPU kernel time via cudaEvent
    double inference_ms = 0.0;   // H2D + enqueueV3 + D2H + stream sync
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
};

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

class TrtYoloDetector {
public:
    explicit TrtYoloDetector(const std::string& engine_path,
                             float conf_thresh = 0.25f,
                             float iou_thresh = 0.45f);
    ~TrtYoloDetector();

    TrtYoloDetector(const TrtYoloDetector&) = delete;
    TrtYoloDetector& operator=(const TrtYoloDetector&) = delete;

    std::vector<Detection> infer(const cv::Mat& bgr_img, FrameTiming* timing = nullptr);

    int input_width() const { return input_w_; }
    int input_height() const { return input_h_; }
    int num_classes() const { return num_classes_; }
    int num_anchors() const { return num_anchors_; }

private:
    void preprocess(const cv::Mat& bgr_img, float& scale, int& pad_x, int& pad_y);
    std::vector<Detection> postprocess(float scale, int pad_x, int pad_y, int orig_w, int orig_h);

    TrtLogger logger_;
    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_start_ = nullptr;
    cudaEvent_t ev_stop_ = nullptr;

    std::string input_name_;
    std::string output_name_;

    int input_h_ = 640;
    int input_w_ = 640;
    int num_channels_ = 12; // 4 + nc
    int num_classes_ = 8;
    int num_anchors_ = 8400;

    size_t input_bytes_ = 0;
    size_t output_bytes_ = 0;

    // Pinned host memory (cudaMallocHost) for true async DMA H2D/D2H transfers
    float* host_input_ = nullptr;
    float* host_output_ = nullptr;

    // Device buffers (cudaMalloc)
    void* device_input_ = nullptr;
    void* device_output_ = nullptr;

    float conf_thresh_;
    float iou_thresh_;
};
