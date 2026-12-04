#include "trt_detector.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

class PyTrtDetector {
public:
    PyTrtDetector(const std::string& engine_path,
                  float conf_thresh = 0.25f,
                  float iou_thresh = 0.45f)
        : detector_(std::make_unique<TrtYoloDetector>(engine_path, conf_thresh, iou_thresh)) {}

    std::vector<std::array<float, 6>> infer(
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> np_bgr_image) {
        py::buffer_info info = np_bgr_image.request();
        if (info.ndim != 3 || info.shape[2] != 3) {
            throw std::runtime_error("Expected HxWx3 uint8 BGR numpy array");
        }
        int h = static_cast<int>(info.shape[0]);
        int w = static_cast<int>(info.shape[1]);
        cv::Mat img(h, w, CV_8UC3, info.ptr);

        std::vector<Detection> dets;
        {
            py::gil_scoped_release release;
            dets = detector_->infer(img, nullptr);
        }

        std::vector<std::array<float, 6>> out;
        out.reserve(dets.size());
        for (const auto& d : dets) {
            out.push_back({d.box.x,
                           d.box.y,
                           d.box.x + d.box.width,
                           d.box.y + d.box.height,
                           d.confidence,
                           static_cast<float>(d.class_id)});
        }
        return out;
    }

    py::tuple infer_with_timing(
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> np_bgr_image) {
        py::buffer_info info = np_bgr_image.request();
        if (info.ndim != 3 || info.shape[2] != 3) {
            throw std::runtime_error("Expected HxWx3 uint8 BGR numpy array");
        }
        int h = static_cast<int>(info.shape[0]);
        int w = static_cast<int>(info.shape[1]);
        cv::Mat img(h, w, CV_8UC3, info.ptr);

        FrameTiming timing;
        std::vector<Detection> dets;
        {
            py::gil_scoped_release release;
            dets = detector_->infer(img, &timing);
        }

        std::vector<std::array<float, 6>> out;
        out.reserve(dets.size());
        for (const auto& d : dets) {
            out.push_back({d.box.x,
                           d.box.y,
                           d.box.x + d.box.width,
                           d.box.y + d.box.height,
                           d.confidence,
                           static_cast<float>(d.class_id)});
        }

        py::dict tdict;
        tdict["preprocess_ms"] = timing.preprocess_ms;
        tdict["gpu_compute_ms"] = timing.gpu_compute_ms;
        tdict["inference_ms"] = timing.inference_ms;
        tdict["postprocess_ms"] = timing.postprocess_ms;
        tdict["total_ms"] = timing.total_ms;
        return py::make_tuple(out, tdict);
    }

    int input_width() const { return detector_->input_width(); }
    int input_height() const { return detector_->input_height(); }
    int num_classes() const { return detector_->num_classes(); }

private:
    std::unique_ptr<TrtYoloDetector> detector_;
};

PYBIND11_MODULE(pcb_trt_cpp, m) {
    m.doc() = "C++17 TensorRT 8.6 async YOLOv11 PCB defect detector with pybind11 bindings";
    py::class_<PyTrtDetector>(m, "TrtDetector")
        .def(py::init<const std::string&, float, float>(),
             py::arg("engine_path"),
             py::arg("conf_thresh") = 0.25f,
             py::arg("iou_thresh") = 0.45f)
        .def("infer", &PyTrtDetector::infer, py::arg("np_bgr_image"),
             "Run C++ TensorRT inference on HxWx3 uint8 BGR image -> [[x1, y1, x2, y2, conf, cls_id], ...]")
        .def("infer_with_timing", &PyTrtDetector::infer_with_timing, py::arg("np_bgr_image"),
             "Run inference and return (boxes, timing_dict) including cudaEvent pure GPU compute time")
        .def_property_readonly("input_width", &PyTrtDetector::input_width)
        .def_property_readonly("input_height", &PyTrtDetector::input_height)
        .def_property_readonly("num_classes", &PyTrtDetector::num_classes);
}
