cmake_minimum_required(VERSION 3.18)
project(yolo_trt_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -fPIC")

set(CONDA_PREFIX "/data/jinhao/envs/cv_vlm" CACHE PATH "Conda environment root")
set(TRT_ROOT "/data/jinhao/TensorRT-8.6.1.6" CACHE PATH "TensorRT 8.6 root")
set(CUDA_ROOT "/usr/local/cuda" CACHE PATH "CUDA Toolkit root")

set(CMAKE_PREFIX_PATH "${CONDA_PREFIX}" ${CMAKE_PREFIX_PATH})
set(Python_EXECUTABLE "${CONDA_PREFIX}/bin/python")
set(PYBIND11_FINDPYTHON ON)

find_package(OpenCV REQUIRED PATHS "${CONDA_PREFIX}/lib/cmake/opencv4" NO_DEFAULT_PATH)
find_package(pybind11 REQUIRED PATHS "${CONDA_PREFIX}/lib/python3.10/site-packages/pybind11/share/cmake/pybind11" NO_DEFAULT_PATH)

include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_ROOT}/include
    ${TRT_ROOT}/include
)

link_directories(
    ${CUDA_ROOT}/lib64
    ${TRT_ROOT}/lib
    ${CONDA_PREFIX}/lib
)

# 1. Standalone C++17 executable
add_executable(yolo_trt_infer
    src/main.cpp
    src/trt_detector.cpp
)

target_link_libraries(yolo_trt_infer
    ${OpenCV_LIBS}
    nvinfer
    cudart
)

set_target_properties(yolo_trt_infer PROPERTIES
    BUILD_RPATH "${TRT_ROOT}/lib;${CUDA_ROOT}/lib64;${CONDA_PREFIX}/lib"
    INSTALL_RPATH "${TRT_ROOT}/lib;${CUDA_ROOT}/lib64;${CONDA_PREFIX}/lib"
)

# 2. pybind11 Python extension module: pcb_trt_cpp
pybind11_add_module(pcb_trt_cpp
    src/pybind_wrapper.cpp
    src/trt_detector.cpp
)

target_link_libraries(pcb_trt_cpp PRIVATE
    ${OpenCV_LIBS}
    nvinfer
    cudart
)

set_target_properties(pcb_trt_cpp PROPERTIES
    BUILD_RPATH "${TRT_ROOT}/lib;${CUDA_ROOT}/lib64;${CONDA_PREFIX}/lib"
    INSTALL_RPATH "${TRT_ROOT}/lib;${CUDA_ROOT}/lib64;${CONDA_PREFIX}/lib"
)
