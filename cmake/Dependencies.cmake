# Third-party dependencies for VisionLab
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio dnn)

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS /opt/homebrew/include/onnxruntime /usr/local/include/onnxruntime
          /usr/include/onnxruntime $ENV{ONNXRUNTIME_ROOT}/include)

find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    PATHS /opt/homebrew/lib /usr/local/lib /usr/lib $ENV{ONNXRUNTIME_ROOT}/lib)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "ONNX Runtime not found (brew install onnxruntime)")
endif()

find_path(NLOHMANN_JSON_INCLUDE nlohmann/json.hpp
    PATHS /opt/homebrew/include /usr/local/include)

find_path(HPDF_INCLUDE_DIR hpdf.h PATHS /opt/homebrew/include /usr/local/include)
find_library(HPDF_LIB NAMES hpdf libhpdf PATHS /opt/homebrew/lib /usr/local/lib)

message(STATUS "OpenCV        ${OpenCV_VERSION}")
message(STATUS "ONNX Runtime  ${ONNXRUNTIME_INCLUDE_DIR}")
