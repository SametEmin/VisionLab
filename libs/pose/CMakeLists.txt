add_library(visionlab_pose STATIC
    src/estimator.cpp
    src/tracker.cpp
    src/smoother.cpp
    src/pipeline.cpp
)
target_include_directories(visionlab_pose PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ONNXRUNTIME_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(visionlab_pose PUBLIC
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
)
visionlab_set_warnings(visionlab_pose)
