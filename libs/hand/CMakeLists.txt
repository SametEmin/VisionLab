add_library(visionlab_hand STATIC
    src/tracker.cpp
    src/gesture.cpp
    src/smooth.cpp
    src/effects.cpp
)
target_include_directories(visionlab_hand PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(visionlab_hand PUBLIC ${OpenCV_LIBS})
visionlab_set_warnings(visionlab_hand)
