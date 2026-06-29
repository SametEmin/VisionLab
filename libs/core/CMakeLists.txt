add_library(visionlab_core STATIC src/paths.cpp)
target_include_directories(visionlab_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
visionlab_set_warnings(visionlab_core)
