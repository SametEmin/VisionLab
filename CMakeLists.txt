cmake_minimum_required(VERSION 3.16)
project(VisionLab LANGUAGES CXX VERSION 1.0.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Dependencies)
include(CompilerOptions)

# ---- Libraries ----
add_subdirectory(libs/core)
add_subdirectory(libs/pose)
add_subdirectory(libs/hand)
add_subdirectory(libs/platform)

# ---- Apps ----
function(visionlab_app name)
    add_executable(${name} ${ARGN})
    visionlab_set_warnings(${name})
endfunction()

# CLI: single-image / video / webcam pose
visionlab_app(pose_estimate apps/pose_estimate/main.cpp)
target_link_libraries(pose_estimate PRIVATE visionlab_pose)

# CLI: full pose pipeline
visionlab_app(pose_pipeline apps/pose_pipeline/main.cpp)
target_link_libraries(pose_pipeline PRIVATE visionlab_pose)

# CLI: hand webcam (legacy full-featured entry)
visionlab_app(hand_webcam apps/hand_webcam/main.cpp)
target_link_libraries(hand_webcam PRIVATE visionlab_hand visionlab_platform)

# PDF report (optional libharu)
if(HPDF_INCLUDE_DIR AND HPDF_LIB)
    visionlab_app(report_pdf apps/report_pdf/main.cpp)
    target_include_directories(report_pdf PRIVATE ${HPDF_INCLUDE_DIR})
    target_link_libraries(report_pdf PRIVATE ${HPDF_LIB})
    message(STATUS "report_pdf enabled (libharu)")
else()
    message(WARNING "libharu not found — report_pdf skipped")
endif()

# MCP video server (optional nlohmann_json)
if(NLOHMANN_JSON_INCLUDE)
    visionlab_app(mcp_video_server apps/mcp_server/main.cpp)
    target_include_directories(mcp_video_server PRIVATE ${NLOHMANN_JSON_INCLUDE})
    target_link_libraries(mcp_video_server PRIVATE visionlab_pose visionlab_hand)
    message(STATUS "mcp_video_server enabled")
else()
    message(WARNING "nlohmann/json not found — mcp_video_server skipped")
endif()

# ---- VisionLab macOS application ----
if(APPLE)
    enable_language(OBJCXX)
    add_executable(VisionLab MACOSX_BUNDLE apps/visionlab/main.cpp)
    set_target_properties(VisionLab PROPERTIES
        MACOSX_BUNDLE TRUE
        MACOSX_BUNDLE_INFO_PLIST ${CMAKE_CURRENT_SOURCE_DIR}/macos/Info.plist.in
        MACOSX_BUNDLE_BUNDLE_NAME "VisionLab"
        MACOSX_BUNDLE_GUI_IDENTIFIER "com.visionlab.cpp"
        MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION}
        MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION}
        OUTPUT_NAME "VisionLab"
    )
    visionlab_set_warnings(VisionLab)
    target_link_libraries(VisionLab PRIVATE
        visionlab_core visionlab_pose visionlab_hand visionlab_platform)
    add_custom_command(TARGET VisionLab POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory
            "$<TARGET_BUNDLE_CONTENT_DIR:VisionLab>/Resources/models/hand"
            "$<TARGET_BUNDLE_CONTENT_DIR:VisionLab>/Resources/bin"
            "$<TARGET_BUNDLE_CONTENT_DIR:VisionLab>/Resources/mcp_out"
            "$<TARGET_BUNDLE_CONTENT_DIR:VisionLab>/Resources/report_shots"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/models"
            "$<TARGET_BUNDLE_CONTENT_DIR:VisionLab>/Resources/models"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:report_pdf>"
            "$<TARGET_BUNDLE_CONTENT_DIR:VisionLab>/Resources/bin/report_pdf"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:mcp_video_server>"
            "$<TARGET_BUNDLE_CONTENT_DIR:VisionLab>/Resources/bin/mcp_video_server"
        COMMENT "Bundle models + tools into VisionLab.app"
    )
    # Ensure helpers built first
    add_dependencies(VisionLab report_pdf mcp_video_server)
    message(STATUS "VisionLab.app target enabled")
endif()

install(TARGETS pose_estimate pose_pipeline hand_webcam
    RUNTIME DESTINATION bin)
