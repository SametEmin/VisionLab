set(PLATFORM_SRC src/session_capture.cpp)
if(APPLE)
    enable_language(OBJCXX)
    list(APPEND PLATFORM_SRC src/macos_dialogs.mm)
endif()

add_library(visionlab_platform STATIC ${PLATFORM_SRC})
target_include_directories(visionlab_platform PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(visionlab_platform PUBLIC ${OpenCV_LIBS})
if(APPLE)
    target_link_libraries(visionlab_platform PUBLIC
        "-framework Cocoa" "-framework AppKit" "-framework Foundation")
endif()
visionlab_set_warnings(visionlab_platform)
