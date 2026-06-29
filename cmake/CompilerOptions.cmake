function(visionlab_set_warnings target)
    target_compile_features(${target} PUBLIC cxx_std_17)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(APPLE)
        set_target_properties(${target} PROPERTIES
            BUILD_RPATH "/opt/homebrew/lib;/usr/local/lib"
            INSTALL_RPATH "@executable_path/../Frameworks;/opt/homebrew/lib;/usr/local/lib")
    endif()
endfunction()

# Release optimisations
if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    add_compile_options(-O3 -DNDEBUG)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang|GNU")
        include(CheckIPOSupported)
        check_ipo_supported(RESULT ipo_ok OUTPUT ipo_err)
        if(ipo_ok)
            set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
            message(STATUS "LTO/IPO enabled")
        endif()
    endif()
endif()
