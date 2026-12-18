# PersonTracker Windows camera implementation CMAKE

add_library(PersonTracker.Camera.Windows STATIC
    src/windows_camera_enumerator.cpp
)

target_include_directories(PersonTracker.Camera.Windows
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(PersonTracker.Camera.Windows
    PUBLIC
        PersonTracker.CameraDiscovery
    PRIVATE
        opencv_videoio
        ole32
        oleaut32
        strmiids
)

if(BUILD_TESTING)
    add_subdirectory(integration_tests)
endif()