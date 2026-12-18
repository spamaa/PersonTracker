# PersonTracker camera discovery interface CMAKE

add_library(PersonTracker.CameraDiscovery INTERFACE)

target_include_directories(PersonTracker.CameraDiscovery
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)