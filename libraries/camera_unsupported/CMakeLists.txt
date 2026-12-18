# PersonTracker unsupported camera implementation CMAKE

add_library(PersonTracker.Camera.Unsupported STATIC
    src/unsupported_camera_enumerator.cpp
)

target_include_directories(PersonTracker.Camera.Unsupported
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(PersonTracker.Camera.Unsupported
    PUBLIC
        PersonTracker.CameraDiscovery
)