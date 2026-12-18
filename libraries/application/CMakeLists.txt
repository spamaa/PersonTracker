# PersonTracker application library CMAKE

add_library(PersonTracker.Application STATIC
    src/application.cpp
    src/default_camera_runner.cpp
    src/model_path_resolver.cpp
    src/default_camera_pipeline_factory.cpp
    src/default_frame_presenter.cpp
)

target_include_directories(PersonTracker.Application
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(PersonTracker.Application
    PUBLIC
        PersonTracker.CameraDiscovery
        opencv_core
    PRIVATE
        PersonTracker.Platform
        PersonTracker.Detection
        PersonTracker.Tracking
        opencv_highgui
        opencv_imgproc
)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()