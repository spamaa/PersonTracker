
# PersonTracker platform library CMAKE

add_library(PersonTracker.Platform STATIC
    src/camera.cpp
    src/detection_view.cpp
    src/executable_path.cpp
)

target_include_directories(PersonTracker.Platform
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(PersonTracker.Platform
    PUBLIC
        PersonTracker.Common
        PersonTracker.Tracking
        ${OpenCV_LIBS}
)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
