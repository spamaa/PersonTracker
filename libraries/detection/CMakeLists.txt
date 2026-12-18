
# PersonTracker detection library CMAKE

add_library(PersonTracker.Detection STATIC
    src/image_preprocessor.cpp
    src/dfine_detector.cpp
    src/dfine_output_decoder.cpp
)

target_include_directories(PersonTracker.Detection
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(PersonTracker.Detection
    PUBLIC
        PersonTracker.Common
        ${OpenCV_LIBS}
        onnxruntime::onnxruntime
)

if(BUILD_TESTING)
    add_subdirectory(tests)
    add_subdirectory(integration_tests)
endif()
