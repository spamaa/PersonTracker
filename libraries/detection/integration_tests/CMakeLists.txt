# PersonTracker detection integration tests CMAKE

add_executable(PersonTracker.Detection.DFine.Integration.Tests
    dfine_detector_integration_tests.cpp
)

target_link_libraries(PersonTracker.Detection.DFine.Integration.Tests
    PRIVATE
        PersonTracker.Detection
        GTest::gtest_main
)

file(TO_CMAKE_PATH
    "${CMAKE_SOURCE_DIR}/models/candidates/dfine-s-person/model.onnx"
    PERSONTRACKER_DFINE_TEST_MODEL_PATH
)

target_compile_definitions(PersonTracker.Detection.DFine.Integration.Tests
    PRIVATE
        PERSONTRACKER_DFINE_TEST_MODEL_PATH="${PERSONTRACKER_DFINE_TEST_MODEL_PATH}"
)

add_custom_command(TARGET PersonTracker.Detection.DFine.Integration.Tests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:onnxruntime::onnxruntime>"
        "$<TARGET_FILE_DIR:PersonTracker.Detection.DFine.Integration.Tests>"
    COMMENT "Copying ONNX Runtime DLL to D-FINE integration tests directory"
)

include(GoogleTest)

gtest_discover_tests(PersonTracker.Detection.DFine.Integration.Tests
    PROPERTIES
        LABELS "integration"
)