
# PersonTracker detection tests CMAKE

add_executable(PersonTracker.Detection.Tests
    image_preprocessor_tests.cpp
    dfine_output_decoder_tests.cpp
)

target_link_libraries(PersonTracker.Detection.Tests
    PRIVATE
        PersonTracker.Detection
        GTest::gtest_main
)

include(GoogleTest)

gtest_discover_tests(PersonTracker.Detection.Tests
    PROPERTIES
        LABELS "unit"
)
