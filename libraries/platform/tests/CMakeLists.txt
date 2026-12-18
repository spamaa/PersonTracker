
# PersonTracker platform tests CMAKE

add_executable(PersonTracker.Platform.Tests
    camera_tests.cpp
    detection_view_tests.cpp
    executable_path_tests.cpp
)

target_link_libraries(PersonTracker.Platform.Tests
    PRIVATE
        PersonTracker.Platform
        GTest::gtest_main
)

include(GoogleTest)

gtest_discover_tests(PersonTracker.Platform.Tests
    PROPERTIES
        LABELS "unit"
)