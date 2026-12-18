
# PersonTracker tracking tests CMAKE

add_executable(PersonTracker.Tracking.Tests
    kalman_filter_tests.cpp
    box_utils_tests.cpp
    linear_assignment_tests.cpp
    linear_assignment_oracle_tests.cpp
    iou_cost_matrix_tests.cpp
    detection_matcher_tests.cpp
    byte_tracker_tests.cpp
    byte_tracker_conformance_tests.cpp
)

target_link_libraries(PersonTracker.Tracking.Tests
    PRIVATE
        PersonTracker.Tracking
        GTest::gtest_main
)

include(GoogleTest)

gtest_discover_tests(PersonTracker.Tracking.Tests
    PROPERTIES
        LABELS "unit"
)
