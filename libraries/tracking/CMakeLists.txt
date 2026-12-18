
# PersonTracker tracking library CMAKE

add_library(PersonTracker.Tracking STATIC
    src/kalman_filter.cpp
    src/linear_assignment.cpp
    src/iou_cost_matrix.cpp
    src/detection_matcher.cpp
    src/byte_tracker.cpp
)

target_include_directories(PersonTracker.Tracking
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(PersonTracker.Tracking
    PUBLIC
        PersonTracker.Common
        Eigen3::Eigen
        ${OpenCV_LIBS}
)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
