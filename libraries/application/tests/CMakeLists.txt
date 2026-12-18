
# PersonTracker application tests CMAKE

set(GTEST_STATIC_MD_ROOT
    "${DEPENDENCIES_ROOT}/vcpkg-installed-static-md/x64-windows-static-md"
)

if(NOT EXISTS "${GTEST_STATIC_MD_ROOT}/include/gtest/gtest.h")
    message(FATAL_ERROR
        "Static GTest installation not found: ${GTEST_STATIC_MD_ROOT}"
    )
endif()

add_library(PersonTracker.GMockMain STATIC IMPORTED GLOBAL)

set_target_properties(PersonTracker.GMockMain PROPERTIES
    IMPORTED_CONFIGURATIONS "DEBUG;RELEASE"

    IMPORTED_LOCATION_DEBUG
        "${GTEST_STATIC_MD_ROOT}/debug/lib/manual-link/gmock_main.lib"

    IMPORTED_LOCATION_RELEASE
        "${GTEST_STATIC_MD_ROOT}/lib/manual-link/gmock_main.lib"

    INTERFACE_INCLUDE_DIRECTORIES
        "${GTEST_STATIC_MD_ROOT}/include"
)

add_executable(PersonTracker.Application.Tests
    application_tests.cpp
    default_camera_runner_tests.cpp
)

target_link_libraries(PersonTracker.Application.Tests
    PRIVATE
        PersonTracker.Application
        PersonTracker.GMockMain
)

include(GoogleTest)

gtest_discover_tests(PersonTracker.Application.Tests
    PROPERTIES
        LABELS "unit"
)
