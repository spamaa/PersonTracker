# PersonTracker Windows camera integration tests CMAKE

add_executable(PersonTracker.Camera.Diagnostic
    camera_enumerator_diagnostic.cpp
)

target_link_libraries(PersonTracker.Camera.Diagnostic
    PRIVATE
        PersonTracker.Camera.Windows
        opencv_videoio
)

# Copy runtime DLL dependencies next to the diagnostic executable.
add_custom_command(TARGET PersonTracker.Camera.Diagnostic POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_RUNTIME_DLLS:PersonTracker.Camera.Diagnostic>
        "$<TARGET_FILE_DIR:PersonTracker.Camera.Diagnostic>"

    COMMAND_EXPAND_LISTS
    COMMENT "Copying runtime DLLs to camera diagnostic directory"
    VERBATIM
)

add_executable(PersonTracker.Camera.Integration.Tests
    camera_enumerator_integration_tests.cpp
)

target_link_libraries(PersonTracker.Camera.Integration.Tests
    PRIVATE
        GTest::gtest_main
)

add_dependencies(PersonTracker.Camera.Integration.Tests
    PersonTracker.Camera.Diagnostic
)

target_compile_definitions(PersonTracker.Camera.Integration.Tests
    PRIVATE
        PERSONTRACKER_CAMERA_DIAGNOSTIC_PATH="$<TARGET_FILE:PersonTracker.Camera.Diagnostic>"
)

include(GoogleTest)

gtest_discover_tests(PersonTracker.Camera.Integration.Tests
    PROPERTIES
        LABELS "integration"
)