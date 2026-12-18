
# PersonTracker main CMAKE
cmake_minimum_required(VERSION 3.25)

if(POLICY CMP0207)
    cmake_policy(SET CMP0207 NEW)
endif()

project(PersonTracker
    VERSION 0.1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(cmake/Dependencies.cmake)

find_package(OpenCV REQUIRED COMPONENTS
    core
    imgproc
    highgui
    videoio
)

find_package(Eigen3 CONFIG REQUIRED)

include(CTest)

if(BUILD_TESTING)
    find_package(GTest CONFIG REQUIRED)
endif()

set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION ".")

include(InstallRequiredSystemLibraries)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "Eigen3 found: ${Eigen3_FOUND}")

add_subdirectory(libraries/common)
add_subdirectory(libraries/tracking)
add_subdirectory(libraries/detection)
add_subdirectory(libraries/platform)

add_subdirectory(libraries/camera_discovery)

if(WIN32)
    add_subdirectory(libraries/camera_windows)
    set(PERSONTRACKER_CAMERA_TARGET PersonTracker.Camera.Windows)
else()
    add_subdirectory(libraries/camera_unsupported)
    set(PERSONTRACKER_CAMERA_TARGET PersonTracker.Camera.Unsupported)
endif()

add_subdirectory(libraries/application)

add_subdirectory(app)

# ---------------------------------------------------------------------------
# Distribution
# ---------------------------------------------------------------------------

set(PERSONTRACKER_DIST_DIR
    "${PROJECT_SOURCE_DIR}/dist"
)

install(TARGETS PersonTracker
    RUNTIME_DEPENDENCY_SET PersonTrackerRuntimeDependencies
    RUNTIME DESTINATION "."
)

install(RUNTIME_DEPENDENCY_SET PersonTrackerRuntimeDependencies
    DIRECTORIES
        "${OpenCV_DIR}/../../bin"
    PRE_EXCLUDE_REGEXES
        "api-ms-win-.*"
        "ext-ms-win-.*"
        "^onnxruntime\\.dll$"
    POST_EXCLUDE_REGEXES
        ".*/[Ww][Ii][Nn][Dd][Oo][Ww][Ss]/[Ss][Yy][Ss][Tt][Ee][Mm]32/.*"
        ".*/[Ww][Ii][Nn][Dd][Oo][Ww][Ss]/[Ss][Yy][Ss][Ww][Oo][Ww]64/.*"
    RUNTIME DESTINATION "."
)

# Install the exact ONNX Runtime DLL used by the application.
install(FILES
    "$<TARGET_FILE:onnxruntime::onnxruntime>"
    DESTINATION "."
)

# Install the D-FINE-S model.
install(FILES
    "${PROJECT_SOURCE_DIR}/models/candidates/dfine-s-person/model.onnx"
    DESTINATION "models/candidates/dfine-s-person"
)

add_custom_target(dist
    COMMAND ${CMAKE_COMMAND} -E rm -rf
        "${PERSONTRACKER_DIST_DIR}"

    COMMAND ${CMAKE_COMMAND} --install
        "${CMAKE_BINARY_DIR}"
        --config Release
        --prefix "${PERSONTRACKER_DIST_DIR}"

    DEPENDS PersonTracker

    COMMENT "Creating PersonTracker distribution (Release)"
    USES_TERMINAL
    VERBATIM
)

add_custom_target(dist-clean
    COMMAND ${CMAKE_COMMAND} -E rm -rf
        "${PERSONTRACKER_DIST_DIR}"

    COMMENT "Removing PersonTracker distribution"
    VERBATIM
)