# PersonTracker common library CMAKE
add_library(PersonTracker.Common INTERFACE)

target_include_directories(PersonTracker.Common
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
