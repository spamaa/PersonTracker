# PersonTracker application CMAKE

add_executable(PersonTracker
    src/main.cpp
)

target_link_libraries(PersonTracker
    PRIVATE
        PersonTracker.Application
        ${PERSONTRACKER_CAMERA_TARGET}
)

# Copy ONNX Runtime DLL next to the application executable.
add_custom_command(TARGET PersonTracker POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:onnxruntime::onnxruntime>"
        "$<TARGET_FILE_DIR:PersonTracker>"

    COMMENT "Copying ONNX Runtime DLL"
    VERBATIM
)