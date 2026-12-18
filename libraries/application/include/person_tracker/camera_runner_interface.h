#pragma once

#include "person_tracker/camera_info.h"

#include <filesystem>

namespace PersonTracker
{

class ICameraRunner
{
public:
    virtual ~ICameraRunner() = default;

    virtual void run(
        const CameraInfo& camera,
        const std::filesystem::path& modelPath
    ) = 0;
};

} // namespace PersonTracker