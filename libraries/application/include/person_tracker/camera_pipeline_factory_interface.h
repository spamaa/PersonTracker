#pragma once

#include "person_tracker/camera_info.h"
#include "person_tracker/camera_pipeline_interface.h"

#include <filesystem>
#include <memory>

namespace PersonTracker
{

class ICameraPipelineFactory
{
public:
    virtual ~ICameraPipelineFactory() = default;

    virtual std::unique_ptr<ICameraPipeline> create(
        const CameraInfo& cameraInfo,
        const std::filesystem::path& modelPath
    ) = 0;
};

} // namespace PersonTracker