#pragma once

#include "person_tracker/camera_pipeline_factory_interface.h"

namespace PersonTracker
{

class DefaultCameraPipelineFactory final
    : public ICameraPipelineFactory
{
public:
    std::unique_ptr<ICameraPipeline> create(
        const CameraInfo& cameraInfo,
        const std::filesystem::path& modelPath
    ) override;
};

} // namespace PersonTracker