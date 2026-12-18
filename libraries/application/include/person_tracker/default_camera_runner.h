#pragma once

#include "person_tracker/camera_pipeline_factory_interface.h"
#include "person_tracker/camera_runner_interface.h"
#include "person_tracker/frame_presenter_interface.h"

namespace PersonTracker
{

class DefaultCameraRunner final : public ICameraRunner
{
public:
    DefaultCameraRunner(
        ICameraPipelineFactory& pipelineFactory,
        IFramePresenter& framePresenter
    );

    void run(
        const CameraInfo& camera,
        const std::filesystem::path& modelPath
    ) override;

private:
    ICameraPipelineFactory& pipelineFactory_;
    IFramePresenter& framePresenter_;
};

} // namespace PersonTracker