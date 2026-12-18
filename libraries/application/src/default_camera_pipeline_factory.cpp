#include "person_tracker/default_camera_pipeline_factory.h"

#include "person_tracker/byte_tracker.h"
#include "person_tracker/camera.h"
#include "person_tracker/dfine_detector.h"
#include "person_tracker/detection_view.h"

#include <memory>
#include <stdexcept>
#include <utility>

namespace PersonTracker
{
namespace
{

class DefaultCameraPipeline final : public ICameraPipeline
{
public:
    DefaultCameraPipeline(
        const CameraInfo& cameraInfo,
        const std::filesystem::path& modelPath
    )
        : camera_(cameraInfo.openCvIndex),
          detector_(modelPath, 0.40F)
    {
    }

    bool isOpened() const override
    {
        return camera_.isOpened();
    }

    bool read(cv::Mat& frame) override
    {
        return camera_.read(frame);
    }

    FrameProcessingResult process(
        const cv::Mat& frame
    ) override
    {
        const auto detections = detector_.detect(frame);
        const auto tracks = tracker_.update(detections);

        FrameProcessingResult result;
        result.image = view_.draw(frame, tracks);
        result.detectionCount = detections.size();

        for (const auto& track : tracks)
        {
            if (track.status == TrackStatus::Tracked)
            {
                ++result.activeTrackCount;
            }
            else if (track.status == TrackStatus::Lost)
            {
                ++result.lostTrackCount;
            }
        }

        return result;
    }

    void release() override
    {
        camera_.release();
    }

private:
    Camera camera_;
    DFineDetector detector_;
    ByteTracker tracker_;
    DetectionView view_;
};

} // namespace

std::unique_ptr<ICameraPipeline>
DefaultCameraPipelineFactory::create(
    const CameraInfo& cameraInfo,
    const std::filesystem::path& modelPath
)
{
    return std::make_unique<DefaultCameraPipeline>(
        cameraInfo,
        modelPath
    );
}

} // namespace PersonTracker