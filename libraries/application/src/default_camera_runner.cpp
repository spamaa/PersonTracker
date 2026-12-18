#include "person_tracker/default_camera_runner.h"

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace PersonTracker
{
namespace
{

class PipelineCleanup
{
public:
    PipelineCleanup(
        ICameraPipeline& pipeline,
        IFramePresenter& presenter
    )
        : pipeline_(pipeline),
          presenter_(presenter)
    {
    }

    ~PipelineCleanup()
    {
        try
        {
            pipeline_.release();
        }
        catch (...)
        {
        }

        try
        {
            presenter_.destroyAllWindows();
        }
        catch (...)
        {
        }
    }

    PipelineCleanup(const PipelineCleanup&) = delete;
    PipelineCleanup& operator=(const PipelineCleanup&) = delete;

private:
    ICameraPipeline& pipeline_;
    IFramePresenter& presenter_;
};

void drawStatistics(
    cv::Mat& display,
    double fps,
    double processingTimeMs,
    const FrameProcessingResult& result
)
{
    std::ostringstream fpsLabel;
    fpsLabel << "FPS: " << std::fixed
             << std::setprecision(1) << fps;

    std::ostringstream frameTimeLabel;
    frameTimeLabel << "Frame time: " << std::fixed
                   << std::setprecision(1)
                   << processingTimeMs << " ms";

    const std::string detectionsLabel =
        "Detections: " + std::to_string(result.detectionCount);

    const std::string activeTracksLabel =
        "Active tracks: " + std::to_string(result.activeTrackCount);

    const std::string lostTracksLabel =
        "Lost tracks: " + std::to_string(result.lostTrackCount);

    constexpr int font = cv::FONT_HERSHEY_SIMPLEX;
    constexpr double fontScale = 0.65;
    constexpr int thickness = 2;
    constexpr int lineSpacing = 30;

    const cv::Scalar textColor(0, 255, 255);

    cv::putText(
        display, fpsLabel.str(),
        cv::Point(20, 35), font, fontScale, textColor, thickness
    );

    cv::putText(
        display, frameTimeLabel.str(),
        cv::Point(20, 35 + lineSpacing),
        font, fontScale, textColor, thickness
    );

    cv::putText(
        display, detectionsLabel,
        cv::Point(20, 35 + 2 * lineSpacing),
        font, fontScale, textColor, thickness
    );

    cv::putText(
        display, activeTracksLabel,
        cv::Point(20, 35 + 3 * lineSpacing),
        font, fontScale, textColor, thickness
    );

    cv::putText(
        display, lostTracksLabel,
        cv::Point(20, 35 + 4 * lineSpacing),
        font, fontScale, textColor, thickness
    );
}

} // namespace

DefaultCameraRunner::DefaultCameraRunner(
    ICameraPipelineFactory& pipelineFactory,
    IFramePresenter& framePresenter
)
    : pipelineFactory_(pipelineFactory),
      framePresenter_(framePresenter)
{
}

void DefaultCameraRunner::run(
    const CameraInfo& cameraInfo,
    const std::filesystem::path& modelPath
)
{
    auto pipeline = pipelineFactory_.create(
        cameraInfo,
        modelPath
    );

    if (!pipeline)
    {
        throw std::runtime_error(
            "Camera pipeline factory returned null"
        );
    }

    if (!pipeline->isOpened())
    {
        throw std::runtime_error(
            "Cannot open camera: " + cameraInfo.name
        );
    }

    PipelineCleanup cleanup(*pipeline, framePresenter_);

    const std::string windowTitle =
        "PersonTracker - " + cameraInfo.name;

    using Clock = std::chrono::steady_clock;

    auto previousFrameTime = Clock::now();

    cv::Mat frame;

    while (pipeline->read(frame))
    {
        const auto currentTime = Clock::now();

        const double frameIntervalMs =
            std::chrono::duration<double, std::milli>(
                currentTime - previousFrameTime
            ).count();

        previousFrameTime = currentTime;

        const double fps =
            frameIntervalMs > 0.0
                ? 1000.0 / frameIntervalMs
                : 0.0;

        const auto processingStart = Clock::now();

        const auto result = pipeline->process(frame);

        const auto processingEnd = Clock::now();

        const double processingTimeMs =
            std::chrono::duration<double, std::milli>(
                processingEnd - processingStart
            ).count();

        cv::Mat display = result.image.clone();

        drawStatistics(
            display,
            fps,
            processingTimeMs,
            result
        );

        framePresenter_.show(windowTitle, display);

        if (framePresenter_.waitKey(1) == 27)
        {
            break;
        }
    }
}

} // namespace PersonTracker