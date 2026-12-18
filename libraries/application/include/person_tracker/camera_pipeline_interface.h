#pragma once

#include <opencv2/core/mat.hpp>

#include <cstddef>

namespace PersonTracker
{

struct FrameProcessingResult
{
    cv::Mat image;
    std::size_t detectionCount = 0U;
    std::size_t activeTrackCount = 0U;
    std::size_t lostTrackCount = 0U;
};

class ICameraPipeline
{
public:
    virtual ~ICameraPipeline() = default;

    virtual bool isOpened() const = 0;

    virtual bool read(cv::Mat& frame) = 0;

    virtual FrameProcessingResult process(
        const cv::Mat& frame
    ) = 0;

    virtual void release() = 0;
};

} // namespace PersonTracker