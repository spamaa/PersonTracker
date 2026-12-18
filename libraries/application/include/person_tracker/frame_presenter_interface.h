#pragma once

#include <opencv2/core/mat.hpp>

#include <string>

namespace PersonTracker
{

class IFramePresenter
{
public:
    virtual ~IFramePresenter() = default;

    virtual void show(
        const std::string& windowTitle,
        const cv::Mat& frame
    ) = 0;

    virtual int waitKey(int delay) = 0;

    virtual void destroyAllWindows() = 0;
};

} // namespace PersonTracker