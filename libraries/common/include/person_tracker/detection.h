#pragma once

#include <opencv2/core.hpp>

namespace PersonTracker
{

struct Detection
{
    cv::Rect2f box;
    float confidence = 0.0F;
};

} // namespace PersonTracker