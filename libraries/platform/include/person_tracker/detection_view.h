
#pragma once

#include "person_tracker/track.h"

#include <opencv2/core.hpp>

#include <vector>

namespace PersonTracker
{

class DetectionView
{
public:
    [[nodiscard]] cv::Mat draw(
        const cv::Mat& image,
        const std::vector<Track>& tracks) const;
};

} // namespace PersonTracker
