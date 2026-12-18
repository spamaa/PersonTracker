
#pragma once

#include <opencv2/core.hpp>

namespace PersonTracker
{

enum class TrackStatus
{
    Tracked,
    Lost
};

struct Track
{
    int id = 0;
    cv::Rect2f box;
    float confidence = 0.0F;

    int age = 0;
    int timeSinceUpdate = 0;
    int hits = 0;

    bool isActivated = false;
    TrackStatus status = TrackStatus::Tracked;
};

} // namespace PersonTracker
