
#pragma once

#include "person_tracker/detection.h"

#include <cstddef>
#include <span>
#include <vector>

namespace PersonTracker
{

class DFineOutputDecoder
{
public:
    [[nodiscard]] static std::vector<Detection> decode(
        std::span<const float> logits,
        std::span<const float> predBoxes,
        std::size_t queryCount,
        const cv::Size& imageSize,
        float confidenceThreshold
    );

private:
    [[nodiscard]] static float sigmoid(float value) noexcept;
};

} // namespace PersonTracker
