
#include "person_tracker/dfine_output_decoder.h"

#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace PersonTracker
{

float DFineOutputDecoder::sigmoid(float value) noexcept
{
    value = std::clamp(value, -80.0F, 80.0F);

    return 1.0F / (1.0F + std::exp(-value));
}

std::vector<Detection> DFineOutputDecoder::decode(
    std::span<const float> logits,
    std::span<const float> predBoxes,
    std::size_t queryCount,
    const cv::Size& imageSize,
    float confidenceThreshold)
{
    if (imageSize.width <= 0 || imageSize.height <= 0)
    {
        throw std::invalid_argument(
            "DFINE decoder received invalid image size");
    }

    if (confidenceThreshold < 0.0F ||
        confidenceThreshold > 1.0F)
    {
        throw std::invalid_argument(
            "Confidence threshold must be between 0 and 1");
    }

    if (logits.size() != queryCount ||
        predBoxes.size() != queryCount * 4U)
    {
        throw std::invalid_argument(
            "Unexpected D-FINE output data size");
    }

    std::vector<Detection> detections;
    detections.reserve(queryCount);

    for (std::size_t index = 0; index < queryCount; ++index)
    {
        const float confidence = sigmoid(logits[index]);

        if (confidence < confidenceThreshold)
        {
            continue;
        }

        const std::size_t boxOffset = index * 4U;

        const float cx = predBoxes[boxOffset];
        const float cy = predBoxes[boxOffset + 1U];
        const float width = predBoxes[boxOffset + 2U];
        const float height = predBoxes[boxOffset + 3U];

        float x1 = (cx - width / 2.0F) *
                   static_cast<float>(imageSize.width);

        float y1 = (cy - height / 2.0F) *
                   static_cast<float>(imageSize.height);

        float x2 = (cx + width / 2.0F) *
                   static_cast<float>(imageSize.width);

        float y2 = (cy + height / 2.0F) *
                   static_cast<float>(imageSize.height);

        x1 = std::clamp(
            x1, 0.0F, static_cast<float>(imageSize.width));

        y1 = std::clamp(
            y1, 0.0F, static_cast<float>(imageSize.height));

        x2 = std::clamp(
            x2, 0.0F, static_cast<float>(imageSize.width));

        y2 = std::clamp(
            y2, 0.0F, static_cast<float>(imageSize.height));

        if (x2 <= x1 || y2 <= y1)
        {
            continue;
        }

        detections.push_back({
            cv::Rect2f(
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ),
            confidence
        });
    }

    // D-FINE is query-based. No NMS is applied.
    return detections;
}

} // namespace PersonTracker
