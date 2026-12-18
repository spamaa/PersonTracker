
#pragma once

#include <opencv2/core.hpp>
#include <Eigen/Core>

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace PersonTracker
{

using BoxMeasurement = Eigen::Matrix<float, 4, 1>;

[[nodiscard]] inline BoxMeasurement toMeasurement(
    const cv::Rect2f& box)
{
    if (!std::isfinite(box.x) ||
        !std::isfinite(box.y) ||
        !std::isfinite(box.width) ||
        !std::isfinite(box.height) ||
        box.width <= 0.0F ||
        box.height <= 0.0F)
    {
        throw std::invalid_argument(
            "Invalid bounding box"
        );
    }

    BoxMeasurement measurement;

    measurement <<
        box.x + box.width / 2.0F,
        box.y + box.height / 2.0F,
        box.width / box.height,
        box.height;

    if (!measurement.allFinite())
    {
        throw std::invalid_argument(
            "Bounding box conversion produced non-finite measurement"
        );
    }

    return measurement;
}

[[nodiscard]] inline cv::Rect2f toBoundingBox(
    const BoxMeasurement& measurement)
{
    if (!measurement.allFinite())
    {
        throw std::invalid_argument(
            "Kalman measurement contains non-finite values"
        );
    }

    const float centerX = measurement(0);
    const float centerY = measurement(1);
    const float aspectRatio = measurement(2);
    const float height = measurement(3);

    if (aspectRatio <= 0.0F || height <= 0.0F)
    {
        std::ostringstream message;

        message << "Invalid Kalman measurement: "
                << "aspectRatio=" << aspectRatio
                << ", height=" << height;

        throw std::invalid_argument(message.str());
    }

    const float width = aspectRatio * height;

    if (!std::isfinite(width) || width <= 0.0F)
    {
        throw std::invalid_argument(
            "Invalid bounding box width"
        );
    }

    const float x = centerX - width / 2.0F;
    const float y = centerY - height / 2.0F;

    if (!std::isfinite(x) || !std::isfinite(y))
    {
        throw std::invalid_argument(
            "Bounding box conversion produced non-finite coordinates"
        );
    }

    return {
        x,
        y,
        width,
        height
    };
}

[[nodiscard]] inline float intersectionOverUnion(
    const cv::Rect2f& a,
    const cv::Rect2f& b)
{
    if (!std::isfinite(a.x) ||
        !std::isfinite(a.y) ||
        !std::isfinite(a.width) ||
        !std::isfinite(a.height) ||
        !std::isfinite(b.x) ||
        !std::isfinite(b.y) ||
        !std::isfinite(b.width) ||
        !std::isfinite(b.height) ||
        a.width <= 0.0F ||
        a.height <= 0.0F ||
        b.width <= 0.0F ||
        b.height <= 0.0F)
    {
        throw std::invalid_argument(
            "Invalid bounding box"
        );
    }

    const float intersectionArea = (a & b).area();
    const float unionArea =
        a.area() + b.area() - intersectionArea;

    if (!std::isfinite(intersectionArea) ||
        !std::isfinite(unionArea))
    {
        throw std::invalid_argument(
            "Bounding box area calculation produced non-finite value"
        );
    }

    if (unionArea <= 0.0F)
    {
        return 0.0F;
    }

    const float iou = intersectionArea / unionArea;

    if (!std::isfinite(iou))
    {
        throw std::invalid_argument(
            "IoU calculation produced non-finite value"
        );
    }

    return iou;
}

} // namespace PersonTracker
