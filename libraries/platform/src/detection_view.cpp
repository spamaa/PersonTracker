
#include "person_tracker/detection_view.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace PersonTracker
{

cv::Mat DetectionView::draw(
    const cv::Mat& image,
    const std::vector<Track>& tracks) const
{
    if (image.empty())
    {
        return {};
    }

    cv::Mat output = image.clone();

    for (const auto& track : tracks)
    {
        const auto& box = track.box;

        const cv::Point topLeft(
            static_cast<int>(box.x),
            static_cast<int>(box.y)
        );

        const cv::Point bottomRight(
            static_cast<int>(box.x + box.width),
            static_cast<int>(box.y + box.height)
        );

        const bool isLost = (track.status == TrackStatus::Lost);

        const cv::Scalar color = isLost
            ? cv::Scalar(0, 0, 255)
            : cv::Scalar(0, 255, 0);

        cv::rectangle(
            output,
            topLeft,
            bottomRight,
            color,
            3
        );

        std::ostringstream label;
        label << "ID: " << track.id;

        if (isLost)
        {
            label << " | LOST";
        }
        else
        {
            label << " | "
                  << std::fixed << std::setprecision(2)
                  << track.confidence;
        }

        cv::putText(
            output,
            label.str(),
            cv::Point(topLeft.x, std::max(20, topLeft.y - 10)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        );
    }

    return output;
}

} // namespace PersonTracker
