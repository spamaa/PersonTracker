#pragma once

#include <opencv2/core.hpp>

#include <opencv2/videoio.hpp>

namespace PersonTracker
{

class Camera
{
public:
    explicit Camera(int deviceIndex = 0);

    [[nodiscard]] bool isOpened() const noexcept;

    [[nodiscard]] bool read(cv::Mat& frame);

    void release() noexcept;

private:
    cv::VideoCapture m_capture;
};

} // namespace PersonTracker