#include "person_tracker/camera.h"

namespace PersonTracker
{

Camera::Camera(int deviceIndex)
{
    m_capture.open(deviceIndex);
}

bool Camera::isOpened() const noexcept
{
    return m_capture.isOpened();
}

bool Camera::read(cv::Mat& frame)
{
    if (!m_capture.isOpened())
        return false;

    return m_capture.read(frame) && !frame.empty();
}

void Camera::release() noexcept
{
    m_capture.release();
}

} // namespace PersonTracker