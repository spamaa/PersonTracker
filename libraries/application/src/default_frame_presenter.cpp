#include "person_tracker/default_frame_presenter.h"

#include <opencv2/highgui.hpp>

namespace PersonTracker
{

void DefaultFramePresenter::show(
    const std::string& windowTitle,
    const cv::Mat& frame
)
{
    cv::imshow(windowTitle, frame);
}

int DefaultFramePresenter::waitKey(int delay)
{
    return cv::waitKey(delay);
}

void DefaultFramePresenter::destroyAllWindows()
{
    cv::destroyAllWindows();
}

} // namespace PersonTracker