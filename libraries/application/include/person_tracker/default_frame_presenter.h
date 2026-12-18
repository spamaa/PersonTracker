#pragma once

#include "person_tracker/frame_presenter_interface.h"

namespace PersonTracker
{

class DefaultFramePresenter final : public IFramePresenter
{
public:
    void show(
        const std::string& windowTitle,
        const cv::Mat& frame
    ) override;

    int waitKey(int delay) override;

    void destroyAllWindows() override;
};

} // namespace PersonTracker