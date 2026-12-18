#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace PersonTracker
{

struct PreprocessedImage
{
    std::vector<float> data;

    double scale = 1.0;
    int padX = 0;
    int padY = 0;

    int originalWidth = 0;
    int originalHeight = 0;
};

class ImagePreprocessor
{
public:
    explicit ImagePreprocessor(int inputSize = 640);

    [[nodiscard]] PreprocessedImage process(
        const cv::Mat& image) const;

private:
    int m_inputSize;
};

} // namespace PersonTracker