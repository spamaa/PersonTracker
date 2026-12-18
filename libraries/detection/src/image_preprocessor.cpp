
#include "person_tracker/image_preprocessor.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace PersonTracker
{

ImagePreprocessor::ImagePreprocessor(int inputSize)
    : m_inputSize(inputSize)
{
    if (m_inputSize <= 0)
    {
        throw std::invalid_argument("Input size must be positive");
    }
}

PreprocessedImage ImagePreprocessor::process(const cv::Mat& image) const
{
    if (image.empty())
    {
        throw std::invalid_argument("Input image is empty");
    }

    if (image.channels() != 3)
    {
        throw std::invalid_argument("Input image must have 3 channels");
    }

    const int originalWidth = image.cols;
    const int originalHeight = image.rows;

    const double scale = std::min(
        static_cast<double>(m_inputSize) / originalWidth,
        static_cast<double>(m_inputSize) / originalHeight
    );

    const int resizedWidth = static_cast<int>(
        std::round(originalWidth * scale)
    );

    const int resizedHeight = static_cast<int>(
        std::round(originalHeight * scale)
    );

    // Resize

    cv::Mat resized;

    cv::resize(
        image,
        resized,
        cv::Size(resizedWidth, resizedHeight),
        0.0,
        0.0,
        cv::INTER_LINEAR
    );

    // Padding

    const int padX = m_inputSize - resizedWidth;
    const int padY = m_inputSize - resizedHeight;

    const int left = static_cast<int>(
        std::round(padX / 2.0 - 0.1)
    );

    const int right = static_cast<int>(
        std::round(padX / 2.0 + 0.1)
    );

    const int top = static_cast<int>(
        std::round(padY / 2.0 - 0.1)
    );

    const int bottom = static_cast<int>(
        std::round(padY / 2.0 + 0.1)
    );

    cv::Mat padded;

    cv::copyMakeBorder(
        resized,
        padded,
        top,
        bottom,
        left,
        right,
        cv::BORDER_CONSTANT,
        cv::Scalar(114, 114, 114)
    );

    // BGR -> RGB

    cv::Mat rgb;

    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

    // Convert to float and normalize

    cv::Mat floatImage;

    rgb.convertTo(floatImage, CV_32F, 1.0 / 255.0);

    // Split RGB channels

    std::vector<cv::Mat> channels;

    cv::split(floatImage, channels);

    // Prepare result

    PreprocessedImage result;

    result.scale = scale;
    result.padX = left;
    result.padY = top;
    result.originalWidth = originalWidth;
    result.originalHeight = originalHeight;

    // Copy RGB channels to CHW layout

    const std::size_t channelSize =
        static_cast<std::size_t>(m_inputSize) *
        static_cast<std::size_t>(m_inputSize);

    result.data.resize(3 * channelSize);

    for (std::size_t c = 0; c < 3; ++c)
    {
        std::memcpy(
            result.data.data() + c * channelSize,
            channels[c].ptr<float>(),
            channelSize * sizeof(float)
        );
    }

    return result;
}

} // namespace PersonTracker
