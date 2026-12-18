
#include "person_tracker/image_preprocessor.h"

#include <gtest/gtest.h>

#include <opencv2/core.hpp>

#include <cmath>
#include <stdexcept>

namespace PersonTracker {
namespace {

constexpr int INPUT_SIZE = 8;

TEST(ImagePreprocessorTests, ConstructorRejectsZeroInputSize)
{
    EXPECT_THROW(
        ImagePreprocessor(0),
        std::invalid_argument
    );
}

TEST(ImagePreprocessorTests, ConstructorRejectsNegativeInputSize)
{
    EXPECT_THROW(
        ImagePreprocessor(-1),
        std::invalid_argument
    );
}

TEST(ImagePreprocessorTests, EmptyImageIsRejected)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image;

    EXPECT_THROW(
        static_cast<void>(preprocessor.process(image)),
        std::invalid_argument
    );
}

TEST(ImagePreprocessorTests, ImageWithOneChannelIsRejected)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image(
        4,
        4,
        CV_8UC1,
        cv::Scalar(100)
    );

    EXPECT_THROW(
        static_cast<void>(preprocessor.process(image)),
        std::invalid_argument
    );
}

TEST(ImagePreprocessorTests, ImageWithFourChannelsIsRejected)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image(
        4,
        4,
        CV_8UC4,
        cv::Scalar(10, 20, 30, 40)
    );

    EXPECT_THROW(
        static_cast<void>(preprocessor.process(image)),
        std::invalid_argument
    );
}

TEST(ImagePreprocessorTests, SquareImageProducesExpectedTensorSize)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image(
        4,
        4,
        CV_8UC3,
        cv::Scalar(10, 20, 30)
    );

    const auto result = preprocessor.process(image);

    EXPECT_EQ(result.data.size(), 3U * INPUT_SIZE * INPUT_SIZE);

    EXPECT_DOUBLE_EQ(result.scale, 2.0);
    EXPECT_EQ(result.padX, 0);
    EXPECT_EQ(result.padY, 0);

    EXPECT_EQ(result.originalWidth, 4);
    EXPECT_EQ(result.originalHeight, 4);
}

TEST(ImagePreprocessorTests, PreservesImageAspectRatio)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image(
        4,
        8,
        CV_8UC3,
        cv::Scalar(10, 20, 30)
    );

    const auto result = preprocessor.process(image);

    EXPECT_DOUBLE_EQ(result.scale, 1.0);

    EXPECT_EQ(result.padX, 0);
    EXPECT_EQ(result.padY, 2);

    EXPECT_EQ(result.originalWidth, 8);
    EXPECT_EQ(result.originalHeight, 4);
}

TEST(ImagePreprocessorTests, StoresCorrectPaddingForOddDifference)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image(
        3,
        5,
        CV_8UC3,
        cv::Scalar(10, 20, 30)
    );

    const auto result = preprocessor.process(image);

    EXPECT_DOUBLE_EQ(result.scale, 1.6);

    EXPECT_EQ(result.padX, 0);
    EXPECT_EQ(result.padY, 1);

    EXPECT_EQ(result.originalWidth, 5);
    EXPECT_EQ(result.originalHeight, 3);
}

TEST(ImagePreprocessorTests, ConvertsBgrToRgb)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image(
        4,
        4,
        CV_8UC3,
        cv::Scalar(10, 20, 30)
    );

    const auto result = preprocessor.process(image);

    constexpr std::size_t channelSize =
        INPUT_SIZE * INPUT_SIZE;

    EXPECT_NEAR(
        result.data[0],
        30.0F / 255.0F,
        1e-6F
    );

    EXPECT_NEAR(
        result.data[channelSize],
        20.0F / 255.0F,
        1e-6F
    );

    EXPECT_NEAR(
        result.data[2U * channelSize],
        10.0F / 255.0F,
        1e-6F
    );
}

TEST(ImagePreprocessorTests, NormalizesValuesToZeroOneRange)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image(
        4,
        4,
        CV_8UC3,
        cv::Scalar(255, 128, 0)
    );

    const auto result = preprocessor.process(image);

    for (const float value : result.data)
    {
        EXPECT_GE(value, 0.0F);
        EXPECT_LE(value, 1.0F);
    }
}

TEST(ImagePreprocessorTests, PaddingUsesExpectedConstantValue)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image(
        4,
        8,
        CV_8UC3,
        cv::Scalar(0, 0, 0)
    );

    const auto result = preprocessor.process(image);

    constexpr std::size_t channelSize =
        INPUT_SIZE * INPUT_SIZE;

    const std::size_t paddingPixel =
        0U * INPUT_SIZE + 0U;

    const float expectedPadding =
        114.0F / 255.0F;

    EXPECT_NEAR(
        result.data[paddingPixel],
        expectedPadding,
        1e-6F
    );

    EXPECT_NEAR(
        result.data[channelSize + paddingPixel],
        expectedPadding,
        1e-6F
    );

    EXPECT_NEAR(
        result.data[2U * channelSize + paddingPixel],
        expectedPadding,
        1e-6F
    );
}

TEST(ImagePreprocessorTests, DoesNotModifyInputImage)
{
    ImagePreprocessor preprocessor(INPUT_SIZE);

    const cv::Mat image(
        4,
        4,
        CV_8UC3,
        cv::Scalar(10, 20, 30)
    );

    const cv::Mat original = image.clone();

    static_cast<void>(preprocessor.process(image));

    EXPECT_EQ(
        cv::norm(image, original, cv::NORM_INF),
        0.0
    );
}

} // namespace
} // namespace PersonTracker
