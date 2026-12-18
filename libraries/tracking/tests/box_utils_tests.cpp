
#include <gtest/gtest.h>

#include "person_tracker/box_utils.h"

#include <limits>
#include <stdexcept>

namespace PersonTracker
{

TEST(BoxUtilsTests, ConvertsBoundingBoxToMeasurement)
{
    const cv::Rect2f box(100.0F, 50.0F, 80.0F, 160.0F);

    const auto measurement = toMeasurement(box);

    EXPECT_FLOAT_EQ(measurement(0), 140.0F);
    EXPECT_FLOAT_EQ(measurement(1), 130.0F);
    EXPECT_FLOAT_EQ(measurement(2), 0.5F);
    EXPECT_FLOAT_EQ(measurement(3), 160.0F);
}

TEST(BoxUtilsTests, ConvertsMeasurementToBoundingBox)
{
    BoxMeasurement measurement;
    measurement << 140.0F, 130.0F, 0.5F, 160.0F;

    const auto box = toBoundingBox(measurement);

    EXPECT_FLOAT_EQ(box.x, 100.0F);
    EXPECT_FLOAT_EQ(box.y, 50.0F);
    EXPECT_FLOAT_EQ(box.width, 80.0F);
    EXPECT_FLOAT_EQ(box.height, 160.0F);
}

TEST(BoxUtilsTests, BoundingBoxConversionRoundTrip)
{
    const cv::Rect2f original(123.5F, 78.25F, 95.0F, 210.0F);

    const auto measurement = toMeasurement(original);
    const auto restored = toBoundingBox(measurement);

    EXPECT_TRUE(cv::norm(original.tl() - restored.tl()) < 1.0e-4);
    EXPECT_NEAR(original.width, restored.width, 1.0e-4F);
    EXPECT_NEAR(original.height, restored.height, 1.0e-4F);
}

TEST(BoxUtilsTests, RejectsInvalidBoundingBox)
{
    const cv::Rect2f invalidBox(10.0F, 20.0F, 0.0F, 100.0F);

    EXPECT_THROW(
        static_cast<void>(toMeasurement(invalidBox)),
        std::invalid_argument
    );
}

TEST(BoxUtilsTests, RejectsNonFiniteBoundingBoxCoordinates)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();

    const cv::Rect2f invalidBox(nan, 20.0F, 80.0F, 160.0F);

    EXPECT_THROW(
        static_cast<void>(toMeasurement(invalidBox)),
        std::invalid_argument
    );
}

TEST(BoxUtilsTests, RejectsInfiniteBoundingBoxDimensions)
{
    const float infinity = std::numeric_limits<float>::infinity();

    const cv::Rect2f invalidBox(10.0F, 20.0F, 80.0F, infinity);

    EXPECT_THROW(
        static_cast<void>(toMeasurement(invalidBox)),
        std::invalid_argument
    );
}

TEST(BoxUtilsTests, RejectsNonFiniteMeasurement)
{
    BoxMeasurement measurement;
    measurement << 100.0F,
                   100.0F,
                   std::numeric_limits<float>::quiet_NaN(),
                   100.0F;

    EXPECT_THROW(
        static_cast<void>(toBoundingBox(measurement)),
        std::invalid_argument
    );
}

TEST(BoxUtilsTests, RejectsInfiniteMeasurement)
{
    BoxMeasurement measurement;
    measurement << 100.0F,
                   100.0F,
                   0.5F,
                   std::numeric_limits<float>::infinity();

    EXPECT_THROW(
        static_cast<void>(toBoundingBox(measurement)),
        std::invalid_argument
    );
}

TEST(BoxUtilsTests, RejectsWidthOverflowDuringConversion)
{
    BoxMeasurement measurement;
    measurement << 100.0F,
                   100.0F,
                   std::numeric_limits<float>::max(),
                   2.0F;

    EXPECT_THROW(
        static_cast<void>(toBoundingBox(measurement)),
        std::invalid_argument
    );
}

TEST(BoxUtilsTests, IoUOfIdenticalBoxesIsOne)
{
    const cv::Rect2f a(10.0F, 20.0F, 100.0F, 100.0F);

    EXPECT_FLOAT_EQ(intersectionOverUnion(a, a), 1.0F);
}

TEST(BoxUtilsTests, IoUOfNonOverlappingBoxesIsZero)
{
    const cv::Rect2f a(0.0F, 0.0F, 100.0F, 100.0F);
    const cv::Rect2f b(200.0F, 200.0F, 100.0F, 100.0F);

    EXPECT_FLOAT_EQ(intersectionOverUnion(a, b), 0.0F);
}

TEST(BoxUtilsTests, IoUOfPartiallyOverlappingBoxesIsCorrect)
{
    const cv::Rect2f a(0.0F, 0.0F, 100.0F, 100.0F);
    const cv::Rect2f b(50.0F, 50.0F, 100.0F, 100.0F);

    EXPECT_NEAR(intersectionOverUnion(a, b), 1.0F / 7.0F, 1.0e-6F);
}

TEST(BoxUtilsTests, IoURejectsInvalidBoundingBox)
{
    const cv::Rect2f a(0.0F, 0.0F, 0.0F, 100.0F);
    const cv::Rect2f b(0.0F, 0.0F, 100.0F, 100.0F);

    EXPECT_THROW(
        static_cast<void>(intersectionOverUnion(a, b)),
        std::invalid_argument
    );
}

TEST(BoxUtilsTests, IoURejectsNonFiniteCoordinates)
{
    const cv::Rect2f a(
        std::numeric_limits<float>::quiet_NaN(),
        20.0F,
        100.0F,
        100.0F
    );

    const cv::Rect2f b(0.0F, 0.0F, 100.0F, 100.0F);

    EXPECT_THROW(
        static_cast<void>(intersectionOverUnion(a, b)),
        std::invalid_argument
    );
}

TEST(BoxUtilsTests, IoURejectsInfiniteDimensions)
{
    const cv::Rect2f a(
        0.0F,
        0.0F,
        100.0F,
        std::numeric_limits<float>::infinity()
    );

    const cv::Rect2f b(0.0F, 0.0F, 100.0F, 100.0F);

    EXPECT_THROW(
        static_cast<void>(intersectionOverUnion(a, b)),
        std::invalid_argument
    );
}

} // namespace PersonTracker
