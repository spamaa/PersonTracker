
#include "person_tracker/detection_view.h"

#include <gtest/gtest.h>

#include <opencv2/core.hpp>

#include <vector>

namespace PersonTracker {
namespace {

cv::Mat createTestImage()
{
    return cv::Mat(
        100,
        120,
        CV_8UC3,
        cv::Scalar(10, 20, 30)
    );
}

TEST(DetectionViewTests, EmptyImageReturnsEmptyImage)
{
    DetectionView view;

    const cv::Mat image;

    const cv::Mat output = view.draw(image, {});

    EXPECT_TRUE(output.empty());
}

TEST(DetectionViewTests, ImageWithoutTracksIsCopied)
{
    DetectionView view;

    const cv::Mat image = createTestImage();

    const cv::Mat output = view.draw(image, {});

    ASSERT_FALSE(output.empty());

    EXPECT_EQ(output.size(), image.size());
    EXPECT_EQ(output.type(), image.type());

    EXPECT_EQ(cv::norm(image, output, cv::NORM_INF), 0.0);

    EXPECT_NE(output.data, image.data);
}

TEST(DetectionViewTests, DrawingDoesNotModifyInputImage)
{
    DetectionView view;

    const cv::Mat image = createTestImage();
    const cv::Mat original = image.clone();

    const std::vector<Track> tracks{
        {
            1,
            cv::Rect2f{20.0F, 30.0F, 40.0F, 50.0F},
            0.92F
        }
    };

    const cv::Mat output = view.draw(image, tracks);

    ASSERT_FALSE(output.empty());

    EXPECT_EQ(
        cv::norm(image, original, cv::NORM_INF),
        0.0
    );

    EXPECT_NE(output.data, image.data);
}

TEST(DetectionViewTests, TrackedTrackUsesGreenColor)
{
    DetectionView view;

    const cv::Mat image = createTestImage();

    const std::vector<Track> tracks{
        {
            1,
            cv::Rect2f{20.0F, 30.0F, 40.0F, 50.0F},
            0.92F
        }
    };

    const cv::Mat output = view.draw(image, tracks);

    ASSERT_FALSE(output.empty());

    const cv::Vec3b pixel = output.at<cv::Vec3b>(50, 20);

    EXPECT_EQ(pixel, cv::Vec3b(0, 255, 0));
}

TEST(DetectionViewTests, LostTrackUsesRedColor)
{
    DetectionView view;

    const cv::Mat image = createTestImage();

    Track track{
        1,
        cv::Rect2f{20.0F, 30.0F, 40.0F, 50.0F},
        0.92F
    };

    track.status = TrackStatus::Lost;

    const cv::Mat output = view.draw(image, {track});

    ASSERT_FALSE(output.empty());

    const cv::Vec3b pixel = output.at<cv::Vec3b>(50, 20);

    EXPECT_EQ(pixel, cv::Vec3b(0, 0, 255));
}

TEST(DetectionViewTests, MultipleTracksAreDrawn)
{
    DetectionView view;

    const cv::Mat image = createTestImage();

    Track tracked{
        1,
        cv::Rect2f{10.0F, 20.0F, 20.0F, 30.0F},
        0.95F
    };

    Track lost{
        2,
        cv::Rect2f{60.0F, 20.0F, 20.0F, 30.0F},
        0.80F
    };

    lost.status = TrackStatus::Lost;

    const std::vector<Track> tracks{
        tracked,
        lost
    };

    const cv::Mat output = view.draw(image, tracks);

    ASSERT_FALSE(output.empty());

    const cv::Vec3b trackedPixel =
        output.at<cv::Vec3b>(30, 10);

    const cv::Vec3b lostPixel =
        output.at<cv::Vec3b>(30, 60);

    EXPECT_EQ(
        trackedPixel,
        cv::Vec3b(0, 255, 0)
    );

    EXPECT_EQ(
        lostPixel,
        cv::Vec3b(0, 0, 255)
    );
}

} // namespace
} // namespace PersonTracker
