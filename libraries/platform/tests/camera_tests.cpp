
#include "person_tracker/camera.h"

#include <gtest/gtest.h>

namespace PersonTracker {
namespace {

constexpr int INVALID_CAMERA_INDEX = 9999;

TEST(CameraTests, IsNotOpenedWhenDeviceDoesNotExist)
{
    Camera camera(INVALID_CAMERA_INDEX);

    EXPECT_FALSE(camera.isOpened());
}

TEST(CameraTests, ReadReturnsFalseWhenCameraIsNotOpened)
{
    Camera camera(INVALID_CAMERA_INDEX);

    cv::Mat frame;

    EXPECT_FALSE(camera.read(frame));
    EXPECT_TRUE(frame.empty());
}

TEST(CameraTests, ReleaseCanBeCalledMultipleTimes)
{
    Camera camera(INVALID_CAMERA_INDEX);

    EXPECT_NO_THROW(camera.release());
    EXPECT_NO_THROW(camera.release());

    EXPECT_FALSE(camera.isOpened());
}

TEST(CameraTests, ReadReturnsFalseAfterRelease)
{
    Camera camera(INVALID_CAMERA_INDEX);

    camera.release();

    cv::Mat frame;

    EXPECT_FALSE(camera.read(frame));
    EXPECT_TRUE(frame.empty());
}

} // namespace
} // namespace PersonTracker
