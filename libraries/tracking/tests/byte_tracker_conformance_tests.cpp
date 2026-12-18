
#include "person_tracker/byte_tracker.h"
#include "person_tracker/track.h"

#include <gtest/gtest.h>

#include <vector>

namespace PersonTracker {
namespace {

Detection makeDetection(
    float x,
    float y,
    float width,
    float height,
    float confidence)
{
    return Detection{
        cv::Rect2f{x, y, width, height},
        confidence
    };
}

TEST(ByteTrackerConformanceTests, ConfidenceAtHighThresholdIsRejected)
{
    ByteTracker tracker;

    const auto firstFrame = tracker.update({
        makeDetection(100.0F, 100.0F, 100.0F, 200.0F, 0.9F)
    });

    ASSERT_EQ(firstFrame.size(), 1U);
    ASSERT_EQ(firstFrame.front().status, TrackStatus::Tracked);

    const auto secondFrame = tracker.update({
        makeDetection(100.0F, 100.0F, 100.0F, 200.0F, 0.5F)
    });

    ASSERT_EQ(secondFrame.size(), 1U);

    // Original ByteTrack uses score > 0.5 for high-confidence
    // detections and does not include 0.5 in the low-confidence range.
    EXPECT_EQ(secondFrame.front().status, TrackStatus::Lost);
}

TEST(ByteTrackerConformanceTests, ConfidenceAtLowThresholdIsRejected)
{
    ByteTracker tracker;

    const auto firstFrame = tracker.update({
        makeDetection(100.0F, 100.0F, 100.0F, 200.0F, 0.9F)
    });

    ASSERT_EQ(firstFrame.size(), 1U);
    ASSERT_EQ(firstFrame.front().status, TrackStatus::Tracked);

    const auto secondFrame = tracker.update({
        makeDetection(100.0F, 100.0F, 100.0F, 200.0F, 0.1F)
    });

    ASSERT_EQ(secondFrame.size(), 1U);

    // Original ByteTrack uses score > 0.1 for low-confidence
    // detections. The exact boundary is excluded.
    EXPECT_EQ(secondFrame.front().status, TrackStatus::Lost);
}

TEST(ByteTrackerConformanceTests, UnconfirmedAssociationUsesScoreFusion)
{
    ByteTracker tracker;

    // First frame: no detections.
	static_cast<void>(tracker.update({}));

    // Second frame: create an unconfirmed track.
    const auto secondFrame = tracker.update({
        makeDetection(100.0F, 100.0F, 100.0F, 200.0F, 0.9F)
    });

    EXPECT_TRUE(secondFrame.empty());

    // Third frame:
    // IoU is approximately 0.4.
    // Plain IoU cost is approximately 0.6 and passes threshold 0.7.
    // Fused cost is 1 - IoU * 0.51, approximately 0.796,
    // and therefore exceeds threshold 0.7.
    //
    // Original ByteTrack uses score fusion in this association stage.
    const auto thirdFrame = tracker.update({
        makeDetection(142.8F, 100.0F, 100.0F, 200.0F, 0.51F)
    });

    // The unconfirmed track must not be confirmed by this detection.
    // The detection is also below the new-track threshold.
    EXPECT_TRUE(thirdFrame.empty());
}

TEST(ByteTrackerConformanceTests, DetectionAtNewTrackThresholdIsAccepted)
{
    ByteTracker tracker;

    const auto firstFrame = tracker.update({
        makeDetection(100.0F, 100.0F, 100.0F, 200.0F, 0.6F)
    });

    ASSERT_EQ(firstFrame.size(), 1U);
    EXPECT_EQ(firstFrame.front().status, TrackStatus::Tracked);
}

} // namespace
} // namespace PersonTracker
