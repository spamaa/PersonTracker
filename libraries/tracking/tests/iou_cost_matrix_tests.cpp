
#include <gtest/gtest.h>

#include "person_tracker/iou_cost_matrix.h"
#include "person_tracker/track.h"
#include "person_tracker/detection.h"

namespace PersonTracker
{

TEST(IoUCostMatrixTests, IdenticalBoxesHaveZeroCost)
{
    const std::vector<Track> tracks = {
        {1, {10.0F, 10.0F, 100.0F, 100.0F}, 0.9F}
    };

    const std::vector<Detection> detections = {
        {{10.0F, 10.0F, 100.0F, 100.0F}, 0.8F}
    };

    const IoUCostMatrix builder;
    const auto costs = builder.build(tracks, detections);

    ASSERT_EQ(costs.size(), 1U);
    ASSERT_EQ(costs[0].size(), 1U);
    EXPECT_FLOAT_EQ(costs[0][0], 0.0F);
}

TEST(IoUCostMatrixTests, NonOverlappingBoxesHaveMaximumCost)
{
    const std::vector<Track> tracks = {
        {1, {0.0F, 0.0F, 100.0F, 100.0F}, 0.9F}
    };

    const std::vector<Detection> detections = {
        {{200.0F, 200.0F, 100.0F, 100.0F}, 0.8F}
    };

    const IoUCostMatrix builder;
    const auto costs = builder.build(tracks, detections);

    ASSERT_EQ(costs.size(), 1U);
    ASSERT_EQ(costs[0].size(), 1U);
    EXPECT_FLOAT_EQ(costs[0][0], 1.0F);
}

TEST(IoUCostMatrixTests, PartiallyOverlappingBoxesHaveExpectedCost)
{
    const std::vector<Track> tracks = {
        {1, {0.0F, 0.0F, 100.0F, 100.0F}, 0.9F}
    };

    const std::vector<Detection> detections = {
        {{50.0F, 0.0F, 100.0F, 100.0F}, 0.8F}
    };

    const IoUCostMatrix builder;
    const auto costs = builder.build(tracks, detections);

    ASSERT_EQ(costs.size(), 1U);
    ASSERT_EQ(costs[0].size(), 1U);

    // IoU = 5000 / 15000 = 1/3
    EXPECT_NEAR(costs[0][0], 2.0F / 3.0F, 1.0e-6F);
}

TEST(IoUCostMatrixTests, HandlesEmptyTracks)
{
    const std::vector<Track> tracks;
    const std::vector<Detection> detections = {
        {{10.0F, 10.0F, 100.0F, 100.0F}, 0.8F}
    };

    const IoUCostMatrix builder;
    const auto costs = builder.build(tracks, detections);

    EXPECT_TRUE(costs.empty());
}

TEST(IoUCostMatrixTests, HandlesEmptyDetections)
{
    const std::vector<Track> tracks = {
        {1, {10.0F, 10.0F, 100.0F, 100.0F}, 0.9F}
    };

    const std::vector<Detection> detections;

    const IoUCostMatrix builder;
    const auto costs = builder.build(tracks, detections);

    ASSERT_EQ(costs.size(), 1U);
    EXPECT_TRUE(costs[0].empty());
}

} // namespace PersonTracker
