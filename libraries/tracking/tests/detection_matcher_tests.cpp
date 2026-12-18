#include "person_tracker/detection_matcher.h"

#include <gtest/gtest.h>

namespace PersonTracker {

TEST(DetectionMatcherTests, MatchesIdenticalBoxes)
{
    const std::vector<Track> tracks{
        {1, cv::Rect2f{10.0F, 10.0F, 50.0F, 100.0F}, 0.9F}
    };

    const std::vector<Detection> detections{
        {cv::Rect2f{10.0F, 10.0F, 50.0F, 100.0F}, 0.95F}
    };

    DetectionMatcher matcher;

    const auto matches = matcher.match(tracks, detections, 0.5F);

    ASSERT_EQ(matches.size(), 1);
    EXPECT_EQ(matches[0].first, 0);
    EXPECT_EQ(matches[0].second, 0);
}


TEST(DetectionMatcherTests, ScoreFusionRejectsLowConfidenceMatch)
{
    const std::vector<Track> tracks{
        {1, cv::Rect2f{10.0F, 10.0F, 50.0F, 100.0F}, 0.9F}
    };

    const std::vector<Detection> detections{
        {cv::Rect2f{10.0F, 10.0F, 50.0F, 100.0F}, 0.6F}
    };

    DetectionMatcher matcher;

    const auto matches = matcher.match(
        tracks,
        detections,
        0.3F,
        true
    );

    EXPECT_TRUE(matches.empty());
}

TEST(DetectionMatcherTests, ScoreFusionCanBeDisabled)
{
    const std::vector<Track> tracks{
        {1, cv::Rect2f{10.0F, 10.0F, 50.0F, 100.0F}, 0.9F}
    };

    const std::vector<Detection> detections{
        {cv::Rect2f{10.0F, 10.0F, 50.0F, 100.0F}, 0.6F}
    };

    DetectionMatcher matcher;

    const auto matches = matcher.match(
        tracks,
        detections,
        0.3F,
        false
    );

    ASSERT_EQ(matches.size(), 1);
}


TEST(DetectionMatcherTests, ScoreFusionPrefersHigherConfidenceDetection)
{
    const std::vector<Track> tracks{
        {1, cv::Rect2f{10.0F, 10.0F, 50.0F, 100.0F}, 0.9F}
    };

    const std::vector<Detection> detections{
        {cv::Rect2f{10.0F, 10.0F, 50.0F, 100.0F}, 0.6F},
        {cv::Rect2f{10.0F, 10.0F, 50.0F, 100.0F}, 0.9F}
    };

    DetectionMatcher matcher;

    const auto matches = matcher.match(
        tracks,
        detections,
        0.5F,
        true
    );

    ASSERT_EQ(matches.size(), 1);
    EXPECT_EQ(matches[0].first, 0);
    EXPECT_EQ(matches[0].second, 1);
}


}