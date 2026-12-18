
#include "person_tracker/dfine_output_decoder.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <span>
#include <stdexcept>

namespace PersonTracker
{
namespace
{

TEST(DFineOutputDecoderTests, DecodesSingleDetection)
{
    constexpr std::array<float, 1> logits{2.0F};
    constexpr std::array<float, 4> boxes{
        0.5F, 0.5F, 0.4F, 0.2F
    };

    const auto detections = DFineOutputDecoder::decode(
        logits,
        boxes,
        1,
        cv::Size(1000, 500),
        0.4F
    );

    ASSERT_EQ(detections.size(), 1U);

    EXPECT_NEAR(detections[0].confidence, 0.880797F, 0.0001F);
    EXPECT_NEAR(detections[0].box.x, 300.0F, 0.001F);
    EXPECT_NEAR(detections[0].box.y, 200.0F, 0.001F);
    EXPECT_NEAR(detections[0].box.width, 400.0F, 0.001F);
    EXPECT_NEAR(detections[0].box.height, 100.0F, 0.001F);
}

TEST(DFineOutputDecoderTests, FiltersDetectionBelowThreshold)
{
    constexpr std::array<float, 1> logits{0.0F};
    constexpr std::array<float, 4> boxes{
        0.5F, 0.5F, 0.4F, 0.2F
    };

    const auto detections = DFineOutputDecoder::decode(
        logits,
        boxes,
        1,
        cv::Size(640, 480),
        0.6F
    );

    EXPECT_TRUE(detections.empty());
}

TEST(DFineOutputDecoderTests, KeepsDetectionAtThreshold)
{
    constexpr std::array<float, 1> logits{0.0F};
    constexpr std::array<float, 4> boxes{
        0.5F, 0.5F, 0.4F, 0.2F
    };

    const auto detections = DFineOutputDecoder::decode(
        logits,
        boxes,
        1,
        cv::Size(640, 480),
        0.5F
    );

    EXPECT_EQ(detections.size(), 1U);
}

TEST(DFineOutputDecoderTests, ClipsBoxToImageBoundaries)
{
    constexpr std::array<float, 1> logits{2.0F};
    constexpr std::array<float, 4> boxes{
        0.0F, 0.0F, 0.4F, 0.4F
    };

    const auto detections = DFineOutputDecoder::decode(
        logits,
        boxes,
        1,
        cv::Size(100, 100),
        0.4F
    );

    ASSERT_EQ(detections.size(), 1U);

    EXPECT_FLOAT_EQ(detections[0].box.x, 0.0F);
    EXPECT_FLOAT_EQ(detections[0].box.y, 0.0F);
    EXPECT_FLOAT_EQ(detections[0].box.width, 20.0F);
    EXPECT_FLOAT_EQ(detections[0].box.height, 20.0F);
}

TEST(DFineOutputDecoderTests, SkipsBoxOutsideImage)
{
    constexpr std::array<float, 1> logits{2.0F};
    constexpr std::array<float, 4> boxes{
        1.5F, 1.5F, 0.2F, 0.2F
    };

    const auto detections = DFineOutputDecoder::decode(
        logits,
        boxes,
        1,
        cv::Size(100, 100),
        0.4F
    );

    EXPECT_TRUE(detections.empty());
}

TEST(DFineOutputDecoderTests, DecodesMultipleQueries)
{
    constexpr std::array<float, 3> logits{
        2.0F, -2.0F, 3.0F
    };

    constexpr std::array<float, 12> boxes{
        0.2F, 0.2F, 0.1F, 0.1F,
        0.5F, 0.5F, 0.2F, 0.2F,
        0.8F, 0.8F, 0.1F, 0.1F
    };

    const auto detections = DFineOutputDecoder::decode(
        logits,
        boxes,
        3,
        cv::Size(100, 100),
        0.4F
    );

    ASSERT_EQ(detections.size(), 2U);

    EXPECT_NEAR(detections[0].box.x, 15.0F, 0.001F);
    EXPECT_NEAR(detections[1].box.x, 75.0F, 0.001F);
}

TEST(DFineOutputDecoderTests, RejectsInvalidImageSize)
{
    constexpr std::array<float, 1> logits{2.0F};
    constexpr std::array<float, 4> boxes{
        0.5F, 0.5F, 0.4F, 0.2F
    };

    EXPECT_THROW(
        static_cast<void>(DFineOutputDecoder::decode(
            logits, boxes, 1, cv::Size(0, 100), 0.4F)),
        std::invalid_argument
    );
}

TEST(DFineOutputDecoderTests, RejectsInvalidConfidenceThreshold)
{
    constexpr std::array<float, 1> logits{2.0F};
    constexpr std::array<float, 4> boxes{
        0.5F, 0.5F, 0.4F, 0.2F
    };

    EXPECT_THROW(
        static_cast<void>(DFineOutputDecoder::decode(
            logits, boxes, 1, cv::Size(100, 100), 1.1F)),
        std::invalid_argument
    );
}

TEST(DFineOutputDecoderTests, RejectsMismatchedTensorSizes)
{
    constexpr std::array<float, 1> logits{2.0F};
    constexpr std::array<float, 3> boxes{
        0.5F, 0.5F, 0.4F
    };

    EXPECT_THROW(
        static_cast<void>(DFineOutputDecoder::decode(
            logits, boxes, 1, cv::Size(100, 100), 0.4F)),
        std::invalid_argument
    );
}

} // namespace
} // namespace PersonTracker
