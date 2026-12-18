
#include "person_tracker/dfine_detector.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#ifndef PERSONTRACKER_DFINE_TEST_MODEL_PATH
#define PERSONTRACKER_DFINE_TEST_MODEL_PATH ""
#endif

namespace PersonTracker {
namespace {

const std::filesystem::path MODEL_PATH{
    PERSONTRACKER_DFINE_TEST_MODEL_PATH
};

constexpr float CONFIDENCE_THRESHOLD = 0.40F;

cv::Mat createTestImage(int width = 640, int height = 480)
{
    return cv::Mat{
        height,
        width,
        CV_8UC3,
        cv::Scalar{100, 100, 100}
    };
}

bool modelExists()
{
    return !MODEL_PATH.empty() &&
           std::filesystem::exists(MODEL_PATH) &&
           std::filesystem::is_regular_file(MODEL_PATH);
}

// -----------------------------------------------------------------------------
// Constructor tests
// -----------------------------------------------------------------------------

TEST(DFineDetectorConstructionTests, ValidModelCanBeLoaded)
{
    if (!modelExists())
    {
        GTEST_SKIP() << "Test model not found: " << MODEL_PATH.string();
    }

    EXPECT_NO_THROW(
        DFineDetector detector{MODEL_PATH}
    );
}

TEST(DFineDetectorConstructionTests, NonexistentModelIsRejected)
{
    const auto path =
        MODEL_PATH.parent_path() / "nonexistent_dfine_model.onnx";

    EXPECT_THROW(
        DFineDetector detector{path},
        std::exception
    );
}

TEST(DFineDetectorConstructionTests, InvalidModelFileIsRejected)
{
    const auto path =
        std::filesystem::temp_directory_path() /
        "persontracker_invalid_dfine_model.onnx";

    {
        std::ofstream file{path, std::ios::binary};
        ASSERT_TRUE(file.is_open());

        file << "This is not a valid ONNX model.";
    }

    EXPECT_THROW(
        DFineDetector detector{path},
        std::exception
    );

    std::error_code error;
    std::filesystem::remove(path, error);
}

TEST(DFineDetectorConstructionTests, EmptyModelPathIsRejected)
{
    EXPECT_THROW(
        DFineDetector detector{std::filesystem::path{}},
        std::exception
    );
}

TEST(DFineDetectorConstructionTests, InvalidConfidenceThresholdIsRejected)
{
    EXPECT_THROW(
        (DFineDetector{MODEL_PATH, -0.1F}),
        std::invalid_argument
    );

    EXPECT_THROW(
        (DFineDetector{MODEL_PATH, 1.1F}),
        std::invalid_argument
    );
}

TEST(DFineDetectorConstructionTests, ConfidenceThresholdIsStored)
{
    if (!modelExists())
    {
        GTEST_SKIP() << "Test model not found: " << MODEL_PATH.string();
    }

    DFineDetector detector{MODEL_PATH, 0.35F};

    EXPECT_FLOAT_EQ(detector.confidenceThreshold(), 0.35F);
}

// -----------------------------------------------------------------------------
// Integration tests using a real ONNX model
// -----------------------------------------------------------------------------

class DFineDetectorIntegrationTests : public testing::Test
{
protected:
    static void SetUpTestSuite()
    {
        s_detector.reset();
    }

    static void TearDownTestSuite()
    {
        s_detector.reset();
    }

    void SetUp() override
    {
        if (!modelExists())
        {
            GTEST_SKIP()
                << "Test model not found: "
                << MODEL_PATH.string();
        }

        if (!s_detector)
        {
            ASSERT_NO_THROW(
                s_detector = std::make_unique<DFineDetector>(
                    MODEL_PATH,
                    CONFIDENCE_THRESHOLD
                )
            );
        }
    }

    static DFineDetector& detector()
    {
        return *s_detector;
    }

private:
    static std::unique_ptr<DFineDetector> s_detector;
};

std::unique_ptr<DFineDetector>
    DFineDetectorIntegrationTests::s_detector;

// -----------------------------------------------------------------------------
// Input validation
// -----------------------------------------------------------------------------

TEST_F(
    DFineDetectorIntegrationTests,
    DetectRejectsEmptyImage)
{
    const cv::Mat image;

    EXPECT_THROW(
        static_cast<void>(detector().detect(image)),
        std::invalid_argument
    );
}

TEST_F(
    DFineDetectorIntegrationTests,
    DetectRejectsGrayscaleImage)
{
    const cv::Mat image{
        480,
        640,
        CV_8UC1,
        cv::Scalar{100}
    };

    EXPECT_THROW(
        static_cast<void>(detector().detect(image)),
        std::invalid_argument
    );
}

TEST_F(
    DFineDetectorIntegrationTests,
    DetectRejectsFourChannelImage)
{
    const cv::Mat image{
        480,
        640,
        CV_8UC4,
        cv::Scalar{100, 100, 100, 255}
    };

    EXPECT_THROW(
        static_cast<void>(detector().detect(image)),
        std::invalid_argument
    );
}

TEST_F(
    DFineDetectorIntegrationTests,
    DetectAcceptsDifferentImageSizes)
{
    const std::vector<cv::Size> sizes{
        {640, 480},
        {320, 240},
        {1280, 720},
        {1920, 1080}
    };

    for (const auto& size : sizes)
    {
        const cv::Mat image = createTestImage(
            size.width,
            size.height
        );

        EXPECT_NO_THROW(
            static_cast<void>(detector().detect(image))
        );
    }
}

// -----------------------------------------------------------------------------
// Real inference
// -----------------------------------------------------------------------------

TEST_F(
    DFineDetectorIntegrationTests,
    DetectRunsInferenceSuccessfully)
{
    const cv::Mat image = createTestImage();

    EXPECT_NO_THROW(
        static_cast<void>(detector().detect(image))
    );
}

TEST_F(
    DFineDetectorIntegrationTests,
    DetectReturnsValidBoundingBoxes)
{
    const cv::Mat image = createTestImage();

    const auto detections = detector().detect(image);

    for (const auto& detection : detections)
    {
        EXPECT_TRUE(std::isfinite(detection.box.x));
        EXPECT_TRUE(std::isfinite(detection.box.y));
        EXPECT_TRUE(std::isfinite(detection.box.width));
        EXPECT_TRUE(std::isfinite(detection.box.height));

        EXPECT_GT(detection.box.width, 0.0F);
        EXPECT_GT(detection.box.height, 0.0F);

        EXPECT_GE(detection.box.x, 0.0F);
        EXPECT_GE(detection.box.y, 0.0F);

        EXPECT_LE(
            detection.box.x + detection.box.width,
            static_cast<float>(image.cols) + 0.01F
        );

        EXPECT_LE(
            detection.box.y + detection.box.height,
            static_cast<float>(image.rows) + 0.01F
        );
    }
}

TEST_F(
    DFineDetectorIntegrationTests,
    DetectReturnsFiniteConfidenceValues)
{
    const cv::Mat image = createTestImage();

    const auto detections = detector().detect(image);

    for (const auto& detection : detections)
    {
        EXPECT_TRUE(std::isfinite(detection.confidence));
        EXPECT_GE(detection.confidence, 0.0F);
        EXPECT_LE(detection.confidence, 1.0F);
    }
}

TEST_F(
    DFineDetectorIntegrationTests,
    DetectReturnsConfidenceAboveThreshold)
{
    const cv::Mat image = createTestImage();

    const auto detections = detector().detect(image);

    for (const auto& detection : detections)
    {
        EXPECT_GE(
            detection.confidence,
            CONFIDENCE_THRESHOLD
        );
    }
}

TEST_F(
    DFineDetectorIntegrationTests,
    DetectHandlesImageWithoutPeople)
{
    const cv::Mat image{
        480,
        640,
        CV_8UC3,
        cv::Scalar{0, 0, 0}
    };

    EXPECT_NO_THROW(
        static_cast<void>(detector().detect(image))
    );
}

} // namespace
} // namespace PersonTracker
