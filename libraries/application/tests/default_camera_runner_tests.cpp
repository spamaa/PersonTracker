#include "person_tracker/default_camera_runner.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <opencv2/core.hpp>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <utility>

namespace PersonTracker
{
namespace
{

using ::testing::_;
using ::testing::Return;
using ::testing::StrictMock;

const CameraInfo cameraInfo = [] {
    CameraInfo camera;
    camera.name = "Test camera";
    camera.openCvIndex = 3;
    return camera;
}();

const std::filesystem::path modelPath = "models/test.onnx";

class MockCameraPipeline : public ICameraPipeline
{
public:
    MOCK_METHOD(bool, isOpened, (), (const, override));

    MOCK_METHOD(
        bool,
        read,
        (cv::Mat& frame),
        (override)
    );

    MOCK_METHOD(
        FrameProcessingResult,
        process,
        (const cv::Mat& frame),
        (override)
    );

    MOCK_METHOD(void, release, (), (override));
};

class MockCameraPipelineFactory : public ICameraPipelineFactory
{
public:
    MOCK_METHOD(
        std::unique_ptr<ICameraPipeline>,
        create,
        (const CameraInfo&, const std::filesystem::path&),
        (override)
    );
};

class MockFramePresenter : public IFramePresenter
{
public:
    MOCK_METHOD(
        void,
        show,
        (const std::string&, const cv::Mat&),
        (override)
    );

    MOCK_METHOD(int, waitKey, (int), (override));

    MOCK_METHOD(void, destroyAllWindows, (), (override));
};

FrameProcessingResult makeProcessingResult()
{
    FrameProcessingResult result;
    result.image = cv::Mat::zeros(100, 100, CV_8UC3);
    result.detectionCount = 2U;
    result.activeTrackCount = 1U;
    result.lostTrackCount = 1U;
    return result;
}

class DefaultCameraRunnerTests : public ::testing::Test
{
protected:
    StrictMock<MockCameraPipelineFactory> factory;
    StrictMock<MockFramePresenter> presenter;

    DefaultCameraRunner runner{factory, presenter};

    std::unique_ptr<ICameraPipeline> makePipeline(
        StrictMock<MockCameraPipeline>& pipeline
    )
    {
        return std::unique_ptr<ICameraPipeline>(&pipeline);
    }
};

TEST_F(
    DefaultCameraRunnerTests,
    CreatesPipelineWithCameraAndModelPath
)
{
    auto pipeline = std::make_unique<StrictMock<MockCameraPipeline>>();
    auto* pipelineMock = pipeline.get();

    EXPECT_CALL(
        factory,
        create(
            testing::Truly([](const CameraInfo& actual) {
                return actual.name == cameraInfo.name &&
                       actual.openCvIndex == cameraInfo.openCvIndex;
            }),
            modelPath
        )
    ).WillOnce([&](const CameraInfo&, const std::filesystem::path&) {
        return std::move(pipeline);
    });

    EXPECT_CALL(*pipelineMock, isOpened())
        .WillOnce(Return(false));

    EXPECT_THROW(
        runner.run(cameraInfo, modelPath),
        std::runtime_error
    );
}

TEST_F(
    DefaultCameraRunnerTests,
    ThrowsWhenPipelineFactoryReturnsNull
)
{
    EXPECT_CALL(factory, create(_, _))
        .WillOnce([](
            const CameraInfo&,
            const std::filesystem::path&
        ) {
            return std::unique_ptr<ICameraPipeline>{};
        });

    EXPECT_THROW(
        runner.run(cameraInfo, modelPath),
        std::runtime_error
    );
}

TEST_F(
    DefaultCameraRunnerTests,
    ThrowsWhenCameraCannotBeOpened
)
{
    auto pipeline = std::make_unique<StrictMock<MockCameraPipeline>>();
    auto* pipelineMock = pipeline.get();

    EXPECT_CALL(factory, create(_, _))
        .WillOnce([&](const CameraInfo&, const std::filesystem::path&) {
            return std::move(pipeline);
        });

    EXPECT_CALL(*pipelineMock, isOpened())
        .WillOnce(Return(false));

    EXPECT_THROW(
        runner.run(cameraInfo, modelPath),
        std::runtime_error
    );
}

TEST_F(
    DefaultCameraRunnerTests,
    ProcessesFramesUntilCameraReadFails
)
{
    auto pipeline = std::make_unique<StrictMock<MockCameraPipeline>>();
    auto* pipelineMock = pipeline.get();

    EXPECT_CALL(factory, create(_, _))
        .WillOnce([&](const CameraInfo&, const std::filesystem::path&) {
            return std::move(pipeline);
        });

    {
        testing::InSequence sequence;

        EXPECT_CALL(*pipelineMock, isOpened())
            .WillOnce(Return(true));

        EXPECT_CALL(*pipelineMock, read(_))
            .WillOnce([](cv::Mat& frame) {
                frame = cv::Mat::zeros(100, 100, CV_8UC3);
                return true;
            });

        EXPECT_CALL(*pipelineMock, process(_))
            .WillOnce(Return(makeProcessingResult()));

        EXPECT_CALL(presenter, show(_, _));

        EXPECT_CALL(presenter, waitKey(1))
            .WillOnce(Return(-1));

        EXPECT_CALL(*pipelineMock, read(_))
            .WillOnce(Return(false));

        EXPECT_CALL(*pipelineMock, release());

        EXPECT_CALL(presenter, destroyAllWindows());
    }

    EXPECT_NO_THROW(
        runner.run(cameraInfo, modelPath)
    );
}

TEST_F(
    DefaultCameraRunnerTests,
    StopsWhenEscapeIsPressed
)
{
    auto pipeline = std::make_unique<StrictMock<MockCameraPipeline>>();
    auto* pipelineMock = pipeline.get();

    EXPECT_CALL(factory, create(_, _))
        .WillOnce([&](const CameraInfo&, const std::filesystem::path&) {
            return std::move(pipeline);
        });

    {
        testing::InSequence sequence;

        EXPECT_CALL(*pipelineMock, isOpened())
            .WillOnce(Return(true));

        EXPECT_CALL(*pipelineMock, read(_))
            .WillOnce([](cv::Mat& frame) {
                frame = cv::Mat::zeros(100, 100, CV_8UC3);
                return true;
            });

        EXPECT_CALL(*pipelineMock, process(_))
            .WillOnce(Return(makeProcessingResult()));

        EXPECT_CALL(presenter, show(_, _));

        EXPECT_CALL(presenter, waitKey(1))
            .WillOnce(Return(27));

        EXPECT_CALL(*pipelineMock, release());

        EXPECT_CALL(presenter, destroyAllWindows());
    }

    EXPECT_NO_THROW(
        runner.run(cameraInfo, modelPath)
    );
}

TEST_F(
    DefaultCameraRunnerTests,
    ReleasesResourcesWhenProcessingThrows
)
{
    auto pipeline = std::make_unique<StrictMock<MockCameraPipeline>>();
    auto* pipelineMock = pipeline.get();

    EXPECT_CALL(factory, create(_, _))
        .WillOnce([&](const CameraInfo&, const std::filesystem::path&) {
            return std::move(pipeline);
        });

    {
        testing::InSequence sequence;

        EXPECT_CALL(*pipelineMock, isOpened())
            .WillOnce(Return(true));

        EXPECT_CALL(*pipelineMock, read(_))
            .WillOnce([](cv::Mat& frame) {
                frame = cv::Mat::zeros(100, 100, CV_8UC3);
                return true;
            });

        EXPECT_CALL(*pipelineMock, process(_))
            .WillOnce(testing::Throw(
                std::runtime_error("Processing failed")
            ));

        EXPECT_CALL(*pipelineMock, release());

        EXPECT_CALL(presenter, destroyAllWindows());
    }

    EXPECT_THROW(
        runner.run(cameraInfo, modelPath),
        std::runtime_error
    );
}

} // namespace
} // namespace PersonTracker