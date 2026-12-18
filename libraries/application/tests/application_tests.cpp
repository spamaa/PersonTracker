
#include "person_tracker/application.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace PersonTracker {
namespace {

using ::testing::_;
using ::testing::InSequence;
using ::testing::Return;
using ::testing::StrictMock;

class MockModelPathResolver : public IModelPathResolver
{
public:
    MOCK_METHOD(
        std::filesystem::path,
        resolve,
        (const char* executablePath),
        (const, override)
    );
};

class MockCameraEnumerator : public ICameraEnumerator
{
public:
    MOCK_METHOD(CameraEnumerationResult, enumerate, (), (override));
};

class MockCameraRunner : public ICameraRunner
{
public:
    MOCK_METHOD(
        void,
        run,
        (const CameraInfo&, const std::filesystem::path&),
        (override)
    );
};

class ScopedConsoleRedirect
{
public:
    explicit ScopedConsoleRedirect(const std::string& input)
        : input_(input),
          oldCinBuffer_(std::cin.rdbuf(input_.rdbuf())),
          oldCoutBuffer_(std::cout.rdbuf(output_.rdbuf())),
          oldCerrBuffer_(std::cerr.rdbuf(output_.rdbuf()))
    {
    }

    ~ScopedConsoleRedirect()
    {
        std::cin.rdbuf(oldCinBuffer_);
        std::cout.rdbuf(oldCoutBuffer_);
        std::cerr.rdbuf(oldCerrBuffer_);
    }

    ScopedConsoleRedirect(const ScopedConsoleRedirect&) = delete;
    ScopedConsoleRedirect& operator=(const ScopedConsoleRedirect&) = delete;

    std::string output() const
    {
        return output_.str();
    }

private:
    std::istringstream input_;
    std::ostringstream output_;
    std::streambuf* oldCinBuffer_;
    std::streambuf* oldCoutBuffer_;
    std::streambuf* oldCerrBuffer_;
};

CameraEnumerationResult makeSuccessfulEnumeration(
    const std::vector<CameraInfo>& cameras
)
{
    CameraEnumerationResult result;
    result.status = CameraEnumerationStatus::Success;
    result.cameras = cameras;
    return result;
}

CameraInfo makeCamera(
    const std::string& name,
    int openCvIndex
)
{
    CameraInfo camera;
    camera.name = name;
    camera.openCvIndex = openCvIndex;
    return camera;
}

constexpr const char* executablePath = "PersonTracker.exe";

const std::filesystem::path modelPath = "models/test-model.onnx";

// -----------------------------------------------------------------------------
// Argument validation
// -----------------------------------------------------------------------------

TEST(ApplicationTests, ReturnsFailureWhenArgcIsZero)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char* argv[] = { nullptr };

    EXPECT_EQ(application.run(0, argv), 1);
}

TEST(ApplicationTests, ReturnsFailureWhenArgvIsNull)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    EXPECT_EQ(application.run(1, nullptr), 1);
}

TEST(ApplicationTests, ReturnsFailureWhenExecutablePathIsNull)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char* argv[] = { nullptr };

    EXPECT_EQ(application.run(1, argv), 1);
}

// -----------------------------------------------------------------------------
// Model path resolution
// -----------------------------------------------------------------------------

TEST(ApplicationTests, ReturnsFailureWhenModelPathResolutionFails)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    EXPECT_CALL(
            modelPathResolver,
            resolve(testing::StrEq(executablePath))
        )
        .WillOnce(testing::Throw(
            std::runtime_error("Model path resolution failed")
        ));

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char path[] = "PersonTracker.exe";
    char* argv[] = { path };

    EXPECT_EQ(application.run(1, argv), 1);
}

// -----------------------------------------------------------------------------
// Camera enumeration
// -----------------------------------------------------------------------------

TEST(ApplicationTests, ReturnsFailureWhenEnumerationIsNotImplemented)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    EXPECT_CALL(modelPathResolver, resolve(_))
        .WillOnce(Return(modelPath));

    EXPECT_CALL(cameraEnumerator, enumerate())
        .WillOnce([] {
            CameraEnumerationResult result;
            result.status = CameraEnumerationStatus::NotImplemented;
            return result;
        });

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char path[] = "PersonTracker.exe";
    char* argv[] = { path };

    EXPECT_EQ(application.run(1, argv), 1);
}

TEST(ApplicationTests, ReturnsFailureWhenEnumerationFails)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    EXPECT_CALL(modelPathResolver, resolve(_))
        .WillOnce(Return(modelPath));

    EXPECT_CALL(cameraEnumerator, enumerate())
        .WillOnce([] {
            CameraEnumerationResult result;
            result.status = CameraEnumerationStatus::Failed;
            result.errorMessage = "Camera enumeration error";
            return result;
        });

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char path[] = "PersonTracker.exe";
    char* argv[] = { path };

    EXPECT_EQ(application.run(1, argv), 1);
}

TEST(ApplicationTests, ReturnsFailureWhenNoCamerasAreAvailable)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    EXPECT_CALL(modelPathResolver, resolve(_))
        .WillOnce(Return(modelPath));

    EXPECT_CALL(cameraEnumerator, enumerate())
        .WillOnce([] {
            return makeSuccessfulEnumeration({});
        });

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char path[] = "PersonTracker.exe";
    char* argv[] = { path };

    ScopedConsoleRedirect console("");

    EXPECT_EQ(application.run(1, argv), 1);

    EXPECT_THAT(
        console.output(),
        testing::HasSubstr("No available cameras detected.")
    );
}

// -----------------------------------------------------------------------------
// Camera selection
// -----------------------------------------------------------------------------

TEST(ApplicationTests, RunsSelectedCamera)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    const auto firstCamera = makeCamera("Camera 1", 0);
    const auto secondCamera = makeCamera("Camera 2", 2);

    {
        InSequence sequence;

        EXPECT_CALL(
            modelPathResolver,
            resolve(testing::StrEq(executablePath))
        )
            .WillOnce(Return(modelPath));

        EXPECT_CALL(cameraEnumerator, enumerate())
            .WillOnce(Return(
                makeSuccessfulEnumeration({
                    firstCamera,
                    secondCamera
                })
            ));

        EXPECT_CALL(
            cameraRunner,
            run(
                testing::Truly([&](const CameraInfo& camera) {
                    return camera.name == secondCamera.name &&
                           camera.openCvIndex == secondCamera.openCvIndex;
                }),
                modelPath
            )
        );
    }

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char path[] = "PersonTracker.exe";
    char* argv[] = { path };

    ScopedConsoleRedirect console("2\n");

    EXPECT_EQ(application.run(1, argv), 0);

    EXPECT_THAT(
        console.output(),
        testing::HasSubstr("Selected camera: Camera 2")
    );
}

TEST(ApplicationTests, RetriesSelectionAfterInvalidInput)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    const auto camera = makeCamera("Camera 1", 0);

    EXPECT_CALL(modelPathResolver, resolve(_))
        .WillOnce(Return(modelPath));

    EXPECT_CALL(cameraEnumerator, enumerate())
        .WillOnce(Return(
            makeSuccessfulEnumeration({ camera })
        ));

    EXPECT_CALL(
        cameraRunner,
        run(
            testing::Truly([&](const CameraInfo& actual) {
                return actual.name == camera.name &&
                       actual.openCvIndex == camera.openCvIndex;
            }),
            modelPath
        )
    ).Times(1);

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char path[] = "PersonTracker.exe";
    char* argv[] = { path };

    ScopedConsoleRedirect console("invalid\n0\n2\n1\n");

    EXPECT_EQ(application.run(1, argv), 0);

    EXPECT_THAT(
        console.output(),
        testing::HasSubstr("Invalid selection.")
    );

    EXPECT_THAT(
        console.output(),
        testing::HasSubstr("Selected camera: Camera 1")
    );
}

TEST(ApplicationTests, ReturnsFailureWhenInputStreamFails)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    EXPECT_CALL(modelPathResolver, resolve(_))
        .WillOnce(Return(modelPath));

    EXPECT_CALL(cameraEnumerator, enumerate())
        .WillOnce(Return(
            makeSuccessfulEnumeration({
                makeCamera("Camera 1", 0)
            })
        ));

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char path[] = "PersonTracker.exe";
    char* argv[] = { path };

    ScopedConsoleRedirect console("");

    EXPECT_EQ(application.run(1, argv), 1);
}

// -----------------------------------------------------------------------------
// Camera runner
// -----------------------------------------------------------------------------

TEST(ApplicationTests, ReturnsFailureWhenCameraRunnerThrows)
{
    StrictMock<MockModelPathResolver> modelPathResolver;
    StrictMock<MockCameraEnumerator> cameraEnumerator;
    StrictMock<MockCameraRunner> cameraRunner;

    const auto camera = makeCamera("Camera 1", 0);

    EXPECT_CALL(modelPathResolver, resolve(_))
        .WillOnce(Return(modelPath));

    EXPECT_CALL(cameraEnumerator, enumerate())
        .WillOnce(Return(
            makeSuccessfulEnumeration({ camera })
        ));

    EXPECT_CALL(
        cameraRunner,
        run(
            testing::Truly([&](const CameraInfo& actual) {
                return actual.name == camera.name &&
                       actual.openCvIndex == camera.openCvIndex;
            }),
            modelPath
        )
    ).WillOnce(testing::Throw(
        std::runtime_error("Camera runner failed")
    ));

    Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    char path[] = "PersonTracker.exe";
    char* argv[] = { path };

    ScopedConsoleRedirect console("1\n");

    EXPECT_EQ(application.run(1, argv), 1);

    EXPECT_THAT(
        console.output(),
        testing::HasSubstr("Camera runner failed")
    );
}

} // namespace
} // namespace PersonTracker
