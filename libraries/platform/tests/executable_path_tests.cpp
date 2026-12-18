
#include "person_tracker/executable_path.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>

namespace
{
namespace fs = std::filesystem;

class ExecutablePathTests : public ::testing::Test
{
protected:
    void SetUp() override
    {
        testDirectory_ =
            fs::temp_directory_path() / "PersonTrackerExecutablePathTests";

        fs::create_directories(testDirectory_);
    }

    void TearDown() override
    {
        std::error_code error;
        fs::remove_all(testDirectory_, error);
    }

    fs::path testDirectory_;
};

TEST_F(ExecutablePathTests, ReturnsParentDirectoryForAbsolutePath)
{
    const fs::path executablePath =
        testDirectory_ / "PersonTracker.exe";

    const auto result =
        PersonTracker::getExecutableDirectory(executablePath);

    EXPECT_EQ(result, fs::weakly_canonical(testDirectory_));
}

TEST_F(ExecutablePathTests, ReturnsParentDirectoryForRelativePath)
{
    const fs::path executablePath =
        fs::relative(testDirectory_ / "PersonTracker.exe",
                     fs::current_path());

    const auto result =
        PersonTracker::getExecutableDirectory(executablePath);

    EXPECT_EQ(result, fs::weakly_canonical(
                          fs::absolute(executablePath).parent_path()));
}

TEST_F(ExecutablePathTests, ResolvesDotAndDotDotComponents)
{
    const fs::path executablePath =
        testDirectory_ / "subdirectory" / ".." / "PersonTracker.exe";

    const auto result =
        PersonTracker::getExecutableDirectory(executablePath);

    EXPECT_EQ(result, fs::weakly_canonical(testDirectory_));
}

TEST_F(ExecutablePathTests, ThrowsInvalidArgumentForEmptyPath)
{
    EXPECT_THROW(
        PersonTracker::getExecutableDirectory(fs::path{}),
        std::invalid_argument
    );
}
} // namespace
