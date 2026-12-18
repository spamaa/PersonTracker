#include "person_tracker/executable_path.h"

#include <stdexcept>

namespace PersonTracker
{

std::filesystem::path getExecutableDirectory(
    const std::filesystem::path& executablePath)
{
    if (executablePath.empty())
    {
        throw std::invalid_argument(
            "Executable path cannot be empty"
        );
    }

    std::error_code error;

    const auto absolutePath =
        std::filesystem::absolute(executablePath, error);

    if (error)
    {
        throw std::runtime_error(
            "Cannot resolve executable path: " +
            error.message()
        );
    }

    const auto canonicalPath =
        std::filesystem::weakly_canonical(absolutePath, error);

    if (error)
    {
        throw std::runtime_error(
            "Cannot canonicalize executable path: " +
            error.message()
        );
    }

    return canonicalPath.parent_path();
}

} // namespace PersonTracker