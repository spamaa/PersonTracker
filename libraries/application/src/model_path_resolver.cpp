#include "person_tracker/model_path_resolver.h"

#include "person_tracker/executable_path.h"

#include <filesystem>
#include <stdexcept>

namespace PersonTracker
{

std::filesystem::path ModelPathResolver::resolve(
    const char* executablePath
) const
{
    if (executablePath == nullptr || executablePath[0] == '\0')
    {
        throw std::invalid_argument("Invalid executable path");
    }

    const auto relativeModelPath =
        std::filesystem::path(
            "models/candidates/dfine-s-person/model.onnx"
        );

    const auto executableDirectory =
        getExecutableDirectory(executablePath);

    auto modelPath = executableDirectory / relativeModelPath;

    if (!std::filesystem::is_regular_file(modelPath))
    {
        modelPath =
            std::filesystem::current_path() / relativeModelPath;
    }

    if (!std::filesystem::is_regular_file(modelPath))
    {
        throw std::runtime_error(
            "Cannot find D-FINE model. Checked: " +
            (executableDirectory / relativeModelPath).string() +
            " and " +
            (std::filesystem::current_path() / relativeModelPath).string()
        );
    }

    return modelPath;
}

} // namespace PersonTracker