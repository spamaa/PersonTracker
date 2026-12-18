#pragma once

#include <filesystem>

namespace PersonTracker
{

std::filesystem::path getExecutableDirectory(
    const std::filesystem::path& executablePath
);

} // namespace PersonTracker