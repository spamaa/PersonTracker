#pragma once

#include <filesystem>

namespace PersonTracker
{

class IModelPathResolver
{
public:
    virtual ~IModelPathResolver() = default;

    virtual std::filesystem::path resolve(
        const char* executablePath
    ) const = 0;
};

class ModelPathResolver final : public IModelPathResolver
{
public:
    std::filesystem::path resolve(
        const char* executablePath
    ) const override;
};

} // namespace PersonTracker