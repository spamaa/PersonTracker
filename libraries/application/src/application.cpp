#include "person_tracker/application.h"

#include <charconv>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace PersonTracker
{
namespace
{

void printCameras(const std::vector<CameraInfo>& cameras)
{
    std::cout << "Available cameras:\n\n";

    for (std::size_t index = 0; index < cameras.size(); ++index)
    {
        std::cout << "  " << (index + 1) << ". "
                  << cameras[index].name
                  << " (OpenCV index: "
                  << cameras[index].openCvIndex
                  << ")\n";
    }

    std::cout << '\n';
}

std::size_t selectCamera(const std::vector<CameraInfo>& cameras)
{
    printCameras(cameras);

    while (true)
    {
        std::cout << "Select camera (1-" << cameras.size() << "): ";

        std::string input;

        if (!std::getline(std::cin, input))
        {
            throw std::runtime_error(
                "Failed to read camera selection"
            );
        }

        std::size_t selection = 0U;

        const auto result = std::from_chars(
            input.data(),
            input.data() + input.size(),
            selection
        );

        if (result.ec == std::errc{} &&
            result.ptr == input.data() + input.size() &&
            selection >= 1U &&
            selection <= cameras.size())
        {
            return selection - 1U;
        }

        std::cout << "Invalid selection. Please enter a number between 1 and "
                  << cameras.size() << ".\n\n";
    }
}

} // namespace

Application::Application(
    IModelPathResolver& modelPathResolver,
    ICameraEnumerator& cameraEnumerator,
    ICameraRunner& cameraRunner
)
    : modelPathResolver_(modelPathResolver),
      cameraEnumerator_(cameraEnumerator),
      cameraRunner_(cameraRunner)
{
}

int Application::run(int argc, char* argv[])
{
    try
    {
        if (argc < 1 || argv == nullptr || argv[0] == nullptr)
        {
            throw std::invalid_argument(
                "Executable path is not available"
            );
        }

        const auto modelPath =
            modelPathResolver_.resolve(argv[0]);

        const auto enumerationResult = cameraEnumerator_.enumerate();

        if (enumerationResult.status == CameraEnumerationStatus::NotImplemented)
        {
            throw std::runtime_error(
                "Camera enumeration is not implemented on this platform"
            );
        }

        if (enumerationResult.status == CameraEnumerationStatus::Failed)
        {
            throw std::runtime_error(
                "Camera enumeration failed: " +
                enumerationResult.errorMessage
            );
        }

        if (enumerationResult.cameras.empty())
        {
            std::cout << "No available cameras detected.\n";
            return 1;
        }

        const std::size_t selectedIndex =
            selectCamera(enumerationResult.cameras);

        const auto& selectedCamera =
            enumerationResult.cameras[selectedIndex];

        std::cout << "\nSelected camera: "
                  << selectedCamera.name << '\n';

        cameraRunner_.run(selectedCamera, modelPath);

        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
}

} // namespace PersonTracker