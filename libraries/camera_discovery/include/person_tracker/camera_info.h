#pragma once

#include <string>

namespace PersonTracker
{

struct CameraInfo
{
    // Human-readable camera name.
    std::string name;

    // Platform-specific device identifier.
    // Treated as an opaque value by the application.
    std::string deviceId;

    // Index used by OpenCV VideoCapture.
    int openCvIndex = -1;
};

}