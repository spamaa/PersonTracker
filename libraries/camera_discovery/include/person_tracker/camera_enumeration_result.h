#pragma once

#include "person_tracker/camera_enumeration_status.h"
#include "person_tracker/camera_info.h"

#include <string>
#include <vector>

namespace PersonTracker
{

struct CameraEnumerationResult
{
    CameraEnumerationStatus status =
        CameraEnumerationStatus::Failed;

    std::vector<CameraInfo> cameras;

    std::string errorMessage;
};

}