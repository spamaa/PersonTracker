#pragma once

#include "person_tracker/camera_enumeration_result.h"

namespace PersonTracker
{

class ICameraEnumerator
{
public:
    virtual ~ICameraEnumerator() = default;

    virtual CameraEnumerationResult enumerate() = 0;
};

}