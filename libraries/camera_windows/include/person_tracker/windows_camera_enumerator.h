#pragma once

#include "person_tracker/camera_enumerator.h"

namespace PersonTracker
{

class WindowsCameraEnumerator final : public ICameraEnumerator
{
public:
    CameraEnumerationResult enumerate() override;
};

}