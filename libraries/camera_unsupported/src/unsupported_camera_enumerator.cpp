#include "person_tracker/unsupported_camera_enumerator.h"

namespace PersonTracker
{

CameraEnumerationResult
UnsupportedCameraEnumerator::enumerate()
{
    return {
        CameraEnumerationStatus::NotImplemented,
        {},
        "Camera discovery is not implemented for this platform."
    };
}

}