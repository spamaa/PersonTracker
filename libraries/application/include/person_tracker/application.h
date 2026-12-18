#pragma once

#include "person_tracker/camera_enumerator.h"
#include "person_tracker/camera_runner_interface.h"
#include "person_tracker/model_path_resolver.h"

namespace PersonTracker
{

class Application
{
public:
    Application(
        IModelPathResolver& modelPathResolver,
        ICameraEnumerator& cameraEnumerator,
        ICameraRunner& cameraRunner
    );

    int run(int argc, char* argv[]);

private:
    IModelPathResolver& modelPathResolver_;
    ICameraEnumerator& cameraEnumerator_;
    ICameraRunner& cameraRunner_;
};

} // namespace PersonTracker