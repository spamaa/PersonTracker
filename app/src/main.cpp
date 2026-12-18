#include "person_tracker/application.h"
#include "person_tracker/default_camera_runner.h"
#include "person_tracker/model_path_resolver.h"
#include "person_tracker/default_camera_pipeline_factory.h"
#include "person_tracker/default_frame_presenter.h"

#ifdef _WIN32
#include "person_tracker/windows_camera_enumerator.h"
#else
#include "person_tracker/unsupported_camera_enumerator.h"
#endif

int main(int argc, char* argv[])
{
    PersonTracker::ModelPathResolver modelPathResolver;

#ifdef _WIN32
    PersonTracker::WindowsCameraEnumerator cameraEnumerator;
#else
    PersonTracker::UnsupportedCameraEnumerator cameraEnumerator;
#endif

    PersonTracker::DefaultCameraPipelineFactory pipelineFactory;
    PersonTracker::DefaultFramePresenter framePresenter;

    PersonTracker::DefaultCameraRunner cameraRunner(
        pipelineFactory,
        framePresenter
    );

    PersonTracker::Application application(
        modelPathResolver,
        cameraEnumerator,
        cameraRunner
    );

    return application.run(argc, argv);
}