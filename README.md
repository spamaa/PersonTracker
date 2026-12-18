

[**English**](README.md) | [Polski](README.pl.md)

# PersonTracker

**PersonTracker** is a C++20 demonstration application for real-time person detection and tracking in camera footage. It uses the D-FINE-S Person model executed through ONNX Runtime and the ByteTrack algorithm.

The application captures video from a camera, detects people visible in the footage, and tracks them across consecutive frames by assigning identifiers (IDs) to detected objects. All processing is performed locally on the user's computer.

The project focuses on demonstrating how object detection, AI model inference, and multi-object tracking can be combined in a C++ application.

## Features

- Camera video capture using OpenCV.
- Person detection using the D-FINE-S Person model in ONNX format.
- Model execution through ONNX Runtime using the CPU.
- Simultaneous tracking of multiple people using ByteTrack.
- Assigning and maintaining identifiers (IDs) for tracked objects.
- Track recovery after temporary detection loss.
- Marking temporarily lost tracks with the `LOST` status.
- Removing tracks after the allowed lost time has been exceeded.
- Visualization of bounding boxes, identifiers, and confidence scores.
- Real-time processing statistics.
- Selection of an available camera through a terminal menu.

## Technologies

| Technology | Purpose |
|---|---|
| C++20 | Main programming language |
| OpenCV | Camera handling and image processing |
| D-FINE-S Person | Person detection |
| ONNX Runtime (CPU) | Running the ONNX model on the CPU |
| ByteTrack | Object tracking and ID assignment |
| CMake | Project configuration and build system |
| vcpkg | C++ dependency management |
| Eigen3 | Mathematical operations |
| GoogleTest | Unit and integration testing |

## How does the application work?

Image processing consists of the following stages:

1. The user selects a camera from the list of available devices.
2. The application captures the next frame from the camera.
3. The image is preprocessed according to the requirements of the D-FINE-S model.
4. The model, executed through ONNX Runtime, performs person detection.
5. The model outputs are decoded into bounding boxes and confidence values.
6. The detections are passed to ByteTrack.
7. The tracker matches new detections with existing tracks.
8. Track states and their assigned identifiers are updated.
9. The results are drawn on the image.
10. Processing statistics are calculated and displayed.

### Maintaining object identifiers

ByteTrack can maintain an object's identifier despite a temporary absence of a corresponding detection.

Example behavior:

- A person is detected – their track has the `TRACKED` status.
- The person's detection temporarily disappears – the track may receive the `LOST` status.
- The person is detected again within the allowed time – the tracker may recover the previous ID.
- The person remains invisible for too long – the track is removed.
- Detecting the person again after the previous track has been removed may create a new track with a new ID.

Identifiers are track IDs maintained within the lifetime of the tracker. The application does not perform facial recognition or biometric identification of people.

### Statistics

The following information is displayed over the camera image:

| Statistic | Description |
|---|---|
| FPS | Number of frames processed per second |
| Frame time | Frame processing time |
| Detections | Number of detections in the current frame |
| Active tracks | Number of active tracks |
| Lost tracks | Number of temporarily lost tracks |

Pressing `ESC` terminates the application.

## D-FINE-S Person model

The project uses the D-FINE-S Person model, designed for person detection.

The model is stored in the project repository:

```text
models/candidates/dfine-s-person/model.onnx
```

It is an ONNX model in FP32 format. The model file is a required project artifact and is not generated during the standard application build.

### Model origin and license

The model was obtained from the following repository:

- Repository: [obendidi/dfine-s-person-ONNX](https://huggingface.co/obendidi/dfine-s-person-ONNX)
- Revision: `e18f398081654877990b7f538eced3e060e49766`
- License declared by the repository: Apache-2.0
- Base model: D-FINE-S COCO
- Format: ONNX FP32

According to the model card, fine-tuning used Open Images, COCO, and synthetic data. The model card states that Objects365 was not used.

The model selection was also influenced by the project's licensing requirements. The initially considered YOLOv8n model was distributed under the AGPL-3.0 license. We looked for an alternative that would allow the model to be used in an application distributed under its own license, without requiring the application's source code to be released under copyleft terms.

However, the license declared by the model repository does not replace the need to verify the rights to all weights, datasets, and components used. The licensing terms of the entire solution must be taken into account before distribution.

More information about the model, its configuration, and evaluation results can be found in:

```text
models/candidates/dfine-s-person/README.md
```

## Requirements

### End user

The ready-to-use application package is prepared for:

- Windows 11 64-bit (x64).
- A computer with an available camera.
- A supported Windows runtime environment.

End users do not need to install CMake, vcpkg, Visual Studio, or development libraries. They only need to run the prepared Release package.

### Developer

The environment used for project development and testing:

- Windows 11 x64.
- Visual Studio 2022.
- MSVC with C++20 support.
- CMake 4.5.1.
- vcpkg.
- ONNX Runtime 1.32.0 (CPU).
- OpenCV 4.14.0.
- Eigen3 5.0.1.
- GoogleTest 1.18.0.

Dependencies managed by vcpkg are specified in the `vcpkg.json` file.

## Running the packaged application

The prepared application package is located in the `dist/` directory. It contains the executable, required runtime libraries, and the ONNX model.

The package is prepared for Windows 11 x64. Before publishing or distributing it, it is recommended to test it on an independent computer.

Run the application from the repository root directory:

```powershell
.\dist\PersonTracker.exe
```

The application will display a menu of available cameras. After a device is selected, video capture will begin and detection and tracking results will be displayed.

Pressing `ESC` terminates the application.

## Setting up the development environment

### 1. Visual Studio

Install Visual Studio 2022 with the following components:

- Desktop development with C++.
- MSVC C++ build tools.
- Windows SDK.

### 2. CMake

Install CMake and make sure the `cmake` command is available in the terminal.

Official website: https://cmake.org/download/

### 3. vcpkg

vcpkg is used to download and build the C++ dependencies required by the project.

Repository and installation instructions:

https://github.com/microsoft/vcpkg

Example installation using PowerShell:

```powershell
git clone https://github.com/microsoft/vcpkg.git C:\work\dev\vcpkg

cd C:\work\dev\vcpkg

.\bootstrap-vcpkg.bat
```

The project uses the `vcpkg.json` manifest and a pinned vcpkg baseline. The baseline should not be updated independently without checking dependency compatibility.

### 4. ONNX Runtime

The project uses the prebuilt CPU version of ONNX Runtime for Windows x64.

Official releases and downloads:

https://github.com/microsoft/onnxruntime/releases

Installation documentation:

https://onnxruntime.ai/docs/install/

Version used during project preparation:

```text
onnxruntime-win-x64-1.32.0
```

Extract the downloaded library into the dependencies directory, for example:

```text
C:\work\dev\onnxruntime-win-x64-1.32.0
```

The expected directory structure includes, among other things:

```text
include/
lib/
lib/cmake/onnxruntime/
```

### 5. Environment variables

Before configuring the project, set the paths to vcpkg and the dependencies directory.

Example for the current PowerShell session:

```powershell
$env:VCPKG_ROOT = 'C:\work\dev\vcpkg'
$env:DEPENDENCIES_ROOT = 'C:\work\dev'
```

`VCPKG_ROOT` points to the vcpkg installation directory, while `DEPENDENCIES_ROOT` points to the directory containing ONNX Runtime.

Variables set this way apply to the current PowerShell session and are inherited by processes launched from it.

## Building the project

The project uses CMake Presets. The public Windows configuration is `windows-msvc`.

### Configuration

After setting the environment variables, run:

```powershell
cmake --preset windows-msvc
```

CMake will configure the project, and vcpkg will download and install the required dependencies.

Default build directory:

```text
out/build/windows-msvc
```

### Debug

Build the Debug configuration:

```powershell
cmake --build --preset windows-debug --parallel 3
```

Run the application:

```powershell
.\out\build\windows-msvc\app\Debug\PersonTracker.exe
```

### Release

Build the Release configuration:

```powershell
cmake --build --preset windows-release --parallel 3
```

The main Release executable is located at:

```text
out/build/windows-msvc/app/Release/PersonTracker.exe
```

## Tests

The project includes unit and integration tests.

The tests cover, among other things:

- Kalman filter;
- detection-to-track assignment;
- association cost calculation;
- Linear Assignment algorithm;
- track lifecycle;
- lost track recovery;
- confidence threshold handling;
- duplicate track removal;
- image preprocessing;
- decoding of D-FINE-S model outputs.

The ByteTrack implementation is additionally verified by tests, and the detector has integration tests that use the actual ONNX model.

Run Debug tests:

```powershell
ctest --test-dir out/build/windows-msvc -C Debug --output-on-failure
```

Run Release tests:

```powershell
ctest --test-dir out/build/windows-msvc -C Release --output-on-failure
```

The test directory must be explicitly specified using `--test-dir`, and the configuration must be specified using `-C`, because the project uses a multi-configuration generator.

### Camera testing limitations

Hardware tests have so far been performed using a single camera. A multi-camera configuration has not yet been practically verified.

The project is designed to support multiple cameras, but its correctness needs to be confirmed on a computer with more than one camera device.

## Build targets

The project provides the following build presets and CMake targets:

| Name | Type | Purpose |
|---|---|---|
| `windows-debug` | Build preset | Build the application in the Debug configuration |
| `windows-release` | Build preset | Build the application in the Release configuration |
| `dist` | CMake target | Prepare the Release distribution package |
| `dist-clean` | CMake target | Remove the generated distribution package |

Build Debug and Release:

```powershell
cmake --build --preset windows-debug --parallel 3
cmake --build --preset windows-release --parallel 3
```

Prepare the distribution package:

```powershell
cmake --build --preset windows-release --target dist --parallel 3
```

Remove the distribution package:

```powershell
cmake --build --preset windows-release --target dist-clean
```

The package is prepared directly in the following directory:

```text
dist/
```

The Release configuration is intended for distribution.

## Architecture and dependencies

The project is divided into modules with clearly defined responsibilities. The goal is to separate application logic from platform handling, detection, tracking, and result presentation.

### CMake target dependency graph

The following diagram shows the dependencies between CMake targets. An arrow indicates that the source target depends on the destination target.

```mermaid
flowchart TD
    App["PersonTracker<br/>(executable)"]

    Application["PersonTracker.Application<br/>(STATIC)"]
    CameraWin["PersonTracker.Camera.Windows<br/>(STATIC)"]
    CameraUnsupported["PersonTracker.Camera.Unsupported<br/>(STATIC)"]

    Platform["PersonTracker.Platform<br/>(STATIC)"]
    Detection["PersonTracker.Detection<br/>(STATIC)"]
    Tracking["PersonTracker.Tracking<br/>(STATIC)"]

    Common["PersonTracker.Common<br/>(INTERFACE)"]
    CameraDiscovery["PersonTracker.CameraDiscovery<br/>(INTERFACE)"]

    App --> Application
    App --> CameraWin
    App -. "Camera.Unsupported instead of Camera.Windows on non-Windows platforms" .-> CameraUnsupported

    Application --> Platform
    Application --> Detection
    Application --> Tracking
    Application --> CameraDiscovery

    Platform --> Tracking
    Tracking --> Common
    Detection --> Common

    CameraWin --> CameraDiscovery
    CameraUnsupported --> CameraDiscovery
```

On Windows, the `PersonTracker` target uses `PersonTracker.Camera.Windows`. On other platforms, `PersonTracker.Camera.Unsupported` is selected instead.

`PersonTracker.Common` and `PersonTracker.CameraDiscovery` are `INTERFACE` targets. The other listed libraries are built as static libraries (`STATIC`). The `PersonTracker` target is an executable.

### Module responsibilities

| Target / component | Responsibility |
|---|---|
| `PersonTracker` | Application entry point and initiation of the main workflow |
| `PersonTracker.Application` | Application orchestration and integration of the individual processing stages |
| `PersonTracker.Common` | Shared types and components used by other modules |
| `PersonTracker.CameraDiscovery` | Interfaces and types related to camera enumeration |
| `PersonTracker.Camera.Windows` | Windows implementation of camera enumeration and device handling |
| `PersonTracker.Camera.Unsupported` | Fallback implementation for platforms without a supported camera implementation |
| `PersonTracker.Detection` | Image preprocessing, D-FINE-S inference, and output decoding |
| `PersonTracker.Tracking` | Object tracking across frames and track lifecycle management |
| `PersonTracker.Platform` | Platform-related components and result presentation, including `DetectionView` |
| GoogleTest | Testing infrastructure |

### External dependencies

| Target | External dependencies |
|---|---|
| `PersonTracker.Tracking` | Eigen3, OpenCV |
| `PersonTracker.Detection` | OpenCV, ONNX Runtime |
| `PersonTracker.Platform` | OpenCV |
| `PersonTracker.Application` | OpenCV |
| `PersonTracker.Camera.Windows` | OpenCV Video I/O, Windows system libraries |

The project also uses GoogleTest to build unit and integration tests.

## Limitations and known issues

### Performance and CPU usage

PersonTracker uses the CPU version of ONNX Runtime. D-FINE-S model inference is therefore performed on the processor, without GPU or NPU acceleration.

This can have a significant impact on performance, particularly on computers with lower processing power. The number of frames processed per second depends on the hardware capabilities and the application's operating conditions.

This is a deliberate design choice. The main goal of PersonTracker is to demonstrate that building an application combining person detection and object tracking does not require complex infrastructure or dependence on a specific type of hardware. Using the CPU reduces hardware requirements and makes the demonstration more accessible to a wider audience.

For a production system, it may be worth considering ML acceleration using a GPU or NPU. This could significantly improve inference performance and reduce CPU load. However, such a change would require an appropriate runtime environment, drivers, and hardware supporting the selected ONNX Runtime Execution Provider.

### Other limitations

- The project is developed and tested primarily on Windows 11 x64.
- Multi-camera support has not yet been verified on hardware.
- The terminal menu and integration with the operating system layer are not fully straightforward to test automatically. Not all interactions with the operating system are isolated behind interfaces.
- The project's priority is to demonstrate a complete person detection and tracking workflow rather than provide an extensive user interface.

The terminal menu provides basic application functionality, including camera selection. Expanding the user interface is not a primary project goal.

## Project goals

The main goal of PersonTracker is to demonstrate in practice how to quickly build an application using computer vision and AI models to detect and track people in camera footage.

The project combines:

- image capture;
- object detection model inference;
- model output processing;
- a multi-object tracking algorithm;
- real-time result presentation.

Choosing the CPU instead of hardware accelerators is part of this approach: the demonstration should be runnable on a wide range of computers, not only on devices equipped with a specific GPU or NPU.

Important design principles include modular architecture, code testability, and separation of responsibilities between individual components.

## License

Information about the project's license and the required notices for external components should be available in the repository's license files.

Each external component, including the model and its weights, is subject to its own licensing terms. Use and redistribution must comply with those terms.

