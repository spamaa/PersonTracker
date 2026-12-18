
#include "person_tracker/windows_camera_enumerator.h"

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <exception>
#include <iostream>

int main()
{
    try
    {
        PersonTracker::WindowsCameraEnumerator enumerator;
        const auto result = enumerator.enumerate();

        if (result.status == PersonTracker::CameraEnumerationStatus::NotImplemented)
        {
            std::cerr << "Camera enumeration is not implemented.\n";
            return 2;
        }

        if (result.status == PersonTracker::CameraEnumerationStatus::Failed)
        {
            std::cerr << "Camera enumeration failed: "
                      << result.errorMessage << '\n';
            return 1;
        }

        std::cout << "Camera enumeration succeeded.\n";
        std::cout << "Detected cameras: "
                  << result.cameras.size() << "\n\n";

        if (result.cameras.empty())
        {
            std::cout << "No available cameras detected. "
                      << "Camera capture verification skipped.\n";
            return 0;
        }

        for (const auto& camera : result.cameras)
        {
            std::cout << "Name: " << camera.name << '\n';
            std::cout << "Device ID: " << camera.deviceId << '\n';
            std::cout << "OpenCV index: " << camera.openCvIndex << '\n';

            cv::VideoCapture capture(
                camera.openCvIndex,
                cv::CAP_DSHOW
            );

            if (!capture.isOpened())
            {
                std::cerr << "Failed to reopen camera using OpenCV index "
                          << camera.openCvIndex << ".\n";
                return 1;
            }

            cv::Mat frame;

            if (!capture.read(frame) || frame.empty())
            {
                std::cerr << "Failed to capture a non-empty frame from "
                          << "OpenCV index " << camera.openCvIndex << ".\n";
                return 1;
            }

            std::cout << "Camera opened successfully.\n";
            std::cout << "Frame captured successfully.\n";
            std::cout << "Frame dimensions: "
                      << frame.cols << "x" << frame.rows << '\n';

            capture.release();

            std::cout << "Camera verification passed.\n\n";
        }

        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "Unexpected error: "
                  << exception.what() << '\n';
        return 2;
    }
}
