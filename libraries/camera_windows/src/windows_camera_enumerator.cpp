
#include "person_tracker/windows_camera_enumerator.h"

#include <Windows.h>
#include <dshow.h>
#include <wrl/client.h>

#include <opencv2/videoio.hpp>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace PersonTracker
{
namespace
{

using Microsoft::WRL::ComPtr;

class ComInitializer
{
public:
    ComInitializer()
    {
        const HRESULT result =
            CoInitializeEx(nullptr, COINIT_MULTITHREADED);

        if (result == S_OK || result == S_FALSE)
        {
            initialized_ = true;
        }
        else if (result != RPC_E_CHANGED_MODE)
        {
            throw std::runtime_error(
                "Failed to initialize COM."
            );
        }
    }

    ~ComInitializer()
    {
        if (initialized_)
            CoUninitialize();
    }

    ComInitializer(const ComInitializer&) = delete;
    ComInitializer& operator=(const ComInitializer&) = delete;

private:
    bool initialized_ = false;
};

std::string variantToString(const VARIANT& value)
{
    if (value.vt != VT_BSTR || value.bstrVal == nullptr)
        return {};

    const int size = WideCharToMultiByte(
        CP_UTF8,
        0,
        value.bstrVal,
        -1,
        nullptr,
        0,
        nullptr,
        nullptr
    );

    if (size <= 1)
        return {};

    std::string result(static_cast<std::size_t>(size), '\0');

    const int converted = WideCharToMultiByte(
        CP_UTF8,
        0,
        value.bstrVal,
        -1,
        result.data(),
        size,
        nullptr,
        nullptr
    );

    if (converted == 0)
        return {};

    result.resize(static_cast<std::size_t>(converted - 1));
    return result;
}

std::string readProperty(
    IPropertyBag* propertyBag,
    const wchar_t* propertyName
)
{
    VARIANT value;
    VariantInit(&value);

    const HRESULT result = propertyBag->Read(
        propertyName,
        &value,
        nullptr
    );

    std::string text;

    if (SUCCEEDED(result))
        text = variantToString(value);

    VariantClear(&value);

    return text;
}

CameraEnumerationResult enumerateDirectShowCameras()
{
    ComInitializer comInitializer;

    ComPtr<ICreateDevEnum> deviceEnumerator;

    HRESULT result = CoCreateInstance(
        CLSID_SystemDeviceEnum,
        nullptr,
        CLSCTX_INPROC_SERVER,
        IID_PPV_ARGS(deviceEnumerator.GetAddressOf())
    );

    if (FAILED(result))
    {
        return {
            CameraEnumerationStatus::Failed,
            {},
            "Failed to create DirectShow device enumerator."
        };
    }

    ComPtr<IEnumMoniker> monikerEnumerator;

    result = deviceEnumerator->CreateClassEnumerator(
        CLSID_VideoInputDeviceCategory,
        monikerEnumerator.GetAddressOf(),
        0
    );

    if (result == S_FALSE)
    {
        return {
            CameraEnumerationStatus::Success,
            {},
            {}
        };
    }

    if (FAILED(result))
    {
        return {
            CameraEnumerationStatus::Failed,
            {},
            "Failed to enumerate DirectShow video devices."
        };
    }

    std::vector<CameraInfo> cameras;

    ComPtr<IMoniker> moniker;
    ULONG fetched = 0;

    while (monikerEnumerator->Next(
        1,
        moniker.GetAddressOf(),
        &fetched
    ) == S_OK)
    {
        ComPtr<IPropertyBag> propertyBag;

        result = moniker->BindToStorage(
            nullptr,
            nullptr,
            IID_PPV_ARGS(propertyBag.GetAddressOf())
        );

        if (SUCCEEDED(result))
        {
            const std::string name =
                readProperty(propertyBag.Get(), L"FriendlyName");

            const std::string deviceId =
                readProperty(propertyBag.Get(), L"DevicePath");

            cameras.push_back({
                name,
                deviceId,
                -1
            });
        }

        moniker.Reset();
    }

    return {
        CameraEnumerationStatus::Success,
        std::move(cameras),
        {}
    };
}

}

CameraEnumerationResult WindowsCameraEnumerator::enumerate()
{
    try
    {
        // DirectShow enumeration and COM lifetime are isolated
        // inside enumerateDirectShowCameras().
        CameraEnumerationResult result =
            enumerateDirectShowCameras();

        if (result.status != CameraEnumerationStatus::Success)
            return result;

        std::vector<CameraInfo> availableCameras;

        // OpenCV is used only after COM initialization has ended.
        for (std::size_t index = 0;
             index < result.cameras.size();
             ++index)
        {
            cv::VideoCapture capture(
                static_cast<int>(index),
                cv::CAP_DSHOW
            );

            if (!capture.isOpened())
                continue;

            capture.release();

            CameraInfo camera = result.cameras[index];
            camera.openCvIndex = static_cast<int>(index);

            availableCameras.push_back(std::move(camera));
        }

        return {
            CameraEnumerationStatus::Success,
            std::move(availableCameras),
            {}
        };
    }
    catch (const cv::Exception& exception)
    {
        return {
            CameraEnumerationStatus::Failed,
            {},
            std::string("OpenCV camera enumeration failed: ") +
                exception.what()
        };
    }
    catch (const std::exception& exception)
    {
        return {
            CameraEnumerationStatus::Failed,
            {},
            exception.what()
        };
    }
}

}
