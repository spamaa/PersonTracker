#include <Windows.h>

#include <gtest/gtest.h>

#include <string>
#include <stdexcept>
#include <cstddef>

#ifndef PERSONTRACKER_CAMERA_DIAGNOSTIC_PATH
#error PERSONTRACKER_CAMERA_DIAGNOSTIC_PATH is not defined
#endif

namespace
{

constexpr DWORD PROCESS_TIMEOUT_MS = 30000;

std::wstring utf8ToWide(const char* value)
{
    const int requiredSize = MultiByteToWideChar(
        CP_UTF8,
        MB_ERR_INVALID_CHARS,
        value,
        -1,
        nullptr,
        0
    );

    if (requiredSize == 0)
    {
        throw std::runtime_error(
            "Failed to determine UTF-16 string size."
        );
    }

    std::wstring result(
        static_cast<std::size_t>(requiredSize),
        L'\0'
    );

    const int convertedSize = MultiByteToWideChar(
        CP_UTF8,
        MB_ERR_INVALID_CHARS,
        value,
        -1,
        result.data(),
        requiredSize
    );

    if (convertedSize == 0)
    {
        throw std::runtime_error(
            "Failed to convert UTF-8 path to UTF-16."
        );
    }

    result.resize(static_cast<std::size_t>(convertedSize - 1));
    return result;
}

TEST(CameraEnumeratorIntegrationTests, DiagnosticProgramExitsSuccessfully)
{
    const std::wstring executablePath =
        utf8ToWide(PERSONTRACKER_CAMERA_DIAGNOSTIC_PATH);

    std::wstring commandLine = L"\"" + executablePath + L"\"";

    STARTUPINFOW startupInfo{};
    startupInfo.cb = sizeof(startupInfo);

    PROCESS_INFORMATION processInfo{};

    const BOOL created = CreateProcessW(
        executablePath.c_str(),
        commandLine.data(),
        nullptr,
        nullptr,
        FALSE,
        0,
        nullptr,
        nullptr,
        &startupInfo,
        &processInfo
    );

    if (created == FALSE)
    {
        const DWORD error = GetLastError();

        FAIL() << "CreateProcessW failed. Error: " << error;
        return;
    }

    const DWORD waitResult = WaitForSingleObject(
        processInfo.hProcess,
        PROCESS_TIMEOUT_MS
    );

    if (waitResult == WAIT_TIMEOUT)
    {
        TerminateProcess(processInfo.hProcess, 3);
        WaitForSingleObject(processInfo.hProcess, INFINITE);

        CloseHandle(processInfo.hThread);
        CloseHandle(processInfo.hProcess);

        FAIL() << "Camera diagnostic process exceeded the timeout of "
               << PROCESS_TIMEOUT_MS << " ms.";
        return;
    }

    if (waitResult != WAIT_OBJECT_0)
    {
        const DWORD error = GetLastError();

        TerminateProcess(processInfo.hProcess, 3);
        WaitForSingleObject(processInfo.hProcess, INFINITE);

        CloseHandle(processInfo.hThread);
        CloseHandle(processInfo.hProcess);

        FAIL() << "Waiting for diagnostic process failed. Error: "
               << error;
        return;
    }

    DWORD exitCode = 0;

    const BOOL exitCodeRetrieved =
        GetExitCodeProcess(processInfo.hProcess, &exitCode);

    const DWORD error = exitCodeRetrieved ? ERROR_SUCCESS : GetLastError();

    CloseHandle(processInfo.hThread);
    CloseHandle(processInfo.hProcess);

    ASSERT_NE(exitCodeRetrieved, FALSE)
        << "GetExitCodeProcess failed. Error: " << error;

    EXPECT_EQ(exitCode, 0U)
        << "Camera diagnostic exited with code: " << exitCode;
}

}