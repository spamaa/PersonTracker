
#pragma once

#include "person_tracker/detection.h"

#include <filesystem>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace PersonTracker
{

class DFineDetector
{
public:
    explicit DFineDetector(
        const std::filesystem::path& modelPath,
        float confidenceThreshold = 0.40F
    );

    [[nodiscard]] std::vector<Detection> detect(
        const cv::Mat& image
    );

    [[nodiscard]] float confidenceThreshold() const noexcept;

private:
    static constexpr int INPUT_WIDTH = 960;
    static constexpr int INPUT_HEIGHT = 640;

    Ort::Env m_env;
    Ort::Session m_session;

    std::string m_inputName;
    std::string m_logitsName;
    std::string m_predBoxesName;

    float m_confidenceThreshold;

    [[nodiscard]] std::vector<float> preprocess(
        const cv::Mat& image
    ) const;

    void readModelInfo();
};

} // namespace PersonTracker
