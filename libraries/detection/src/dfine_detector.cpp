
#include "person_tracker/dfine_detector.h"
#include "person_tracker/dfine_output_decoder.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace PersonTracker
{

DFineDetector::DFineDetector(
    const std::filesystem::path& modelPath,
    float confidenceThreshold)
    : m_env(ORT_LOGGING_LEVEL_WARNING, "PersonTracker-D-FINE")
    , m_session(nullptr)
    , m_confidenceThreshold(confidenceThreshold)
{
    if (confidenceThreshold < 0.0F ||
        confidenceThreshold > 1.0F)
    {
        throw std::invalid_argument(
            "Confidence threshold must be between 0 and 1");
    }

    Ort::SessionOptions sessionOptions;

    sessionOptions.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL
    );

    m_session = Ort::Session(
        m_env,
        modelPath.c_str(),
        sessionOptions
    );

    readModelInfo();
}

void DFineDetector::readModelInfo()
{
    Ort::AllocatorWithDefaultOptions allocator;

    if (m_session.GetInputCount() != 1U)
    {
        throw std::runtime_error(
            "D-FINE model must have exactly one input");
    }

    // Input
    {
        auto name = m_session.GetInputNameAllocated(
            0,
            allocator
        );

        auto typeInfo = m_session.GetInputTypeInfo(0);
        auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();

        const auto shape = tensorInfo.GetShape();

        if (name.get() == nullptr ||
            std::string(name.get()) != "pixel_values")
        {
            throw std::runtime_error(
                "Unexpected D-FINE input name");
        }

        if (tensorInfo.GetElementType() !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        {
            throw std::runtime_error(
                "D-FINE input must contain float values");
        }

        if (shape != std::vector<std::int64_t>{
                1, 3, INPUT_HEIGHT, INPUT_WIDTH})
        {
            throw std::runtime_error(
                "Unexpected D-FINE input shape");
        }

        m_inputName = name.get();
    }

    bool foundLogits = false;
    bool foundPredBoxes = false;

    // Outputs
    for (std::size_t index = 0;
         index < m_session.GetOutputCount();
         ++index)
    {
        auto name = m_session.GetOutputNameAllocated(
            index,
            allocator
        );

        auto typeInfo = m_session.GetOutputTypeInfo(index);
        auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();

        if (tensorInfo.GetElementType() !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        {
            throw std::runtime_error(
                "D-FINE outputs must contain float values");
        }

        const auto shape = tensorInfo.GetShape();

        if (name.get() == nullptr)
        {
            throw std::runtime_error(
                "D-FINE output has no name");
        }

        const std::string outputName = name.get();

        if (outputName == "logits")
        {
            if (shape.size() != 3U ||
                shape[0] != 1 ||
                shape[1] <= 0 ||
                shape[2] != 1)
            {
                throw std::runtime_error(
                    "Unexpected D-FINE logits shape");
            }

            m_logitsName = outputName;
            foundLogits = true;
        }
        else if (outputName == "pred_boxes")
        {
            if (shape.size() != 3U ||
                shape[0] != 1 ||
                shape[1] <= 0 ||
                shape[2] != 4)
            {
                throw std::runtime_error(
                    "Unexpected D-FINE pred_boxes shape");
            }

            m_predBoxesName = outputName;
            foundPredBoxes = true;
        }
    }

    if (!foundLogits || !foundPredBoxes)
    {
        throw std::runtime_error(
            "D-FINE model must provide logits and pred_boxes");
    }
}

float DFineDetector::confidenceThreshold() const noexcept
{
    return m_confidenceThreshold;
}

std::vector<float> DFineDetector::preprocess(
    const cv::Mat& image) const
{
    if (image.empty())
    {
        throw std::invalid_argument(
            "DFineDetector received an empty image");
    }

    if (image.type() != CV_8UC3)
    {
        throw std::invalid_argument(
            "DFineDetector expects an 8-bit BGR image");
    }

    cv::Mat rgb;
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);

    cv::Mat resized;
    cv::resize(
        rgb,
        resized,
        cv::Size(INPUT_WIDTH, INPUT_HEIGHT),
        0.0,
        0.0,
        cv::INTER_LINEAR
    );

    cv::Mat floatImage;
    resized.convertTo(floatImage, CV_32FC3, 1.0 / 255.0);

    std::vector<cv::Mat> channels;
    cv::split(floatImage, channels);

    constexpr std::size_t planeSize =
        static_cast<std::size_t>(INPUT_WIDTH) *
        static_cast<std::size_t>(INPUT_HEIGHT);

    std::vector<float> tensor(3U * planeSize);

    for (std::size_t channel = 0; channel < 3U; ++channel)
    {
        std::copy_n(
            channels[channel].ptr<float>(),
            planeSize,
            tensor.begin() +
                static_cast<std::ptrdiff_t>(channel * planeSize)
        );
    }

    return tensor;
}

std::vector<Detection> DFineDetector::detect(
    const cv::Mat& image)
{
    const std::vector<float> inputData = preprocess(image);

    constexpr std::array<std::int64_t, 4> inputShape{
        1, 3, INPUT_HEIGHT, INPUT_WIDTH
    };

    Ort::MemoryInfo memoryInfo =
        Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator,
            OrtMemTypeDefault
        );

    Ort::Value inputTensor =
        Ort::Value::CreateTensor<float>(
            memoryInfo,
            const_cast<float*>(inputData.data()),
            inputData.size(),
            inputShape.data(),
            inputShape.size()
        );

    const char* inputNames[] = {
        m_inputName.c_str()
    };

    const char* outputNames[] = {
        m_logitsName.c_str(),
        m_predBoxesName.c_str()
    };

    auto outputs = m_session.Run(
        Ort::RunOptions{nullptr},
        inputNames,
        &inputTensor,
        1,
        outputNames,
        2
    );

    if (outputs.size() != 2U)
    {
        throw std::runtime_error(
            "ONNX Runtime returned unexpected D-FINE output count");
    }

    for (const auto& output : outputs)
    {
        if (!output.IsTensor())
        {
            throw std::runtime_error(
                "D-FINE output is not a tensor");
        }

        const auto tensorInfo =
            output.GetTensorTypeAndShapeInfo();

        if (tensorInfo.GetElementType() !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        {
            throw std::runtime_error(
                "D-FINE output must contain float values");
        }
    }

    const auto logitsInfo =
        outputs[0].GetTensorTypeAndShapeInfo();

    const auto boxesInfo =
        outputs[1].GetTensorTypeAndShapeInfo();

    const auto logitsShape = logitsInfo.GetShape();
    const auto boxesShape = boxesInfo.GetShape();

    if (logitsShape.size() != 3U ||
        boxesShape.size() != 3U ||
        logitsShape[0] != 1 ||
        boxesShape[0] != 1 ||
        logitsShape[1] <= 0 ||
        logitsShape[1] != boxesShape[1] ||
        logitsShape[2] != 1 ||
        boxesShape[2] != 4)
    {
        throw std::runtime_error(
            "Unexpected D-FINE output tensor shapes");
    }

    const std::size_t queryCount =
        static_cast<std::size_t>(logitsShape[1]);

    const float* logits =
        outputs[0].GetTensorData<float>();

    const float* predBoxes =
        outputs[1].GetTensorData<float>();

    return DFineOutputDecoder::decode(
        std::span<const float>{
            logits,
            queryCount
        },
        std::span<const float>{
            predBoxes,
            queryCount * 4U
        },
        queryCount,
        image.size(),
        m_confidenceThreshold
    );
}

} // namespace PersonTracker
