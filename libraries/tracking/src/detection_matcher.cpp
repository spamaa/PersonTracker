
#include "person_tracker/detection_matcher.h"

namespace PersonTracker {

DetectionMatcher::Matches DetectionMatcher::match(
    const std::vector<Track>& tracks,
    const std::vector<Detection>& detections,
    float costThreshold,
    bool useScoreFusion) const
{
    auto costMatrix = m_costMatrixBuilder.build(
        tracks,
        detections
    );

    if (useScoreFusion)
    {
        for (std::size_t i = 0; i < costMatrix.size(); ++i)
        {
            for (std::size_t j = 0; j < costMatrix[i].size(); ++j)
            {
                const float iou = 1.0F - costMatrix[i][j];

                const float fusedScore =
                    iou * detections[j].confidence;

                costMatrix[i][j] = 1.0F - fusedScore;
            }
        }
    }

    return m_assignmentSolver.solve(
        costMatrix,
        costThreshold
    );
}

}
