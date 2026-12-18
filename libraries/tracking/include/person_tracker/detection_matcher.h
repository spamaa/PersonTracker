
#pragma once

#include "person_tracker/linear_assignment.h"
#include "person_tracker/iou_cost_matrix.h"
#include "person_tracker/track.h"
#include "person_tracker/detection.h"

#include <vector>

namespace PersonTracker {

class DetectionMatcher {
public:
    using Matches = LinearAssignment::Assignment;

    [[nodiscard]] Matches match(
        const std::vector<Track>& tracks,
        const std::vector<Detection>& detections,
        float costThreshold,
        bool useScoreFusion = false) const;

private:
    IoUCostMatrix m_costMatrixBuilder;
    LinearAssignment m_assignmentSolver;
};

}
