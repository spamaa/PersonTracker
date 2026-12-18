#pragma once

#include "person_tracker/linear_assignment.h"
#include "person_tracker/track.h"
#include "person_tracker/detection.h"

#include <vector>

namespace PersonTracker {

class IoUCostMatrix {
public:
    [[nodiscard]] LinearAssignment::CostMatrix build(
        const std::vector<Track>& tracks,
        const std::vector<Detection>& detections) const;
};

}