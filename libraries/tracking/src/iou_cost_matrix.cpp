#include "person_tracker/iou_cost_matrix.h"

#include "person_tracker/box_utils.h"

namespace PersonTracker {

LinearAssignment::CostMatrix IoUCostMatrix::build(
    const std::vector<Track>& tracks,
    const std::vector<Detection>& detections) const
{
    LinearAssignment::CostMatrix costMatrix(
        tracks.size(),
        std::vector<float>(detections.size(), 0.0F)
    );

    for (std::size_t i = 0; i < tracks.size(); ++i) {
        for (std::size_t j = 0; j < detections.size(); ++j) {
            const float iou = intersectionOverUnion(
                tracks[i].box,
                detections[j].box
            );

            costMatrix[i][j] = 1.0F - iou;
        }
    }

    return costMatrix;
}

}