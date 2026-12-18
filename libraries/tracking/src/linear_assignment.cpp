
#include "person_tracker/linear_assignment.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace PersonTracker
{

LinearAssignment::Assignment LinearAssignment::solve(
    const CostMatrix& costMatrix,
    float costThreshold
) const
{
    if (!std::isfinite(costThreshold) || costThreshold < 0.0F)
        throw std::invalid_argument("Invalid cost threshold");

    if (costMatrix.empty())
        return {};

    const std::size_t rowCount = costMatrix.size();
    const std::size_t columnCount = costMatrix.front().size();

    if (columnCount == 0)
        return {};

    for (const auto& row : costMatrix)
    {
        if (row.size() != columnCount)
            throw std::invalid_argument("Cost matrix must be rectangular");

        for (const float cost : row)
        {
            if (!std::isfinite(cost) || cost < 0.0F)
                throw std::invalid_argument("Invalid cost matrix value");
        }
    }

    const std::size_t maxAssignments =
        std::min(rowCount, columnCount);

    const double threshold = static_cast<double>(costThreshold);

    // One additional valid assignment must always be preferable
    // to any possible difference in the total matching cost.
    const double reward =
        static_cast<double>(maxAssignments) * threshold + 1.0;

    const double invalidCost = reward;

    // Square matrix with dummy rows and columns.
    const std::size_t n = rowCount + columnCount;

    std::vector<std::vector<double>> costs(
        n, std::vector<double>(n, 0.0)
    );

    // Real row-to-column assignments.
    for (std::size_t i = 0; i < rowCount; ++i)
    {
        for (std::size_t j = 0; j < columnCount; ++j)
        {
            const double cost = costMatrix[i][j];

            costs[i][j] = cost <= threshold
                ? cost - reward
                : invalidCost;
        }
    }

    // Remaining cells represent unmatched rows and columns.
    // Their cost is zero.

    // Hungarian algorithm.
    const double infinity =
        std::numeric_limits<double>::infinity();

    std::vector<double> u(n + 1, 0.0);
    std::vector<double> v(n + 1, 0.0);
    std::vector<std::size_t> p(n + 1, 0);
    std::vector<std::size_t> way(n + 1, 0);

    for (std::size_t i = 1; i <= n; ++i)
    {
        p[0] = i;

        std::size_t j0 = 0;

        std::vector<double> minValues(n + 1, infinity);
        std::vector<bool> used(n + 1, false);

        do
        {
            used[j0] = true;

            const std::size_t i0 = p[j0];

            double delta = infinity;
            std::size_t j1 = 0;

            for (std::size_t j = 1; j <= n; ++j)
            {
                if (used[j])
                    continue;

                const double current =
                    costs[i0 - 1][j - 1] - u[i0] - v[j];

                if (current < minValues[j])
                {
                    minValues[j] = current;
                    way[j] = j0;
                }

                if (minValues[j] < delta)
                {
                    delta = minValues[j];
                    j1 = j;
                }
            }

            for (std::size_t j = 0; j <= n; ++j)
            {
                if (used[j])
                {
                    u[p[j]] += delta;
                    v[j] -= delta;
                }
                else
                {
                    minValues[j] -= delta;
                }
            }

            j0 = j1;

        } while (p[j0] != 0);

        do
        {
            const std::size_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;

        } while (j0 != 0);
    }

    Assignment assignments;

    // Extract only valid real row-to-column assignments.
    for (std::size_t j = 1; j <= columnCount; ++j)
    {
        if (p[j] == 0)
            continue;

        const std::size_t row = p[j] - 1;
        const std::size_t column = j - 1;

        if (row >= rowCount)
            continue;

        if (costMatrix[row][column] <= costThreshold)
            assignments.emplace_back(row, column);
    }

    std::sort(
        assignments.begin(),
        assignments.end(),
        [](const auto& a, const auto& b)
        {
            return a.first < b.first;
        }
    );

    return assignments;
}

}
