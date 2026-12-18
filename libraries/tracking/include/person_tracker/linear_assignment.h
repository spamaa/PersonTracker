#pragma once

#include <vector>
#include <utility>
#include <cstddef>

namespace PersonTracker
{

class LinearAssignment
{
public:
    using CostMatrix = std::vector<std::vector<float>>;
    using Assignment = std::vector<std::pair<std::size_t, std::size_t>>;

    [[nodiscard]] Assignment solve(
        const CostMatrix& costMatrix,
        float costThreshold
    ) const;
};

} // namespace PersonTracker