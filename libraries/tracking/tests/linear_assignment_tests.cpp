
#include <gtest/gtest.h>

#include "person_tracker/linear_assignment.h"

namespace PersonTracker
{

TEST(LinearAssignmentTests, FindsOptimalAssignment)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs = {
        {0.1F, 0.8F},
        {0.7F, 0.2F}
    };

    const auto assignments = solver.solve(costs, 1.0F);

    ASSERT_EQ(assignments.size(), 2U);

    EXPECT_EQ(assignments[0], std::make_pair(0U, 0U));
    EXPECT_EQ(assignments[1], std::make_pair(1U, 1U));
}

TEST(LinearAssignmentTests, FindsGlobalOptimum)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs = {
        {0.1F, 0.2F},
        {0.2F, 0.9F}
    };

    const auto assignments = solver.solve(costs, 1.0F);

    ASSERT_EQ(assignments.size(), 2U);

    EXPECT_EQ(assignments[0], std::make_pair(0U, 1U));
    EXPECT_EQ(assignments[1], std::make_pair(1U, 0U));
}

TEST(LinearAssignmentTests, RejectsAssignmentsAboveThreshold)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs = {
        {0.1F, 0.8F},
        {0.7F, 0.2F}
    };

    const auto assignments = solver.solve(costs, 0.15F);

    ASSERT_EQ(assignments.size(), 1U);
    EXPECT_EQ(assignments[0], std::make_pair(0U, 0U));
}

TEST(LinearAssignmentTests, HandlesEmptyMatrix)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs;

    const auto assignments = solver.solve(costs, 1.0F);

    EXPECT_TRUE(assignments.empty());
}

TEST(LinearAssignmentTests, HandlesRectangularMatrix)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs = {
        {0.1F, 0.8F, 0.9F},
        {0.7F, 0.2F, 0.8F}
    };

    const auto assignments = solver.solve(costs, 1.0F);

    ASSERT_EQ(assignments.size(), 2U);

    EXPECT_EQ(assignments[0], std::make_pair(0U, 0U));
    EXPECT_EQ(assignments[1], std::make_pair(1U, 1U));
}

TEST(LinearAssignmentTests, FindsOptimalAssignmentWithThreshold)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs = {
        {0.10F, 0.20F},
        {0.05F, 0.90F}
    };

    const auto assignments = solver.solve(costs, 0.15F);

    ASSERT_EQ(assignments.size(), 1U);
    EXPECT_EQ(assignments[0], std::make_pair(1U, 0U));
}

TEST(LinearAssignmentTests, MaximizesValidAssignmentsWithinThreshold)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs = {
        {0.0F, 0.45F},
        {0.45F, 0.80F}
    };

    const auto assignments = solver.solve(costs, 0.50F);

    ASSERT_EQ(assignments.size(), 2U);

    EXPECT_EQ(assignments[0], std::make_pair(0U, 1U));
    EXPECT_EQ(assignments[1], std::make_pair(1U, 0U));
}

TEST(LinearAssignmentTests, HandlesZeroThreshold)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs = {
        {0.0F, 0.1F},
        {0.2F, 0.0F}
    };

    const auto assignments = solver.solve(costs, 0.0F);

    ASSERT_EQ(assignments.size(), 2U);

    EXPECT_EQ(assignments[0], std::make_pair(0U, 0U));
    EXPECT_EQ(assignments[1], std::make_pair(1U, 1U));
}

TEST(LinearAssignmentTests, HandlesMoreRowsThanColumns)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs = {
        {0.1F, 0.8F},
        {0.7F, 0.2F},
        {0.3F, 0.4F}
    };

    const auto assignments = solver.solve(costs, 0.5F);

    ASSERT_EQ(assignments.size(), 2U);

    EXPECT_EQ(assignments[0], std::make_pair(0U, 0U));
    EXPECT_EQ(assignments[1], std::make_pair(1U, 1U));
}

TEST(LinearAssignmentTests, ReturnsEmptyWhenNoAssignmentIsValid)
{
    LinearAssignment solver;

    const LinearAssignment::CostMatrix costs = {
        {0.8F, 0.9F},
        {0.7F, 0.6F}
    };

    const auto assignments = solver.solve(costs, 0.5F);

    EXPECT_TRUE(assignments.empty());
}

} // namespace PersonTracker
