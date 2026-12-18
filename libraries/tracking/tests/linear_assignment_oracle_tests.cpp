
#include "person_tracker/linear_assignment.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
#include <random>
#include <string>

namespace PersonTracker {
namespace {

struct Objective
{
    std::size_t assignmentCount = 0;
    double totalCost = 0.0;
};

void enumerateAssignments(
    const LinearAssignment::CostMatrix& matrix,
    float threshold,
    std::size_t row,
    std::vector<bool>& usedColumns,
    std::size_t assignmentCount,
    double totalCost,
    Objective& best)
{
    if (row == matrix.size())
    {
        if (assignmentCount > best.assignmentCount ||
            (assignmentCount == best.assignmentCount &&
             totalCost < best.totalCost))
        {
            best.assignmentCount = assignmentCount;
            best.totalCost = totalCost;
        }

        return;
    }

    // This row may remain unmatched.
    enumerateAssignments(
        matrix,
        threshold,
        row + 1,
        usedColumns,
        assignmentCount,
        totalCost,
        best);

    for (std::size_t column = 0;
         column < matrix[row].size();
         ++column)
    {
        const float cost = matrix[row][column];

        if (usedColumns[column] || cost > threshold)
        {
            continue;
        }

        usedColumns[column] = true;

        enumerateAssignments(
            matrix,
            threshold,
            row + 1,
            usedColumns,
            assignmentCount + 1,
            totalCost + static_cast<double>(cost),
            best);

        usedColumns[column] = false;
    }
}

Objective calculateBruteForceObjective(
    const LinearAssignment::CostMatrix& matrix,
    float threshold)
{
    Objective result;

    std::size_t columnCount = 0;

    if (!matrix.empty())
    {
        columnCount = matrix.front().size();
    }

    std::vector<bool> usedColumns(columnCount, false);

    enumerateAssignments(
        matrix,
        threshold,
        0,
        usedColumns,
        0,
        0.0,
        result);

    return result;
}

void expectMatchesOracle(
    const LinearAssignment::CostMatrix& matrix,
    float threshold)
{
    const LinearAssignment solver;
    const auto assignments = solver.solve(matrix, threshold);

    const Objective expected =
        calculateBruteForceObjective(matrix, threshold);

    std::vector<bool> usedRows(matrix.size(), false);
    std::vector<bool> usedColumns(
        matrix.empty() ? 0 : matrix.front().size(),
        false);

    double actualCost = 0.0;

    for (const auto& [row, column] : assignments)
    {
        ASSERT_LT(row, matrix.size());
        ASSERT_LT(column, matrix[row].size());

        EXPECT_FALSE(usedRows[row]);
        EXPECT_FALSE(usedColumns[column]);

        EXPECT_LE(matrix[row][column], threshold);

        usedRows[row] = true;
        usedColumns[column] = true;

        actualCost += static_cast<double>(matrix[row][column]);
    }

    EXPECT_EQ(assignments.size(), expected.assignmentCount);

    EXPECT_NEAR(
        actualCost,
        expected.totalCost,
        1.0e-5);
}

TEST(LinearAssignmentOracleTests, MatchesBruteForceObjectiveForSquareMatrices)
{
    const std::vector<LinearAssignment::CostMatrix> matrices{
        {
            {0.1F, 0.8F},
            {0.7F, 0.2F}
        },
        {
            {0.1F, 0.2F, 0.9F},
            {0.2F, 0.8F, 0.3F},
            {0.9F, 0.1F, 0.2F}
        },
        {
            {0.4F, 0.4F, 0.9F},
            {0.4F, 0.4F, 0.9F},
            {0.9F, 0.9F, 0.1F}
        },
        {
            {0.1F, 0.1F, 0.1F, 0.9F},
            {0.1F, 0.1F, 0.1F, 0.9F},
            {0.1F, 0.1F, 0.1F, 0.9F},
            {0.9F, 0.9F, 0.9F, 0.1F}
        }
    };

    for (const auto& matrix : matrices)
    {
        expectMatchesOracle(matrix, 0.5F);
    }
}

TEST(LinearAssignmentOracleTests, MatchesBruteForceObjectiveForRectangularMatrices)
{
    const std::vector<LinearAssignment::CostMatrix> matrices{
        {
            {0.1F, 0.3F, 0.8F},
            {0.2F, 0.7F, 0.4F}
        },
        {
            {0.1F, 0.3F},
            {0.2F, 0.4F},
            {0.3F, 0.1F},
            {0.8F, 0.9F}
        },
        {
            {0.1F, 0.9F, 0.9F, 0.9F},
            {0.9F, 0.2F, 0.9F, 0.9F}
        }
    };

    for (const auto& matrix : matrices)
    {
        expectMatchesOracle(matrix, 0.5F);
    }
}

TEST(LinearAssignmentOracleTests, MatchesOracleWhenMultipleOptimalSolutionsExist)
{
    const LinearAssignment::CostMatrix matrix{
        {0.2F, 0.2F, 0.9F},
        {0.2F, 0.2F, 0.9F},
        {0.9F, 0.9F, 0.1F}
    };

    expectMatchesOracle(matrix, 0.5F);
}

TEST(LinearAssignmentOracleTests, MatchesOracleWhenSomeRowsCannotBeAssigned)
{
    const LinearAssignment::CostMatrix matrix{
        {0.8F, 0.9F, 0.7F},
        {0.1F, 0.9F, 0.8F},
        {0.9F, 0.2F, 0.9F},
        {0.9F, 0.9F, 0.9F}
    };

    expectMatchesOracle(matrix, 0.5F);
}

TEST(LinearAssignmentOracleTests, MatchesOracleAtZeroThreshold)
{
    const LinearAssignment::CostMatrix matrix{
        {0.0F, 0.1F},
        {0.1F, 0.0F}
    };

    expectMatchesOracle(matrix, 0.0F);
}

TEST(
    LinearAssignmentOracleTests,
    MatchesBruteForceObjectiveForGeneratedMatrices)
{
    std::mt19937 generator{0x5EED1234U};

    constexpr float thresholds[]{
        0.0F,
        0.25F,
        0.5F,
        0.75F,
        1.0F
    };

    constexpr float costValues[]{
        0.0F,
        0.1F,
        0.25F,
        0.5F,
        0.75F,
        1.0F,
        1.25F
    };

    std::uniform_int_distribution<int> dimensionDistribution{1, 4};

    std::uniform_int_distribution<int> costDistribution{
        0,
        static_cast<int>(std::size(costValues)) - 1
    };

    for (std::size_t testCase = 0U; testCase < 1000U; ++testCase)
    {
        const auto rowCount = static_cast<std::size_t>(
            dimensionDistribution(generator));

        const auto columnCount = static_cast<std::size_t>(
            dimensionDistribution(generator));

        LinearAssignment::CostMatrix matrix(
            rowCount,
            std::vector<float>(columnCount));

        for (auto& row : matrix)
        {
            for (auto& cost : row)
            {
                cost = costValues[costDistribution(generator)];
            }
        }

        for (const float threshold : thresholds)
        {
            SCOPED_TRACE(
                "testCase=" + std::to_string(testCase) +
                ", rows=" + std::to_string(rowCount) +
                ", columns=" + std::to_string(columnCount) +
                ", threshold=" + std::to_string(threshold));

            expectMatchesOracle(matrix, threshold);
        }
    }
}

} // namespace
} // namespace PersonTracker
