
#include <gtest/gtest.h>

#include "person_tracker/kalman_filter.h"

#include <limits>
#include <stdexcept>

namespace PersonTracker
{

TEST(KalmanFilterTests, InitiateSetsMeasurementAndZeroVelocity)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    const auto state = filter.initiate(measurement, covariance);

    EXPECT_TRUE(state.head<4>().isApprox(measurement));
    EXPECT_TRUE(state.tail<4>().isZero());

    EXPECT_TRUE(covariance.allFinite());
    EXPECT_TRUE(covariance.isApprox(covariance.transpose()));
}

TEST(KalmanFilterTests, InitiateRejectsNonFiniteMeasurement)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F,
                   200.0F,
                   0.5F,
                   std::numeric_limits<float>::quiet_NaN();

    KalmanFilter::StateCovariance covariance;

    EXPECT_THROW(
        static_cast<void>(filter.initiate(measurement, covariance)),
        std::invalid_argument
    );
}

TEST(KalmanFilterTests, InitiateRejectsInfiniteMeasurement)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F,
                   200.0F,
                   std::numeric_limits<float>::infinity(),
                   180.0F;

    KalmanFilter::StateCovariance covariance;

    EXPECT_THROW(
        static_cast<void>(filter.initiate(measurement, covariance)),
        std::invalid_argument
    );
}

TEST(KalmanFilterTests, InitiateRejectsNonPositiveHeight)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F, 200.0F, 0.5F, 0.0F;

    KalmanFilter::StateCovariance covariance;

    EXPECT_THROW(
        static_cast<void>(filter.initiate(measurement, covariance)),
        std::invalid_argument
    );
}

TEST(KalmanFilterTests, PredictMovesStateAccordingToVelocity)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    auto state = filter.initiate(measurement, covariance);

    state(4) = 10.0F;
    state(5) = 5.0F;

    filter.predict(state, covariance);

    EXPECT_FLOAT_EQ(state(0), 110.0F);
    EXPECT_FLOAT_EQ(state(1), 205.0F);

    EXPECT_TRUE(state.allFinite());
    EXPECT_TRUE(covariance.allFinite());
    EXPECT_TRUE(covariance.isApprox(covariance.transpose(), 1.0e-5F));
}

TEST(KalmanFilterTests, PredictRejectsNonFiniteState)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    auto state = filter.initiate(measurement, covariance);

    state(0) = std::numeric_limits<float>::quiet_NaN();

    EXPECT_THROW(
        filter.predict(state, covariance),
        std::invalid_argument
    );
}

TEST(KalmanFilterTests, PredictRejectsNonFiniteCovariance)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    auto state = filter.initiate(measurement, covariance);

    covariance(0, 0) = std::numeric_limits<float>::infinity();

    EXPECT_THROW(
        filter.predict(state, covariance),
        std::invalid_argument
    );
}

TEST(KalmanFilterTests, PredictRejectsNonPositiveHeight)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    auto state = filter.initiate(measurement, covariance);

    state(3) = 0.0F;

    EXPECT_THROW(
        filter.predict(state, covariance),
        std::invalid_argument
    );
}

TEST(KalmanFilterTests, UpdateMovesEstimateTowardsMeasurement)
{
    KalmanFilter filter;

    KalmanFilter::Measurement initialMeasurement;
    initialMeasurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    auto state = filter.initiate(initialMeasurement, covariance);

    filter.predict(state, covariance);

    KalmanFilter::Measurement newMeasurement;
    newMeasurement << 120.0F, 200.0F, 0.5F, 180.0F;

    const auto covarianceBeforeUpdate = covariance;

    filter.update(state, covariance, newMeasurement);

    EXPECT_LT(covariance(0, 0), covarianceBeforeUpdate(0, 0));
    EXPECT_LT(covariance(1, 1), covarianceBeforeUpdate(1, 1));

    EXPECT_GT(state(0), 100.0F);
    EXPECT_LT(state(0), 120.0F);

    EXPECT_TRUE(state.allFinite());
    EXPECT_TRUE(covariance.allFinite());
    EXPECT_TRUE(covariance.isApprox(covariance.transpose(), 1.0e-5F));
}

TEST(KalmanFilterTests, UpdateRejectsNonFiniteMeasurement)
{
    KalmanFilter filter;

    KalmanFilter::Measurement initialMeasurement;
    initialMeasurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    auto state = filter.initiate(initialMeasurement, covariance);

    KalmanFilter::Measurement newMeasurement;
    newMeasurement << 120.0F,
                      200.0F,
                      0.5F,
                      std::numeric_limits<float>::quiet_NaN();

    EXPECT_THROW(
        filter.update(state, covariance, newMeasurement),
        std::invalid_argument
    );
}

TEST(KalmanFilterTests, UpdateRejectsNonPositiveMeasurementHeight)
{
    KalmanFilter filter;

    KalmanFilter::Measurement initialMeasurement;
    initialMeasurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    auto state = filter.initiate(initialMeasurement, covariance);

    KalmanFilter::Measurement newMeasurement;
    newMeasurement << 120.0F, 200.0F, 0.5F, 0.0F;

    EXPECT_THROW(
        filter.update(state, covariance, newMeasurement),
        std::invalid_argument
    );
}

TEST(KalmanFilterTests, UpdateRejectsNonFiniteState)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    auto state = filter.initiate(measurement, covariance);

    state(0) = std::numeric_limits<float>::infinity();

    EXPECT_THROW(
        filter.update(state, covariance, measurement),
        std::invalid_argument
    );
}

TEST(KalmanFilterTests, UpdateRejectsNonFiniteCovariance)
{
    KalmanFilter filter;

    KalmanFilter::Measurement measurement;
    measurement << 100.0F, 200.0F, 0.5F, 180.0F;

    KalmanFilter::StateCovariance covariance;

    auto state = filter.initiate(measurement, covariance);

    covariance(0, 0) = std::numeric_limits<float>::quiet_NaN();

    EXPECT_THROW(
        filter.update(state, covariance, measurement),
        std::invalid_argument
    );
}

} // namespace PersonTracker
