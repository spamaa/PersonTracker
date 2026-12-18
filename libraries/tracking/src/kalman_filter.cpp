
#include "person_tracker/kalman_filter.h"

#include <Eigen/Cholesky>

#include <cmath>
#include <stdexcept>

namespace PersonTracker
{

KalmanFilter::State KalmanFilter::initiate(
    const Measurement& measurement,
    StateCovariance& covariance
) const
{
    if (!measurement.allFinite() ||
        measurement(3) <= 0.0F)
    {
        throw std::invalid_argument(
            "Invalid Kalman filter measurement"
        );
    }

    const float height = measurement(3);

    State state = State::Zero();

    state.head<4>() = measurement;

    covariance = makeInitialCovariance(height);

    if (!covariance.allFinite())
    {
        throw std::invalid_argument(
            "Initial covariance contains non-finite values"
        );
    }

    return state;
}

void KalmanFilter::predict(
    State& state,
    StateCovariance& covariance
) const
{
    if (!state.allFinite() ||
        !covariance.allFinite() ||
        state(3) <= 0.0F)
    {
        throw std::invalid_argument(
            "Invalid Kalman filter state before prediction"
        );
    }

    const float height = state(3);

    const StateCovariance motionCovariance =
        makeMotionCovariance(height);

    StateCovariance motionMatrix =
        StateCovariance::Identity();

    motionMatrix.block<4, 4>(0, 4) =
        Eigen::Matrix4f::Identity();

    state = motionMatrix * state;

    covariance =
        motionMatrix * covariance * motionMatrix.transpose() +
        motionCovariance;

    covariance =
        (0.5F * (covariance + covariance.transpose())).eval();

    if (!state.allFinite() ||
        !covariance.allFinite() ||
        state(3) <= 0.0F)
    {
        throw std::runtime_error(
            "Kalman filter prediction produced invalid state"
        );
    }
}

KalmanFilter::StateCovariance
KalmanFilter::makeMotionCovariance(float height) const
{
    if (!std::isfinite(height) || height <= 0.0F)
    {
        throw std::invalid_argument(
            "Motion covariance height must be positive and finite"
        );
    }

    const float positionDeviation =
        POSITION_WEIGHT * height;

    const float velocityDeviation =
        VELOCITY_WEIGHT * height;

    StateCovariance covariance =
        StateCovariance::Zero();

    covariance.diagonal() <<
        positionDeviation * positionDeviation,
        positionDeviation * positionDeviation,
        MIN_ASPECT_POSITION * MIN_ASPECT_POSITION,
        positionDeviation * positionDeviation,
        velocityDeviation * velocityDeviation,
        velocityDeviation * velocityDeviation,
        MIN_ASPECT_VELOCITY * MIN_ASPECT_VELOCITY,
        velocityDeviation * velocityDeviation;

    if (!covariance.allFinite())
    {
        throw std::runtime_error(
            "Motion covariance contains non-finite values"
        );
    }

    return covariance;
}

KalmanFilter::StateCovariance
KalmanFilter::makeInitialCovariance(float height) const
{
    if (!std::isfinite(height) || height <= 0.0F)
    {
        throw std::invalid_argument(
            "Initial covariance height must be positive and finite"
        );
    }

    const float positionDeviation =
        2.0F * POSITION_WEIGHT * height;

    const float velocityDeviation =
        10.0F * VELOCITY_WEIGHT * height;

    StateCovariance covariance =
        StateCovariance::Zero();

    covariance.diagonal() <<
        positionDeviation * positionDeviation,
        positionDeviation * positionDeviation,
        1.0e-4F,
        positionDeviation * positionDeviation,
        velocityDeviation * velocityDeviation,
        velocityDeviation * velocityDeviation,
        1.0e-10F,
        velocityDeviation * velocityDeviation;

    if (!covariance.allFinite())
    {
        throw std::runtime_error(
            "Initial covariance contains non-finite values"
        );
    }

    return covariance;
}

void KalmanFilter::update(
    State& state,
    StateCovariance& covariance,
    const Measurement& measurement
) const
{
    if (!state.allFinite() ||
        !covariance.allFinite() ||
        !measurement.allFinite() ||
        state(3) <= 0.0F ||
        measurement(3) <= 0.0F)
    {
        throw std::invalid_argument(
            "Invalid Kalman filter state or measurement before update"
        );
    }

    const float height = state(3);

    ObservationMatrix observationMatrix =
        ObservationMatrix::Zero();

    observationMatrix.block<4, 4>(0, 0) =
        Eigen::Matrix4f::Identity();

    const Measurement projectedMean =
        observationMatrix * state;

    const MeasurementCovariance measurementCovariance =
        makeMeasurementCovariance(height);

    const MeasurementCovariance projectedCovariance =
        observationMatrix * covariance *
        observationMatrix.transpose() +
        measurementCovariance;

    const Eigen::Matrix<float, 8, 4> covarianceProjection =
        covariance * observationMatrix.transpose();

    const Eigen::LDLT<MeasurementCovariance> decomposition(
        projectedCovariance
    );

    if (decomposition.info() != Eigen::Success ||
        !decomposition.isPositive())
    {
        throw std::runtime_error(
            "Kalman filter covariance decomposition failed"
        );
    }

    const Eigen::Matrix<float, 8, 4> kalmanGain =
        decomposition.solve(
            covarianceProjection.transpose()
        ).transpose();

    if (!kalmanGain.allFinite())
    {
        throw std::runtime_error(
            "Kalman gain contains non-finite values"
        );
    }

    const Measurement innovation =
        measurement - projectedMean;

    state += kalmanGain * innovation;

    const StateCovariance identity =
        StateCovariance::Identity();

    const StateCovariance residual =
        identity - kalmanGain * observationMatrix;

    covariance =
        residual * covariance * residual.transpose() +
        kalmanGain * measurementCovariance *
        kalmanGain.transpose();

    covariance =
        (0.5F * (covariance + covariance.transpose())).eval();

    if (!state.allFinite() ||
        !covariance.allFinite() ||
        state(3) <= 0.0F)
    {
        throw std::runtime_error(
            "Kalman filter update produced invalid state"
        );
    }
}

KalmanFilter::MeasurementCovariance
KalmanFilter::makeMeasurementCovariance(float height) const
{
    if (!std::isfinite(height) || height <= 0.0F)
    {
        throw std::invalid_argument(
            "Measurement covariance height must be positive and finite"
        );
    }

    const float positionDeviation =
        POSITION_WEIGHT * height;

    MeasurementCovariance covariance =
        MeasurementCovariance::Zero();

    covariance.diagonal() <<
        positionDeviation * positionDeviation,
        positionDeviation * positionDeviation,
        1.0e-2F,
        positionDeviation * positionDeviation;

    if (!covariance.allFinite())
    {
        throw std::runtime_error(
            "Measurement covariance contains non-finite values"
        );
    }

    return covariance;
}

} // namespace PersonTracker
