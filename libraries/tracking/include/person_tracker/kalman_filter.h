#pragma once

#include <Eigen/Core>

namespace PersonTracker
{

class KalmanFilter
{
public:
    using State = Eigen::Matrix<float, 8, 1>;
    using Measurement = Eigen::Matrix<float, 4, 1>;

    using StateCovariance = Eigen::Matrix<float, 8, 8>;
    using MeasurementCovariance = Eigen::Matrix<float, 4, 4>;

    using ObservationMatrix = Eigen::Matrix<float, 4, 8>;

    [[nodiscard]] State initiate(
        const Measurement& measurement,
        StateCovariance& covariance
    ) const;

    void predict(
        State& state,
        StateCovariance& covariance
    ) const;
	
	void update(
		State& state,
		StateCovariance& covariance,
		const Measurement& measurement
	) const;	

private:
    static constexpr float POSITION_WEIGHT = 1.0F / 20.0F;
    static constexpr float VELOCITY_WEIGHT = 1.0F / 160.0F;

    static constexpr float MIN_ASPECT_POSITION = 1.0e-2F;
    static constexpr float MIN_ASPECT_VELOCITY = 1.0e-5F;

    [[nodiscard]] StateCovariance makeMotionCovariance(
        float height
    ) const;

    [[nodiscard]] StateCovariance makeInitialCovariance(
        float height
    ) const;
	
	[[nodiscard]] MeasurementCovariance makeMeasurementCovariance(
		float height
	) const;	
};

} // namespace PersonTracker