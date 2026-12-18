#pragma once

#include "person_tracker/detection.h"
#include "person_tracker/track.h"
#include "person_tracker/kalman_filter.h"
#include "person_tracker/detection_matcher.h"

#include <cstddef>
#include <vector>

namespace PersonTracker
{

class ByteTracker
{
public:
    ByteTracker() = default;

    [[nodiscard]] std::vector<Track> update(
        const std::vector<Detection>& detections
    );

    void reset() noexcept;

private:
    enum class TrackStatus
    {
        Tracked,
        Lost,
        Removed
    };

    struct Tracklet
    {
        int id = 0;

        KalmanFilter::State mean =
            KalmanFilter::State::Zero();

        KalmanFilter::StateCovariance covariance =
            KalmanFilter::StateCovariance::Zero();

        float confidence = 0.0F;

        int age = 0;
        int hits = 0;
        int timeSinceUpdate = 0;

        bool isActivated = false;

        TrackStatus status = TrackStatus::Tracked;
    };

    // Configuration
    static constexpr int MAX_TIME_LOST = 30;

    static constexpr float HIGH_CONFIDENCE_THRESHOLD = 0.5F;
    static constexpr float LOW_CONFIDENCE_THRESHOLD = 0.1F;
    static constexpr float NEW_TRACK_THRESHOLD = 0.6F;

	static constexpr float FIRST_MATCH_THRESHOLD = 0.8F;
	static constexpr float SECOND_MATCH_THRESHOLD = 0.5F;
	static constexpr float UNCONFIRMED_MATCH_THRESHOLD = 0.7F;
	
	static constexpr float DUPLICATE_IOU_THRESHOLD = 0.85F;

    // State
    KalmanFilter m_kalmanFilter;
    DetectionMatcher m_matcher;

    std::vector<Tracklet> m_tracks;

    int m_nextTrackId = 1;
    int m_frameId = 0;

    // Track initialization and updates
    [[nodiscard]] Tracklet createTracklet(
        const Detection& detection
    );

    void updateTracklet(
        Tracklet& tracklet,
        const Detection& detection
    );

    void predictTracks();

    // Detection selection and matching
    [[nodiscard]] std::vector<std::size_t> selectDetectionIndices(
        const std::vector<Detection>& detections,
        float minConfidence,
        float maxConfidence
    ) const;

	[[nodiscard]] DetectionMatcher::Matches matchTracklets(
		const std::vector<std::size_t>& trackIndices,
		const std::vector<Detection>& detections,
		const std::vector<std::size_t>& detectionIndices,
		float costThreshold,
		bool useScoreFusion = false
	) const;

    // Track lifecycle
    void markTrackLost(Tracklet& tracklet);

    void removeExpiredTracks();

    void createNewTracks(
        const std::vector<Detection>& detections,
        const std::vector<std::size_t>& detectionIndices
    );
	
	void removeDuplicateTracks();

    // Output
    [[nodiscard]] Track toPublicTrack(
        const Tracklet& tracklet
    ) const;

    [[nodiscard]] std::vector<Track> collectOutputTracks() const;
	
};

} // namespace PersonTracker