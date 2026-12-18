
#include "person_tracker/byte_tracker.h"
#include "person_tracker/box_utils.h"

#include <algorithm>
#include <limits>
#include <vector>
#include <cmath>

namespace PersonTracker
{

void ByteTracker::reset() noexcept
{
    m_tracks.clear();
    m_nextTrackId = 1;
    m_frameId = 0;
}

ByteTracker::Tracklet ByteTracker::createTracklet(
    const Detection& detection)
{
    Tracklet tracklet;

    tracklet.id = m_nextTrackId++;

    tracklet.mean = m_kalmanFilter.initiate(
        toMeasurement(detection.box),
        tracklet.covariance
    );

    tracklet.confidence = detection.confidence;

    tracklet.age = 1;
    tracklet.hits = 1;
    tracklet.timeSinceUpdate = 0;

    // Tracki utworzone w pierwszej klatce są od razu aktywne.
    tracklet.isActivated = (m_frameId == 1);
    tracklet.status = TrackStatus::Tracked;

    return tracklet;
}

void ByteTracker::updateTracklet(
    Tracklet& tracklet,
    const Detection& detection)
{
    const auto measurement = toMeasurement(detection.box);

    m_kalmanFilter.update(
        tracklet.mean,
        tracklet.covariance,
        measurement
    );

    tracklet.confidence = detection.confidence;

    ++tracklet.hits;
    tracklet.timeSinceUpdate = 0;

    tracklet.isActivated = true;
    tracklet.status = TrackStatus::Tracked;
}

void ByteTracker::predictTracks()
{
    for (auto& track : m_tracks)
    {
        if (track.status == TrackStatus::Removed)
        {
            continue;
        }

        if (track.status == TrackStatus::Lost)
        {
            // Track utracony nie powinien dalej zmniejszać
            // przewidywanej wysokości bounding boxa.
            track.mean(7) = 0.0F;
        }

        m_kalmanFilter.predict(
            track.mean,
            track.covariance
        );

        ++track.age;
        ++track.timeSinceUpdate;
    }
}

Track ByteTracker::toPublicTrack(
    const Tracklet& tracklet) const
{
    const BoxMeasurement measurement = tracklet.mean.head<4>();

    Track track;

    track.id = tracklet.id;
    track.box = toBoundingBox(measurement);
    track.confidence = tracklet.confidence;

    track.age = tracklet.age;
    track.hits = tracklet.hits;
    track.timeSinceUpdate = tracklet.timeSinceUpdate;
    track.isActivated = tracklet.isActivated;

    track.status = (tracklet.status == TrackStatus::Lost)
        ? PersonTracker::TrackStatus::Lost
        : PersonTracker::TrackStatus::Tracked;

    return track;
}

std::vector<std::size_t> ByteTracker::selectDetectionIndices(
    const std::vector<Detection>& detections,
    float minConfidence,
    float maxConfidence) const
{
    std::vector<std::size_t> indices;
    indices.reserve(detections.size());

    // Przedział: [minConfidence, maxConfidence).
    for (std::size_t i = 0; i < detections.size(); ++i)
    {
        const float confidence = detections[i].confidence;

        if (confidence >= minConfidence &&
            confidence < maxConfidence)
        {
            indices.push_back(i);
        }
    }

    return indices;
}

DetectionMatcher::Matches ByteTracker::matchTracklets(
    const std::vector<std::size_t>& trackIndices,
    const std::vector<Detection>& detections,
    const std::vector<std::size_t>& detectionIndices,
    float costThreshold,
    bool useScoreFusion) const
{
    std::vector<Track> tracks;
    tracks.reserve(trackIndices.size());

    for (const std::size_t index : trackIndices)
    {
        tracks.push_back(toPublicTrack(m_tracks.at(index)));
    }

    std::vector<Detection> selectedDetections;
    selectedDetections.reserve(detectionIndices.size());

    for (const std::size_t index : detectionIndices)
    {
        selectedDetections.push_back(detections.at(index));
    }

    const auto localMatches = m_matcher.match(
        tracks,
        selectedDetections,
        costThreshold,
        useScoreFusion
    );

    DetectionMatcher::Matches matches;
    matches.reserve(localMatches.size());

    // Przekształcenie indeksów lokalnych na indeksy oryginalnych wektorów.
    for (const auto& [trackIndex, detectionIndex] : localMatches)
    {
        matches.emplace_back(
            trackIndices.at(trackIndex),
            detectionIndices.at(detectionIndex)
        );
    }

    return matches;
}

void ByteTracker::markTrackLost(Tracklet& tracklet)
{
    if (tracklet.status == TrackStatus::Tracked)
    {
        tracklet.status = TrackStatus::Lost;
    }
}

void ByteTracker::removeExpiredTracks()
{
    for (auto& track : m_tracks)
    {
        if (track.status == TrackStatus::Lost &&
            track.timeSinceUpdate > MAX_TIME_LOST)
        {
            track.status = TrackStatus::Removed;
        }
    }

    std::erase_if(
        m_tracks,
        [](const Tracklet& track)
        {
            return track.status == TrackStatus::Removed;
        }
    );
}

void ByteTracker::createNewTracks(
    const std::vector<Detection>& detections,
    const std::vector<std::size_t>& detectionIndices)
{
    for (const std::size_t index : detectionIndices)
    {
        const Detection& detection = detections.at(index);

        if (detection.confidence < NEW_TRACK_THRESHOLD)
        {
            continue;
        }

        m_tracks.push_back(createTracklet(detection));
    }
}

std::vector<Track> ByteTracker::collectOutputTracks() const
{
    std::vector<Track> output;
    output.reserve(m_tracks.size());

    for (const auto& tracklet : m_tracks)
    {
        if (tracklet.status == TrackStatus::Removed ||
            !tracklet.isActivated)
        {
            continue;
        }

        output.push_back(toPublicTrack(tracklet));
    }

    return output;
}

std::vector<Track> ByteTracker::update(
    const std::vector<Detection>& detections)
{
    ++m_frameId;

    // 1. Predykcja tracków.
    predictTracks();

    // 2. Podział detekcji według confidence.
	const auto highConfidenceIndices = selectDetectionIndices(
		detections,
		std::nextafter(HIGH_CONFIDENCE_THRESHOLD,
					   std::numeric_limits<float>::infinity()),
		std::numeric_limits<float>::max());

	const auto lowConfidenceIndices = selectDetectionIndices(
		detections,
		std::nextafter(LOW_CONFIDENCE_THRESHOLD,
					   std::numeric_limits<float>::infinity()),
		HIGH_CONFIDENCE_THRESHOLD);	
	
    // 3. Podział tracków na aktywne i niepotwierdzone.
    std::vector<std::size_t> trackedIndices;
    std::vector<std::size_t> unconfirmedIndices;

    for (std::size_t i = 0; i < m_tracks.size(); ++i)
    {
        const auto& track = m_tracks[i];

        if (track.status != TrackStatus::Tracked)
        {
            continue;
        }

        if (track.isActivated)
        {
            trackedIndices.push_back(i);
        }
        else
        {
            unconfirmedIndices.push_back(i);
        }
    }

    // Do pierwszego dopasowania dołączamy również tracki utracone.
    std::vector<std::size_t> associationPool = trackedIndices;

    for (std::size_t i = 0; i < m_tracks.size(); ++i)
    {
        if (m_tracks[i].status == TrackStatus::Lost)
        {
            associationPool.push_back(i);
        }
    }

    // 4. Pierwsze dopasowanie: tracki + detekcje wysokiej pewności.
    const auto firstMatches = matchTracklets(
        associationPool,
        detections,
        highConfidenceIndices,
        FIRST_MATCH_THRESHOLD,
        true
    );

    std::vector<bool> matchedTracks(m_tracks.size(), false);
    std::vector<bool> matchedDetections(detections.size(), false);

    for (const auto& [trackIndex, detectionIndex] : firstMatches)
    {
        updateTracklet(
            m_tracks.at(trackIndex),
            detections.at(detectionIndex)
        );

        matchedTracks.at(trackIndex) = true;
        matchedDetections.at(detectionIndex) = true;
    }

    // 5. Drugie dopasowanie: niedopasowane aktywne tracki
    // do detekcji o niskiej pewności.
    std::vector<std::size_t> unmatchedTrackedIndices;

    for (const std::size_t index : trackedIndices)
    {
        if (!matchedTracks[index])
        {
            unmatchedTrackedIndices.push_back(index);
        }
    }

    const auto secondMatches = matchTracklets(
        unmatchedTrackedIndices,
        detections,
        lowConfidenceIndices,
        SECOND_MATCH_THRESHOLD,
        false
    );

    for (const auto& [trackIndex, detectionIndex] : secondMatches)
    {
        updateTracklet(
            m_tracks.at(trackIndex),
            detections.at(detectionIndex)
        );

        matchedTracks.at(trackIndex) = true;
        matchedDetections.at(detectionIndex) = true;
    }

    // Aktywne tracki, których nie udało się dopasować,
    // przechodzą do stanu Lost.
    for (const std::size_t index : trackedIndices)
    {
        if (!matchedTracks[index])
        {
            markTrackLost(m_tracks[index]);
        }
    }

    // 6. Dopasowanie tracków niepotwierdzonych do pozostałych
    // detekcji o wysokiej pewności.
    std::vector<std::size_t> remainingHighConfidenceIndices;

    for (const std::size_t index : highConfidenceIndices)
    {
        if (!matchedDetections[index])
        {
            remainingHighConfidenceIndices.push_back(index);
        }
    }

    const auto unconfirmedMatches = matchTracklets(
        unconfirmedIndices,
        detections,
        remainingHighConfidenceIndices,
        UNCONFIRMED_MATCH_THRESHOLD,
        true
    );

    for (const auto& [trackIndex, detectionIndex] : unconfirmedMatches)
    {
        updateTracklet(
            m_tracks.at(trackIndex),
            detections.at(detectionIndex)
        );

        matchedTracks.at(trackIndex) = true;
        matchedDetections.at(detectionIndex) = true;
    }

    // Niepotwierdzone tracki, które nie znalazły dopasowania,
    // zostają usunięte.
    for (const std::size_t index : unconfirmedIndices)
    {
        if (!matchedTracks[index])
        {
            m_tracks[index].status = TrackStatus::Removed;
        }
    }

    // 7. Pozostałe detekcje wysokiej pewności mogą utworzyć nowe tracki.
    remainingHighConfidenceIndices.clear();

    for (const std::size_t index : highConfidenceIndices)
    {
        if (!matchedDetections[index])
        {
            remainingHighConfidenceIndices.push_back(index);
        }
    }

    // 8. Usunięcie tracków, które zbyt długo pozostają utracone.
    removeExpiredTracks();

    // 9. Inicjalizacja nowych tracków.
    createNewTracks(
        detections,
        remainingHighConfidenceIndices
    );

    // 10. Usunięcie zduplikowanych tracków.
    removeDuplicateTracks();

    // 11. Zwrócenie aktywnych tracków.
    return collectOutputTracks();
}

void ByteTracker::removeDuplicateTracks()
{
    std::vector<std::size_t> sortedIndices(m_tracks.size());

    for (std::size_t i = 0; i < sortedIndices.size(); ++i)
    {
        sortedIndices[i] = i;
    }

    // Najpierw rozpatrujemy najstarsze tracki.
    // Przy jednakowym wieku Lost ma pierwszeństwo przed Tracked.
    std::stable_sort(
        sortedIndices.begin(),
        sortedIndices.end(),
        [this](std::size_t lhs, std::size_t rhs)
        {
            const auto& left = m_tracks[lhs];
            const auto& right = m_tracks[rhs];

            if (left.age != right.age)
            {
                return left.age > right.age;
            }

            const bool leftIsLost =
                left.status == TrackStatus::Lost;

            const bool rightIsLost =
                right.status == TrackStatus::Lost;

            if (leftIsLost != rightIsLost)
            {
                return leftIsLost;
            }

            return lhs < rhs;
        }
    );

    std::vector<bool> tracksToRemove(m_tracks.size(), false);
    std::vector<std::size_t> keptIndices;
    keptIndices.reserve(m_tracks.size());

    for (const std::size_t candidateIndex : sortedIndices)
    {
        const auto& candidate = m_tracks[candidateIndex];

        if (candidate.status != TrackStatus::Tracked &&
            candidate.status != TrackStatus::Lost)
        {
            continue;
        }

        bool isDuplicate = false;

        for (const std::size_t keptIndex : keptIndices)
        {
            const auto& kept = m_tracks[keptIndex];

            // Porównujemy wyłącznie tracki o przeciwnych statusach.
            if (candidate.status == kept.status)
            {
                continue;
            }

            const float iou = intersectionOverUnion(
                toBoundingBox(candidate.mean.head<4>()),
                toBoundingBox(kept.mean.head<4>())
            );

            if (iou > DUPLICATE_IOU_THRESHOLD)
            {
                isDuplicate = true;
                break;
            }
        }

        if (isDuplicate)
        {
            tracksToRemove[candidateIndex] = true;
        }
        else
        {
            keptIndices.push_back(candidateIndex);
        }
    }

    // Usuwamy tracki dopiero po zakończeniu porównań.
    for (std::size_t i = 0; i < m_tracks.size(); ++i)
    {
        if (tracksToRemove[i])
        {
            m_tracks[i].status = TrackStatus::Removed;
        }
    }

    std::erase_if(
        m_tracks,
        [](const Tracklet& track)
        {
            return track.status == TrackStatus::Removed;
        }
    );
}

} // namespace PersonTracker
