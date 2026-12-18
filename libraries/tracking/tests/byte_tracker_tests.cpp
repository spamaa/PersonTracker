
#include "person_tracker/byte_tracker.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace PersonTracker
{
namespace
{

Detection makeDetection(
    float x,
    float y,
    float width,
    float height,
    float confidence)
{
    Detection detection;
    detection.box = cv::Rect2f(x, y, width, height);
    detection.confidence = confidence;
    return detection;
}

TEST(ByteTrackerTests, CreatesTrackFromFirstDetection)
{
    ByteTracker tracker;

    const std::vector<Detection> detections{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto tracks = tracker.update(detections);

    ASSERT_EQ(tracks.size(), 1U);
    EXPECT_EQ(tracks[0].id, 1);
    EXPECT_FLOAT_EQ(tracks[0].confidence, 0.9F);
    EXPECT_EQ(tracks[0].hits, 1);
    EXPECT_EQ(tracks[0].age, 1);
    EXPECT_EQ(tracks[0].timeSinceUpdate, 0);
    EXPECT_TRUE(tracks[0].isActivated);
}

TEST(ByteTrackerTests, KeepsTrackIdAcrossFrames)
{
    ByteTracker tracker;

    const std::vector<Detection> firstFrame{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto firstTracks = tracker.update(firstFrame);

    ASSERT_EQ(firstTracks.size(), 1U);
    const int originalId = firstTracks[0].id;

    const std::vector<Detection> secondFrame{
        makeDetection(102.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto secondTracks = tracker.update(secondFrame);

    ASSERT_EQ(secondTracks.size(), 1U);
    EXPECT_EQ(secondTracks[0].id, originalId);
    EXPECT_EQ(secondTracks[0].hits, 2);
    EXPECT_EQ(secondTracks[0].timeSinceUpdate, 0);
}

TEST(ByteTrackerTests, OutputsLostTrackWithoutDetection)
{
    ByteTracker tracker;

    const std::vector<Detection> detections{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    ASSERT_EQ(tracker.update(detections).size(), 1U);

    const auto tracks = tracker.update({});

    ASSERT_EQ(tracks.size(), 1U);
    EXPECT_EQ(tracks[0].id, 1);
    EXPECT_EQ(tracks[0].status, TrackStatus::Lost);
    EXPECT_EQ(tracks[0].timeSinceUpdate, 1);
}

TEST(ByteTrackerTests, RecoversLostTrackWithSameId)
{
    ByteTracker tracker;

    const std::vector<Detection> firstFrame{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto firstTracks = tracker.update(firstFrame);

    ASSERT_EQ(firstTracks.size(), 1U);
    const int originalId = firstTracks[0].id;

    const auto lostTracks = tracker.update({});

    ASSERT_EQ(lostTracks.size(), 1U);
    EXPECT_EQ(lostTracks[0].status, TrackStatus::Lost);

    const std::vector<Detection> nextFrame{
        makeDetection(101.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto recoveredTracks = tracker.update(nextFrame);

    ASSERT_EQ(recoveredTracks.size(), 1U);
    EXPECT_EQ(recoveredTracks[0].id, originalId);
    EXPECT_EQ(recoveredTracks[0].status, TrackStatus::Tracked);
    EXPECT_EQ(recoveredTracks[0].hits, 2);
    EXPECT_EQ(recoveredTracks[0].timeSinceUpdate, 0);
}

TEST(ByteTrackerTests, RemovesTrackAfterMaxTimeLost)
{
    ByteTracker tracker;

    const std::vector<Detection> detections{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    ASSERT_EQ(tracker.update(detections).size(), 1U);

    // MAX_TIME_LOST wynosi 30.
    for (int i = 0; i < 30; ++i)
    {
        const auto tracks = tracker.update({});

        ASSERT_EQ(tracks.size(), 1U);
        EXPECT_EQ(tracks[0].status, TrackStatus::Lost);
    }

    // Po przekroczeniu MAX_TIME_LOST track zostaje usunięty.
    EXPECT_TRUE(tracker.update({}).empty());

    // Nowy track zostaje utworzony, ale nie jest jeszcze aktywny.
    EXPECT_TRUE(tracker.update(detections).empty());

    // Kolejna detekcja potwierdza nowy track.
    const auto tracks = tracker.update(detections);

    ASSERT_EQ(tracks.size(), 1U);
    EXPECT_EQ(tracks[0].id, 2);
    EXPECT_EQ(tracks[0].hits, 2);
    EXPECT_EQ(tracks[0].status, TrackStatus::Tracked);
    EXPECT_TRUE(tracks[0].isActivated);
}

TEST(ByteTrackerTests, DoesNotCreateTrackBelowNewTrackThreshold)
{
    ByteTracker tracker;

    const std::vector<Detection> detections{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.5F)
    };

    const auto tracks = tracker.update(detections);

    EXPECT_TRUE(tracks.empty());
}

TEST(ByteTrackerTests, ResetClearsTracksAndRestartsIds)
{
    ByteTracker tracker;

    const std::vector<Detection> detections{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto firstTracks = tracker.update(detections);

    ASSERT_EQ(firstTracks.size(), 1U);
    EXPECT_EQ(firstTracks[0].id, 1);

    tracker.reset();

    const auto tracksAfterReset = tracker.update(detections);

    ASSERT_EQ(tracksAfterReset.size(), 1U);
    EXPECT_EQ(tracksAfterReset[0].id, 1);
}

TEST(ByteTrackerTests, TracksMultipleObjectsIndependently)
{
    ByteTracker tracker;

    const std::vector<Detection> firstFrame{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F),
        makeDetection(400.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto firstTracks = tracker.update(firstFrame);

    ASSERT_EQ(firstTracks.size(), 2U);

    const int firstId = firstTracks[0].id;
    const int secondId = firstTracks[1].id;

    EXPECT_NE(firstId, secondId);

    const std::vector<Detection> secondFrame{
        makeDetection(405.0F, 100.0F, 50.0F, 100.0F, 0.9F),
        makeDetection(105.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto secondTracks = tracker.update(secondFrame);

    ASSERT_EQ(secondTracks.size(), 2U);

    // Obiekt, który był pierwszy, przesunął się w prawo.
    // Kolejność detekcji została odwrócona.
    const auto firstObject = std::find_if(
        secondTracks.begin(),
        secondTracks.end(),
        [firstId](const Track& track)
        {
            return track.id == firstId;
        }
    );

    const auto secondObject = std::find_if(
        secondTracks.begin(),
        secondTracks.end(),
        [secondId](const Track& track)
        {
            return track.id == secondId;
        }
    );

    ASSERT_NE(firstObject, secondTracks.end());
    ASSERT_NE(secondObject, secondTracks.end());

    EXPECT_GT(firstObject->box.x, 100.0F);
    EXPECT_GT(secondObject->box.x, 400.0F);

    EXPECT_EQ(firstObject->hits, 2);
    EXPECT_EQ(secondObject->hits, 2);
}

TEST(ByteTrackerTests, LostTrackWithNegativeHeightVelocityRemainsValid)
{
    ByteTracker tracker;

    const std::vector<Detection> detections{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto firstTracks = tracker.update(detections);

    ASSERT_EQ(firstTracks.size(), 1U);

    const int originalId = firstTracks[0].id;

    // Track przechodzi w stan Lost.
    const auto lostTracks = tracker.update({});

    ASSERT_EQ(lostTracks.size(), 1U);
    EXPECT_EQ(lostTracks[0].status, TrackStatus::Lost);

    // Kolejne puste klatki wymuszają predykcję tracku Lost.
    for (int i = 0; i < 5; ++i)
    {
        const auto tracks = tracker.update({});

        ASSERT_EQ(tracks.size(), 1U);
        EXPECT_EQ(tracks[0].status, TrackStatus::Lost);
    }

    // Odzyskanie tracku.
    const std::vector<Detection> recoveryDetections{
        makeDetection(105.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto recoveredTracks = tracker.update(recoveryDetections);

    ASSERT_EQ(recoveredTracks.size(), 1U);
    EXPECT_EQ(recoveredTracks[0].id, originalId);

    EXPECT_GT(recoveredTracks[0].box.width, 0.0F);
    EXPECT_GT(recoveredTracks[0].box.height, 0.0F);
    EXPECT_TRUE(std::isfinite(recoveredTracks[0].box.height));
}

TEST(ByteTrackerTests, RemovesOverlappingTrackedAndLostTracks)
{
    ByteTracker tracker;

    const std::vector<Detection> firstFrame{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F),
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto firstTracks = tracker.update(firstFrame);

    ASSERT_EQ(firstTracks.size(), 2U);

    const int firstId = firstTracks[0].id;
    const int secondId = firstTracks[1].id;

    const std::vector<Detection> secondFrame{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto secondTracks = tracker.update(secondFrame);

    ASSERT_EQ(secondTracks.size(), 1U);

    // Przy identycznym wieku Lost ma pierwszeństwo.
    // Tracked zostaje usunięty.
    EXPECT_EQ(secondTracks[0].id, secondId);
    EXPECT_EQ(secondTracks[0].status, TrackStatus::Lost);
    EXPECT_NE(secondTracks[0].id, firstId);
}

TEST(ByteTrackerTests, KeepsMultipleLostTracksWhenNoTrackedDuplicateExists)
{
    ByteTracker tracker;

    const std::vector<Detection> firstFrame{
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F),
        makeDetection(100.0F, 100.0F, 50.0F, 100.0F, 0.9F)
    };

    const auto firstTracks = tracker.update(firstFrame);

    ASSERT_EQ(firstTracks.size(), 2U);

    const auto lostTracks = tracker.update({});

    ASSERT_EQ(lostTracks.size(), 2U);

    EXPECT_EQ(lostTracks[0].status, TrackStatus::Lost);
    EXPECT_EQ(lostTracks[1].status, TrackStatus::Lost);

    EXPECT_NE(lostTracks[0].id, lostTracks[1].id);
}


std::vector<Track> runDuplicateThresholdScenario(float secondX)
{
    ByteTracker tracker;

    const std::vector<Detection> firstFrame{
        makeDetection(100.0F, 100.0F, 37.0F, 100.0F, 0.9F),
        makeDetection(secondX, 100.0F, 37.0F, 100.0F, 0.9F)
    };

    // Tworzymy dwa tracki o jednakowym wieku.
    static_cast<void>(tracker.update(firstFrame));

    // Pierwszy track zostaje dopasowany, drugi przechodzi do Lost.
    return tracker.update({
        makeDetection(100.0F, 100.0F, 37.0F, 100.0F, 0.9F)
    });
}

TEST(ByteTrackerTests, KeepsOlderTrackWhenRemovingDuplicates)
{
    ByteTracker tracker;

    const Detection olderDetection =
        makeDetection(100.0F, 100.0F, 37.0F, 100.0F, 0.9F);

    // Klatka 1: utworzenie starszego tracka.
    const auto firstTracks = tracker.update({ olderDetection });

    ASSERT_EQ(firstTracks.size(), 1U);

    const int olderTrackId = firstTracks[0].id;

    // Klatka 2: utworzenie młodszego tracka w innym miejscu.
    static_cast<void>(tracker.update({
        olderDetection,
        makeDetection(200.0F, 100.0F, 37.0F, 100.0F, 0.9F)
    }));

    // Klatka 3: potwierdzenie młodszego tracka.
    const auto thirdFrameTracks = tracker.update({
        olderDetection,
        makeDetection(200.0F, 100.0F, 37.0F, 100.0F, 0.9F)
    });

    ASSERT_EQ(thirdFrameTracks.size(), 2U);

    // Przesuwamy młodszy track w kierunku starszego.
    // Oba tracki pozostają Tracked.
    for (int x = 197; x >= 104; x -= 3)
    {
        static_cast<void>(tracker.update({
            olderDetection,
            makeDetection(
                static_cast<float>(x),
                100.0F,
                37.0F,
                100.0F,
                0.9F
            )
        }));
    }

    // Końcowe położenie: tracki mają IoU powyżej 0.85.
    const Detection youngerDetection =
        makeDetection(102.0F, 100.0F, 37.0F, 100.0F, 0.9F);

    // Stabilizujemy położenie młodszego tracka.
    for (int i = 0; i < 3; ++i)
    {
        static_cast<void>(tracker.update({
            olderDetection,
            youngerDetection
        }));
    }

    // Pozostawiamy tylko starszy obiekt.
    // Jeden track będzie Tracked, drugi Lost.
    const auto finalTracks = tracker.update({ olderDetection });

    ASSERT_EQ(finalTracks.size(), 1U);

    // Niezależnie od statusu starszy track musi pozostać.
    EXPECT_EQ(finalTracks[0].id, olderTrackId);
}

TEST(ByteTrackerTests, KeepsTracksWhenDuplicateIoUEqualsThreshold)
{
    // IoU = 34 / 40 = 0.85.
    const auto tracks = runDuplicateThresholdScenario(103.0F);

    EXPECT_EQ(tracks.size(), 2U);
}

TEST(ByteTrackerTests, KeepsTracksWhenDuplicateIoUIsBelowThreshold)
{
    // IoU = 33 / 41, czyli około 0.8049.
    const auto tracks = runDuplicateThresholdScenario(104.0F);

    EXPECT_EQ(tracks.size(), 2U);
}

TEST(ByteTrackerTests, RemovesTracksWhenDuplicateIoUExceedsThreshold)
{
    // IoU = 35 / 39, czyli około 0.8974.
    const auto tracks = runDuplicateThresholdScenario(102.0F);

    ASSERT_EQ(tracks.size(), 1U);

    // Przy jednakowym wieku Lost ma pierwszeństwo.
    EXPECT_EQ(tracks[0].id, 2);
    EXPECT_EQ(tracks[0].status, TrackStatus::Lost);
}


} // namespace
} // namespace PersonTracker
