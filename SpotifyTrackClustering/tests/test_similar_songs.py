from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils.cluster_prediction import (
    FEATURES,
    load_kmeans_predictor,
    predict_cluster,
    transform_raw_features,
)
from dashboard.utils.data_loader import get_tracks_with_labels
from dashboard.utils.similar_songs import (
    find_similar_songs,
    format_song_option,
    load_similarity_index,
)


class SimilarSongsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tracks, cls.transformed, cls.excluded_rows = load_similarity_index()

    def test_existing_pipeline_matches_saved_scaled_data(self) -> None:
        self.assertEqual(self.excluded_rows, 0)
        scaled = pd.read_csv(
            PROJECT_ROOT / "data/dataset_final_10ribu.csv"
        ).set_index("track_id")
        expected = scaled.loc[
            self.tracks["track_id"],
            list(FEATURES),
        ].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(self.transformed, expected, rtol=0, atol=0)

    def test_cluster_prediction_uses_the_shared_transform(self) -> None:
        model, pipeline = load_kmeans_predictor()
        track = self.tracks.iloc[0]
        raw = pd.DataFrame([track.loc[list(FEATURES)].to_dict()])
        transformed = transform_raw_features(raw, model, pipeline)
        features = {name: float(track[name]) for name in FEATURES}

        _, predicted_transform, _, distances = predict_cluster(features, model, pipeline)

        np.testing.assert_array_equal(predicted_transform.to_numpy(), transformed.to_numpy())
        self.assertEqual(len(distances), model.n_clusters)

    def test_results_are_sorted_exclude_selected_id_and_cross_cluster(self) -> None:
        tracks = pd.DataFrame(
            {
                "track_id": ["selected", "other-near", "same-title", "far"],
                "track_name": ["Shared title", "Shared title", "Shared title", "Far"],
                "artists": ["Artist A", "Artist B", "Artist C", "Artist D"],
                "label": [0, 1, 0, 1],
            }
        )
        vectors = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [1.0, 0.0]])

        results = find_similar_songs("selected", tracks, vectors, top_n=10)

        self.assertNotIn("selected", results["track_id"].tolist())
        self.assertEqual(results["track_id"].tolist()[0], "other-near")
        self.assertEqual(results["label"].iloc[0], 1)
        self.assertEqual(results["track_id"].nunique(), len(results))
        self.assertTrue(results["euclidean_distance"].is_monotonic_increasing)
        self.assertTrue(np.isfinite(results["euclidean_distance"]).all())
        self.assertEqual(len(results), 3)
        self.assertEqual((results["track_name"] == "Shared title").sum(), 2)

    def test_real_dataset_returns_at_most_ten_valid_recommendations(self) -> None:
        selected_id = str(self.tracks.iloc[0]["track_id"])
        results = find_similar_songs(selected_id, self.tracks, self.transformed)

        self.assertLessEqual(len(results), 10)
        self.assertNotIn(selected_id, results["track_id"].tolist())
        self.assertTrue(results["euclidean_distance"].is_monotonic_increasing)
        self.assertTrue(np.isfinite(results["euclidean_distance"]).all())

    def test_invalid_ids_and_features_are_excluded_from_the_cached_index(self) -> None:
        source_tracks = get_tracks_with_labels("K-Means").head(3).copy()
        source_tracks.iloc[1, source_tracks.columns.get_loc("track_id")] = None
        source_tracks.iloc[2, source_tracks.columns.get_loc("tempo")] = np.nan

        load_similarity_index.clear()
        try:
            with patch(
                "dashboard.utils.similar_songs.get_tracks_with_labels",
                return_value=source_tracks,
            ):
                valid_tracks, vectors, excluded_rows = load_similarity_index()
        finally:
            load_similarity_index.clear()

        self.assertEqual(excluded_rows, 2)
        self.assertEqual(len(valid_tracks), 1)
        self.assertEqual(vectors.shape, (1, len(FEATURES)))

    def test_search_label_contains_title_artist_and_track_id(self) -> None:
        track = pd.Series(
            {"track_name": "Shared title", "artists": "Artist B", "track_id": "track-123"}
        )
        label = format_song_option(track)

        self.assertIn("Shared title", label)
        self.assertIn("Artist B", label)
        self.assertIn("track-123", label)

    def test_track_ids_in_the_labeled_source_are_unique(self) -> None:
        source_tracks = get_tracks_with_labels("K-Means")
        self.assertIsNotNone(source_tracks)
        self.assertTrue(source_tracks["track_id"].is_unique)
        self.assertEqual(len(source_tracks), 10_000)


if __name__ == "__main__":
    unittest.main()
