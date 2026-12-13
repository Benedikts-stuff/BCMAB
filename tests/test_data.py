"""Invariants of the pre-processed Facebook ad-campaign data."""
import unittest

from experiment.data.process_data import FEATURE_COLUMNS, SCALED_COLUMNS, load_facebook_data


class FacebookDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_facebook_data()

    def test_rows_and_campaigns(self):
        df = self.data.df
        self.assertEqual(len(df), 761)
        self.assertEqual(df["campaign_id"].value_counts().sort_index().to_dict(), {916: 54, 936: 464, 1178: 243})

    def test_scaled_columns_lie_in_unit_interval(self):
        for column in SCALED_COLUMNS:
            with self.subTest(column=column):
                self.assertAlmostEqual(self.data.df[column].min(), 0.0)
                self.assertAlmostEqual(self.data.df[column].max(), 1.0)

    def test_kde_covers_all_context_features(self):
        kde = self.data.get_kde()
        self.assertEqual(kde.dataset.shape, (len(FEATURE_COLUMNS), 761))
        self.assertAlmostEqual(kde.weights.sum(), 1.0)

    def test_one_gp_per_campaign(self):
        self.assertEqual(len(self.data.train_gp_models_reward()), 3)
        self.assertEqual(len(self.data.train_gp_models_cost()), 3)


if __name__ == "__main__":
    unittest.main()
