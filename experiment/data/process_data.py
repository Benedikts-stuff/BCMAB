"""Pre-processing of the Facebook ad-campaign dataset used by the real-world environment."""
from functools import lru_cache
from pathlib import Path
from typing import List, Union

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.preprocessing import MinMaxScaler

#: Cleaned subset of the Kaggle "Facebook ad campaign" data: 761 ad groups from 3 campaigns.
FACEBOOK_DATA_PATH = Path(__file__).resolve().parent / "facebook-ad-campaign-data.csv"

AGE = "age"
GENDER = "gender"
INTEREST1 = "interest1"
INTEREST2 = "interest2"
INTEREST3 = "interest3"
CLICKS = "clicks"
IMPRESSIONS = "impressions"
CTR = "CTR"
CPC = "CPC"
CAMPAIGN_ID = "campaign_id"
SPENT = "spent"
GENDER_M = "gender_M"
GENDER_F = "gender_F"

#: Context features in the order used by the KDE and the per-campaign GPs.
FEATURE_COLUMNS = [GENDER_M, AGE, INTEREST1, INTEREST2, INTEREST3]
#: Columns min-max scaled to [0, 1].
SCALED_COLUMNS = [AGE, INTEREST1, INTEREST2, INTEREST3, CPC]


class PreProcessData:
    """Loads the dataset and derives CTR, CPC and scaled context features.

    * ``CTR = clicks / impressions`` (the reward), ``CPC = spent / clicks`` (the cost, 0 without clicks)
    * age ranges such as ``"30-34"`` become their midpoint, gender is one-hot encoded
    * age, interests and CPC are min-max scaled to [0, 1]
    """

    def __init__(self, file_path: Union[str, Path] = FACEBOOK_DATA_PATH):
        if not Path(file_path).exists():
            raise FileNotFoundError(f"Data file '{file_path}' not found.")

        self.df = pd.read_csv(file_path)
        self.df = self.preprocess_context_data()

    @staticmethod
    def bin_age(age: str) -> float:
        """Midpoint of an age range such as ``"30-34"``."""
        start, end = map(int, age.split('-'))
        return (start + end) / 2

    def preprocess_context_data(self) -> pd.DataFrame:
        self.df[CTR] = self.df[CLICKS] / self.df[IMPRESSIONS]
        self.df[CPC] = np.where(self.df[CLICKS] == 0, 0, self.df[SPENT] / self.df[CLICKS])

        self.df[AGE] = self.df[AGE].apply(self.bin_age)

        stats = pd.get_dummies(self.df, columns=[GENDER], drop_first=False, dtype=int)

        scaler = MinMaxScaler()
        stats[SCALED_COLUMNS] = scaler.fit_transform(stats[SCALED_COLUMNS])
        return stats

    def get_kde(self) -> gaussian_kde:
        """Impression-weighted Gaussian KDE (bandwidth 0.15) over the context features."""
        feature_matrix = self.df[FEATURE_COLUMNS].values
        weights = self.df[IMPRESSIONS].values
        weights = weights / weights.sum()
        return gaussian_kde(feature_matrix.T, bw_method=0.15, weights=weights)

    def train_gp_models_reward(self) -> List[GaussianProcessRegressor]:
        """One GP per campaign (sorted by campaign id) that predicts the CTR from the context."""
        return self._train_gp_models(CTR)

    def train_gp_models_cost(self) -> List[GaussianProcessRegressor]:
        """One GP per campaign (sorted by campaign id) that predicts the scaled CPC from the context."""
        return self._train_gp_models(CPC)

    def _train_gp_models(self, target_column: str) -> List[GaussianProcessRegressor]:
        models = []
        for _, group in self.df.groupby(CAMPAIGN_ID):
            X = group[FEATURE_COLUMNS].values
            y = group[target_column].values

            kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) \
                + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e1))
            gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42)
            gp.fit(X, y)
            models.append(gp)
        return models


@lru_cache(maxsize=1)
def load_facebook_data() -> PreProcessData:
    """Pre-processed Facebook dataset, loaded once per process and shared (read-only)."""
    return PreProcessData(FACEBOOK_DATA_PATH)
