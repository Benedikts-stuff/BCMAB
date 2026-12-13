"""Context generators: synthetic uniform contexts and samples from the Facebook data KDE."""
import numpy as np

from experiment.data.process_data import load_facebook_data


class SyntheticContext:
    """Contexts drawn uniformly from ``[0, 1]^num_features``."""

    def __init__(self, num_features: int):
        self.num_features = num_features

    def sample(self) -> np.ndarray:
        return np.random.rand(self.num_features)


class FacebookData:
    """Contexts sampled from the impression-weighted KDE of the Facebook data, clipped at 0.

    The five features are ``gender_M, age, interest1, interest2, interest3``; ``num_features`` is
    accepted for interface compatibility with :class:`SyntheticContext`.
    """

    def __init__(self, num_features: int):
        self.kde = load_facebook_data().get_kde()

    def sample(self) -> np.ndarray:
        return np.clip(np.array(self.kde.resample(1).T[0], dtype=np.float64), 0, None)
