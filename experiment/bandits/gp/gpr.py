"""Gaussian-process regressor with a bounded number of optimizer iterations."""
import scipy.optimize as opt
from sklearn.gaussian_process import GaussianProcessRegressor


class BoundedIterGPR(GaussianProcessRegressor):
    """``GaussianProcessRegressor`` whose L-BFGS-B hyperparameter search stops after ``_max_iter`` steps.

    No ``random_state`` is passed, so the optimizer restarts draw from NumPy's global RNG. The
    experiment runner seeds that RNG per run, which makes every run reproducible.
    """

    def __init__(self, kernel, alpha, normalize_y, n_restarts_optimizer, _max_iter=100):
        super().__init__(kernel, alpha=alpha, normalize_y=normalize_y, n_restarts_optimizer=n_restarts_optimizer)
        self._max_iter = _max_iter

    def _constrained_optimization(self, obj_func, initial_theta, bounds):
        def bounded_optimizer(obj_func, initial_theta, bounds):
            result = opt.minimize(
                obj_func,
                initial_theta,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": self._max_iter},
            )
            return result.x, result.fun

        self.optimizer = bounded_optimizer
        return super()._constrained_optimization(obj_func, initial_theta, bounds)
