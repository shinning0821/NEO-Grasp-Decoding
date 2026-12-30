"""Source participants contribute equally to each ridge head."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def targets(x):
    if len(x) % 2 or not len(x):
        raise ValueError("Training needs complete cue pairs")
    return np.tile([1., -1.], len(x)//2)


def moments(x):
    x = np.asarray(x, dtype=float)
    centered = x - x.mean(0)
    return x.mean(0), centered.T @ centered / len(x), centered.T @ targets(x) / len(x)


@dataclass
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    corr: np.ndarray

    @classmethod
    def fit(cls, sources):
        mean, cov, rhs = (np.mean(items, axis=0) for items in zip(*sources))
        scale = np.sqrt(np.diag(cov))
        if np.any(scale <= 0):
            raise ValueError("Zero within-participant feature variance")
        corr = cov / scale[:, None] / scale
        w = np.linalg.solve(corr + np.eye(len(rhs)), rhs / scale)
        return cls(mean, scale, w, corr)

    def score(self, x, own=None):
        mu, w = self.mean, self.weight
        if own is not None:
            own = np.asarray(own, dtype=float)
            mu = own.mean(0)
            z = (own - mu) / self.scale
            # Small, target-only system. Penalize changes to the source direction.
            gram = z @ z.T + .5 * z.shape[1] * np.eye(len(z))
            w = w + z.T @ np.linalg.solve(gram, targets(z) - z @ w)
        sd = np.sqrt(w @ self.corr @ w)
        if not sd > 0:
            raise ValueError("Degenerate source score distribution")
        return ((x - mu) / self.scale) @ (w / sd)


@dataclass
class Logistic:
    weight: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, x):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        x = np.asarray(x, dtype=float)
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(solver="lbfgs", max_iter=2000, tol=1e-8)
        model.fit(scaler.transform(x), targets(x) > 0)
        w = model.coef_.ravel() / scaler.scale_
        return cls(w, model.intercept_.item() - w @ scaler.mean_)

    def score(self, x):
        return x @ self.weight + self.intercept

    def adapt(self, x):
        from sklearn.preprocessing import StandardScaler

        x = np.asarray(x, dtype=float)
        y = targets(x)
        scaler = StandardScaler().fit(x)
        z = scaler.transform(x)
        base = self.score(x)
        offset = base - base.mean()

        def objective(w):
            score = z @ w[:-1] + w[-1] + offset
            err = expit(score) - (y > 0)
            loss = np.logaddexp(0, -y * score).sum() + .5 * (w[:-1] @ w[:-1])
            return loss, np.r_[z.T @ err + w[:-1], err.sum()]

        opt = minimize(objective, np.zeros(z.shape[1]+1), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=2000, ftol=1e-13, gtol=1e-8))
        if not opt.success:
            raise RuntimeError(opt.message)
        delta = opt.x[:-1] / scaler.scale_
        return Logistic(self.weight + delta,
                        self.intercept - base.mean() + opt.x[-1] - delta @ scaler.mean_)
