"""Enhanced continuous GMM-HMM for Filipino Sign Language.

Implements the proposed additions:
1) State-specific GMM emissions
2) Forward-backward likelihood computation
3) Baum-Welch re-estimation with Laplace-smoothed transitions
4) Covariance regularization for GMMs
5) Adaptive temporal-weighted Viterbi decoding
6) Confidence and temporal smoothing helpers
"""

import numpy as np
from scipy.special import logsumexp


class GMMHMM:
    def __init__(self, n_states=5, n_mixtures=3, feature_dim=None, name="HMM", seed=42, covariance_floor=1e-4, laplace_epsilon=1e-3):
        self.n_states = int(n_states)
        self.n_mixtures = int(n_mixtures)
        self.feature_dim = feature_dim
        self.name = name
        self.seed = seed
        self.covariance_floor = covariance_floor
        self.laplace_epsilon = laplace_epsilon
        self.rng = np.random.default_rng(seed)

        self.pi = np.ones(self.n_states) / self.n_states
        A = self.rng.random((self.n_states, self.n_states)) + 0.1
        self.A = A / A.sum(axis=1, keepdims=True)
        self.weights = None
        self.means = None
        self.covars = None

    def _initialize_gmms(self, sequences):
        X = np.vstack([np.asarray(s, dtype=np.float64) for s in sequences if len(s) > 0])
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("No valid continuous observation sequences were supplied.")
        self.feature_dim = X.shape[1]

        # Initialize state means from evenly spaced samples after shuffling.
        idx = self.rng.choice(len(X), size=self.n_states * self.n_mixtures,
                              replace=len(X) < self.n_states * self.n_mixtures)
        centers = X[idx].reshape(self.n_states, self.n_mixtures, self.feature_dim)
        global_var = np.var(X, axis=0) + self.covariance_floor

        self.weights = np.ones((self.n_states, self.n_mixtures), dtype=float) / self.n_mixtures
        self.means = centers.copy()
        self.covars = np.tile(global_var, (self.n_states, self.n_mixtures, 1))

    @staticmethod
    def _log_gaussian_diag(X, means, variances):
        """Log N(x | mean, diagonal covariance)."""
        X = np.asarray(X, dtype=np.float64)
        means = np.asarray(means, dtype=np.float64)
        variances = np.maximum(np.asarray(variances, dtype=np.float64), 1e-12)
        diff = X[:, None, :] - means[None, :, :]
        return -0.5 * np.sum(
            np.log(2.0 * np.pi * variances[None, :, :]) +
            (diff * diff) / variances[None, :, :], axis=2
        )

    def _log_emission_matrix(self, seq):
        """Return log b_j(o_t), shape (T, N)."""
        X = np.asarray(seq, dtype=np.float64)
        T = len(X)
        out = np.empty((T, self.n_states), dtype=np.float64)
        log_w = np.log(np.maximum(self.weights, 1e-300))
        for j in range(self.n_states):
            lg = self._log_gaussian_diag(X, self.means[j], self.covars[j])
            out[:, j] = logsumexp(lg + log_w[j][None, :], axis=1)
        return out

    def _forward(self, seq, log_b):
        T = len(seq)
        log_A = np.log(np.maximum(self.A, 1e-300))
        log_pi = np.log(np.maximum(self.pi, 1e-300))
        alpha = np.full((T, self.n_states), -np.inf)
        alpha[0] = log_pi + log_b[0]
        for t in range(1, T):
            alpha[t] = logsumexp(alpha[t - 1][:, None] + log_A, axis=0) + log_b[t]
        return alpha, float(logsumexp(alpha[-1]))

    def _backward(self, seq, log_b):
        T = len(seq)
        log_A = np.log(np.maximum(self.A, 1e-300))
        beta = np.full((T, self.n_states), -np.inf)
        beta[-1] = 0.0
        for t in range(T - 2, -1, -1):
            beta[t] = logsumexp(log_A + log_b[t + 1][None, :] + beta[t + 1][None, :], axis=1)
        return beta

    def _posteriors(self, seq):
        log_b = self._log_emission_matrix(seq)
        alpha, ll = self._forward(seq, log_b)
        beta = self._backward(seq, log_b)
        log_gamma = alpha + beta - ll
        gamma = np.exp(log_gamma)
        gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300

        T = len(seq)
        xi = np.zeros((max(T - 1, 0), self.n_states, self.n_states))
        log_A = np.log(np.maximum(self.A, 1e-300))
        for t in range(T - 1):
            lx = (alpha[t][:, None] + log_A + log_b[t + 1][None, :] +
                  beta[t + 1][None, :] - ll)
            xi[t] = np.exp(lx)
            xi[t] /= xi[t].sum() + 1e-300
        return gamma, xi, ll

    def _regularize(self):
        self.weights = np.maximum(self.weights, 1e-6)
        self.weights /= self.weights.sum(axis=1, keepdims=True)
        self.covars = np.maximum(self.covars, self.covariance_floor)

    def baum_welch(self, sequences, n_iter=20, tol=1e-3, verbose=True):
        sequences = [np.asarray(s, dtype=np.float64) for s in sequences
                     if np.asarray(s).ndim == 2 and len(s) >= 2]
        if not sequences:
            raise ValueError("Need at least one sequence of length >= 2.")
        if self.weights is None:
            self._initialize_gmms(sequences)

        history = []
        previous = None

        for it in range(n_iter):
            A_num = np.zeros_like(self.A)
            A_den = np.zeros(self.n_states)
            pi_acc = np.zeros(self.n_states)
            state_mix_weight = np.zeros((self.n_states, self.n_mixtures))
            state_mix_x = np.zeros((self.n_states, self.n_mixtures, self.feature_dim))
            state_mix_x2 = np.zeros_like(state_mix_x)
            total_ll = 0.0

            for X in sequences:
                gamma, xi, ll = self._posteriors(X)
                total_ll += ll
                pi_acc += gamma[0]
                if len(xi):
                    A_num += xi.sum(axis=0)
                    A_den += gamma[:-1].sum(axis=0)

                # Mixture responsibilities r_tjk = P(component k | state j, o_t).
                for j in range(self.n_states):
                    lg = self._log_gaussian_diag(X, self.means[j], self.covars[j])
                    log_joint = lg + np.log(np.maximum(self.weights[j], 1e-300))[None, :]
                    log_norm = logsumexp(log_joint, axis=1, keepdims=True)
                    resp = np.exp(log_joint - log_norm)
                    wr = gamma[:, j][:, None] * resp
                    state_mix_weight[j] += wr.sum(axis=0)
                    state_mix_x[j] += wr.T @ X
                    state_mix_x2[j] += wr.T @ (X * X)

            n_seq = len(sequences)
            self.pi = pi_acc / n_seq
            self.pi /= self.pi.sum() + 1e-300

            # Laplace-smoothed transition re-estimation.
            A_smoothed = A_num + self.laplace_epsilon
            denom = A_smoothed.sum(axis=1, keepdims=True)
            self.A = A_smoothed / (denom + 1e-300)

            # Re-estimate each state's GMM parameters.
            for j in range(self.n_states):
                wsum = state_mix_weight[j].sum()
                if wsum <= 1e-12:
                    continue
                self.weights[j] = state_mix_weight[j] / wsum
                for k in range(self.n_mixtures):
                    wk = state_mix_weight[j, k]
                    if wk <= 1e-10:
                        continue
                    mu = state_mix_x[j, k] / wk
                    second = state_mix_x2[j, k] / wk
                    var = second - mu * mu
                    self.means[j, k] = mu
                    self.covars[j, k] = np.maximum(var, self.covariance_floor)

            self._regularize()
            history.append(float(total_ll))

            if verbose:
                print(f"[{self.name}] GMM-HMM iter {it+1}/{n_iter} "
                      f"log-likelihood={total_ll:.4f}")

            if previous is not None and abs(total_ll - previous) < tol:
                break
            previous = total_ll

        return history

    def forward(self, obs_seq):
        X = np.asarray(obs_seq, dtype=np.float64)
        log_b = self._log_emission_matrix(X)
        alpha, ll = self._forward(X, log_b)
        return alpha, ll

    def adaptive_viterbi(self, obs_seq, alpha=0.75):
        """Viterbi decoding with temporal frame weights.

        w_t = 1 + alpha * delta_t / (mean(delta) + eps)
        delta_t is mean absolute feature displacement between frames.
        """
        X = np.asarray(obs_seq, dtype=np.float64)
        T = len(X)
        if T == 0:
            return [], -np.inf, []

        log_b = self._log_emission_matrix(X)
        if T == 1:
            disp = np.array([0.0])
        else:
            disp = np.concatenate([[0.0], np.mean(np.abs(np.diff(X, axis=0)), axis=1)])
        mean_disp = float(np.mean(disp)) + 1e-8
        frame_weights = 1.0 + alpha * disp / mean_disp

        log_A = np.log(np.maximum(self.A, 1e-300))
        log_pi = np.log(np.maximum(self.pi, 1e-300))
        delta = np.full((T, self.n_states), -np.inf)
        back = np.zeros((T, self.n_states), dtype=int)
        delta[0] = log_pi + frame_weights[0] * log_b[0]

        for t in range(1, T):
            scores = delta[t - 1][:, None] + log_A
            back[t] = np.argmax(scores, axis=0)
            delta[t] = scores[back[t], np.arange(self.n_states)] + frame_weights[t] * log_b[t]

        last = int(np.argmax(delta[-1]))
        score = float(delta[-1, last])
        states = [last]
        for t in range(T - 1, 0, -1):
            states.append(int(back[t, states[-1]]))
        states.reverse()
        return states, score, frame_weights

    def to_dict(self):
        return {
            "type": "GMMHMM",
            "n_states": self.n_states,
            "n_mixtures": self.n_mixtures,
            "feature_dim": self.feature_dim,
            "name": self.name,
            "seed": self.seed,
            "covariance_floor": self.covariance_floor,
            "laplace_epsilon": self.laplace_epsilon,
            "pi": self.pi,
            "A": self.A,
            "weights": self.weights,
            "means": self.means,
            "covars": self.covars,
        }

    @classmethod
    def from_dict(cls, d):
        model = cls(d["n_states"], d["n_mixtures"], d.get("feature_dim"),
                     d.get("name", "HMM"), d.get("seed", 42),
                     d.get("covariance_floor", 1e-4),
                     d.get("laplace_epsilon", 1e-3))
        model.pi = np.asarray(d["pi"], dtype=float)
        model.A = np.asarray(d["A"], dtype=float)
        model.weights = np.asarray(d["weights"], dtype=float)
        model.means = np.asarray(d["means"], dtype=float)
        model.covars = np.asarray(d["covars"], dtype=float)
        return model


def normalized_confidence(log_scores):
    """Softmax over model log-scores for relative confidence only."""
    scores = np.asarray(list(log_scores.values()), dtype=float)
    scores -= np.max(scores)
    p = np.exp(scores)
    p /= p.sum() + 1e-300
    return p

def temporal_majority_vote(predictions, window_size=5):
    """
    Apply majority-vote temporal smoothing to a sequence
    of predicted gesture labels.

    Parameters
    ----------
    predictions : list
        Sequence of gesture predictions.

    window_size : int
        Number of recent predictions used for smoothing.

    Returns
    -------
    str or None
        Smoothed final prediction.
    """

    if predictions is None:
        return None

    predictions = list(predictions)

    if len(predictions) == 0:
        return None

    window_size = max(1, int(window_size))

    # Use only the most recent predictions.
    window = predictions[-window_size:]

    # Remove invalid predictions.
    window = [
        p for p in window
        if p is not None
    ]

    if len(window) == 0:
        return None

    # Count occurrences of each prediction.
    counts = {}

    for prediction in window:
        counts[prediction] = counts.get(prediction, 0) + 1

    # Return the prediction with the highest frequency.
    return max(
        counts,
        key=counts.get
    )
