"""
Markov chain model of tunnel squeezing class along chainage.

States follow the ``Class`` column of ``tunnel.csv``:
    1 = Non-squeezing, 2 = Minor squeezing, 3 = Severe squeezing

The existing classifiers (RF, SVM, XGBoost) predict each section independently.
Along a real alignment, squeezing conditions are spatially correlated, so this
module adds a first-order Markov chain over chainage steps. It can:

* forecast the class distribution n steps ahead of the face (``predict_ahead``),
* simulate plausible class profiles (``simulate``),
* combine per-section classifier probabilities with the transition model to get
  a spatially consistent profile (``smooth`` = forward-backward, ``viterbi``),
* learn the transition matrix from logged chainage data (``fit`` /
  ``fit_from_dataframe``).

IMPORTANT - default transition matrix
-------------------------------------
The repository datasets (``tunnel.csv``, ``tunnel_enhanced.csv``) are
independent case histories from different tunnels. They have no chainage
ordering, so a transition matrix CANNOT be learned from them. The default
``PRIOR_TRANSITION_MATRIX`` is an engineering assumption (diagonal-dominant,
meaning classes persist over a step and rarely jump Non -> Severe). Replace it
with ``fit()`` on site face-mapping / convergence records as soon as they exist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

STATES = (1, 2, 3)
STATE_NAMES = {1: "Non-squeezing", 2: "Minor squeezing", 3: "Severe squeezing"}
FEATURE_COLUMNS = ["D (m)", "H(m)", "Q", "K(MPa)"]

# Engineering prior, NOT data-derived. Rows = current state, cols = next state.
PRIOR_TRANSITION_MATRIX = np.array(
    [
        [0.90, 0.08, 0.02],  # from Non-squeezing
        [0.10, 0.80, 0.10],  # from Minor
        [0.03, 0.12, 0.85],  # from Severe
    ]
)

BASE_DIR = Path(__file__).resolve().parent


class TunnelSqueezingMarkovChain:
    """First-order Markov chain over squeezing classes along tunnel chainage.

    Parameters
    ----------
    transition_matrix : array (3, 3), optional
        Row-stochastic matrix P[i, j] = P(next = j | current = i), in state
        order (1, 2, 3). Defaults to ``PRIOR_TRANSITION_MATRIX``.
    initial_distribution : array (3,), optional
        Distribution of the first section. Defaults to the stationary
        distribution of the transition matrix.
    step_length_m : float
        Chainage length represented by one step (e.g. one section / round).
    """

    def __init__(
        self,
        transition_matrix: Optional[Sequence[Sequence[float]]] = None,
        initial_distribution: Optional[Sequence[float]] = None,
        step_length_m: float = 10.0,
    ):
        P = PRIOR_TRANSITION_MATRIX if transition_matrix is None else transition_matrix
        self.transition_matrix = self._validate_matrix(P)
        self.step_length_m = float(step_length_m)
        self.is_prior = transition_matrix is None
        self.transition_counts: Optional[np.ndarray] = None
        self.initial_distribution = (
            self._validate_dist(initial_distribution)
            if initial_distribution is not None
            else self.stationary_distribution()
        )

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _validate_matrix(P) -> np.ndarray:
        P = np.asarray(P, dtype=float)
        if P.shape != (3, 3):
            raise ValueError(f"transition_matrix must be 3x3, got {P.shape}")
        if np.any(P < 0):
            raise ValueError("transition_matrix has negative entries")
        if not np.allclose(P.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("transition_matrix rows must sum to 1")
        return P

    @staticmethod
    def _validate_dist(p) -> np.ndarray:
        p = np.asarray(p, dtype=float).ravel()
        if p.shape != (3,) or np.any(p < 0) or not np.isclose(p.sum(), 1.0, atol=1e-6):
            raise ValueError("distribution must be 3 non-negative values summing to 1")
        return p

    @staticmethod
    def _state_index(state: int) -> int:
        if state not in STATES:
            raise ValueError(f"state must be one of {STATES}, got {state}")
        return STATES.index(state)

    # -------------------------------------------------------------- fitting
    def fit(self, class_sequences, smoothing: float = 1.0) -> "TunnelSqueezingMarkovChain":
        """Estimate the transition matrix from ordered class sequences.

        ``class_sequences`` is one sequence of classes ordered by chainage, or a
        list of such sequences (e.g. one per heading/drive). Maximum likelihood
        with additive (Laplace) ``smoothing`` so unseen transitions keep a small
        non-zero probability.
        """
        seqs = list(class_sequences)
        if seqs and np.isscalar(seqs[0]):
            seqs = [seqs]
        counts = np.zeros((3, 3))
        firsts = np.zeros(3)
        for seq in seqs:
            idx = [self._state_index(int(s)) for s in seq]
            if not idx:
                continue
            firsts[idx[0]] += 1
            for a, b in zip(idx[:-1], idx[1:]):
                counts[a, b] += 1
        if counts.sum() == 0:
            raise ValueError("need at least one transition (sequence length >= 2)")
        smoothed = counts + smoothing
        self.transition_counts = counts
        self.transition_matrix = smoothed / smoothed.sum(axis=1, keepdims=True)
        self.is_prior = False
        self.initial_distribution = self.stationary_distribution()
        return self

    def fit_from_dataframe(
        self,
        df: pd.DataFrame,
        chainage_col: str = "Chainage",
        class_col: str = "Class",
        group_col: Optional[str] = None,
        smoothing: float = 1.0,
    ) -> "TunnelSqueezingMarkovChain":
        """Fit from logged records with a chainage column (optionally grouped by heading)."""
        for col in (chainage_col, class_col):
            if col not in df.columns:
                raise KeyError(f"column '{col}' not in dataframe")
        groups = [df] if group_col is None else [g for _, g in df.groupby(group_col)]
        seqs = [g.sort_values(chainage_col)[class_col].astype(int).tolist() for g in groups]
        return self.fit(seqs, smoothing=smoothing)

    # ------------------------------------------------------------ analysis
    def stationary_distribution(self) -> np.ndarray:
        """Long-run class proportions (left eigenvector for eigenvalue 1)."""
        vals, vecs = np.linalg.eig(self.transition_matrix.T)
        v = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
        v = np.abs(v)
        return v / v.sum()

    def n_step_matrix(self, n_steps: int) -> np.ndarray:
        return np.linalg.matrix_power(self.transition_matrix, int(n_steps))

    def predict_ahead(self, current_state, n_steps: int = 1) -> np.ndarray:
        """Class distribution ``n_steps`` ahead.

        ``current_state`` is a class label (1/2/3) or a probability vector.
        """
        if np.isscalar(current_state):
            p0 = np.zeros(3)
            p0[self._state_index(int(current_state))] = 1.0
        else:
            p0 = self._validate_dist(current_state)
        return p0 @ self.n_step_matrix(n_steps)

    def forecast_profile(self, current_state, n_steps: int) -> pd.DataFrame:
        """Table of class probabilities for each step ahead of the face."""
        rows = [self.predict_ahead(current_state, k) for k in range(1, n_steps + 1)]
        out = pd.DataFrame(rows, columns=[STATE_NAMES[s] for s in STATES])
        out.insert(0, "distance_ahead_m", np.arange(1, n_steps + 1) * self.step_length_m)
        return out

    def expected_run_length(self) -> dict:
        """Expected number of consecutive steps in each class (1 / (1 - P_ii))."""
        d = np.diag(self.transition_matrix)
        return {s: (np.inf if d[i] >= 1 else 1.0 / (1.0 - d[i])) for i, s in enumerate(STATES)}

    def simulate(self, n_steps: int, start_state: Optional[int] = None, random_state=None) -> np.ndarray:
        rng = np.random.default_rng(random_state)
        if start_state is None:
            i = rng.choice(3, p=self.initial_distribution)
        else:
            i = self._state_index(int(start_state))
        path = [i]
        for _ in range(n_steps - 1):
            i = rng.choice(3, p=self.transition_matrix[i])
            path.append(i)
        return np.array([STATES[k] for k in path])

    # --------------------------------------------- combining with classifiers
    def _emissions(self, proba: np.ndarray, class_prior: Optional[Sequence[float]]) -> np.ndarray:
        E = np.asarray(proba, dtype=float)
        if E.ndim != 2 or E.shape[1] != 3:
            raise ValueError("proba must have shape (n_sections, 3) in class order 1,2,3")
        if class_prior is not None:
            # posterior / prior ~ likelihood (avoids double-counting the training class mix)
            E = E / self._validate_dist(class_prior)
        return np.clip(E, 1e-12, None)

    def smooth(self, proba, class_prior: Optional[Sequence[float]] = None) -> np.ndarray:
        """Forward-backward smoothing of per-section classifier probabilities.

        ``proba`` (n_sections, 3): ``predict_proba`` output ordered by chainage
        and by class 1,2,3. Returns posterior class probabilities per section.
        """
        E = self._emissions(proba, class_prior)
        P = self.transition_matrix
        n = E.shape[0]
        alpha = np.zeros((n, 3))
        beta = np.ones((n, 3))
        a = self.initial_distribution * E[0]
        alpha[0] = a / a.sum()
        for t in range(1, n):
            a = (alpha[t - 1] @ P) * E[t]
            alpha[t] = a / a.sum()
        for t in range(n - 2, -1, -1):
            b = P @ (E[t + 1] * beta[t + 1])
            beta[t] = b / b.sum()
        post = alpha * beta
        return post / post.sum(axis=1, keepdims=True)

    def viterbi(self, proba, class_prior: Optional[Sequence[float]] = None) -> np.ndarray:
        """Most likely class sequence given per-section classifier probabilities."""
        logE = np.log(self._emissions(proba, class_prior))
        logP = np.log(np.clip(self.transition_matrix, 1e-12, None))
        n = logE.shape[0]
        delta = np.log(np.clip(self.initial_distribution, 1e-12, None)) + logE[0]
        back = np.zeros((n, 3), dtype=int)
        for t in range(1, n):
            scores = delta[:, None] + logP
            back[t] = scores.argmax(axis=0)
            delta = scores.max(axis=0) + logE[t]
        path = [int(delta.argmax())]
        for t in range(n - 1, 0, -1):
            path.append(back[t, path[-1]])
        return np.array([STATES[i] for i in reversed(path)])

    @staticmethod
    def model_proba(model, features: pd.DataFrame, scaler=None) -> np.ndarray:
        """``predict_proba`` from an existing trained model, columns ordered 1,2,3.

        Handles the repo's RF/SVM pipelines (labels 1..3) and the XGBoost model
        (labels 0..2, needs ``xgb_scaler.pkl``).
        """
        X = features[FEATURE_COLUMNS]
        if scaler is not None:
            X = pd.DataFrame(scaler.transform(X), columns=FEATURE_COLUMNS, index=X.index)
        proba = np.asarray(model.predict_proba(X), dtype=float)
        classes = list(getattr(model, "classes_", STATES))
        if sorted(classes) == [0, 1, 2]:
            classes = [c + 1 for c in classes]
        out = np.zeros((proba.shape[0], 3))
        for j, c in enumerate(classes):
            out[:, STATES.index(int(c))] = proba[:, j]
        return out

    def predict_profile(
        self,
        model,
        features: pd.DataFrame,
        scaler=None,
        chainage: Optional[Iterable[float]] = None,
        class_prior: Optional[Sequence[float]] = None,
    ) -> pd.DataFrame:
        """Run a trained model over sections ordered by chainage and smooth the result.

        Returns raw and smoothed probabilities, raw argmax class, smoothed class
        and the Viterbi path.
        """
        raw = self.model_proba(model, features, scaler)
        post = self.smooth(raw, class_prior)
        out = pd.DataFrame(index=features.index)
        if chainage is not None:
            out["chainage"] = list(chainage)
        for i, s in enumerate(STATES):
            out[f"raw_p{s}"] = raw[:, i]
        for i, s in enumerate(STATES):
            out[f"smooth_p{s}"] = post[:, i]
        out["raw_class"] = np.array(STATES)[raw.argmax(axis=1)]
        out["smoothed_class"] = np.array(STATES)[post.argmax(axis=1)]
        out["viterbi_class"] = self.viterbi(raw, class_prior)
        return out

    # ------------------------------------------------------------------ misc
    def to_dataframe(self) -> pd.DataFrame:
        names = [STATE_NAMES[s] for s in STATES]
        return pd.DataFrame(self.transition_matrix, index=names, columns=names)

    def __repr__(self) -> str:
        src = "prior (assumed)" if self.is_prior else "fitted"
        return f"TunnelSqueezingMarkovChain(source={src}, step_length_m={self.step_length_m})"


def load_repo_model(name: str = "rf"):
    """Load one of the repo's trained models. Returns (model, scaler_or_None)."""
    import joblib

    files = {
        "rf": ("rf_tunnel_squeezing.pkl", None),
        "svm": ("svm_tunnel_squeezing_enhanced.pkl", None),
        "xgb": ("xgb_tunnel_squeezing.pkl", "xgb_scaler.pkl"),
    }
    model_file, scaler_file = files[name]
    model = joblib.load(BASE_DIR / model_file)
    scaler = joblib.load(BASE_DIR / scaler_file) if scaler_file else None
    return model, scaler


if __name__ == "__main__":
    mc = TunnelSqueezingMarkovChain()
    print(mc)
    print(mc.to_dataframe().round(3))
    print("Stationary:", mc.stationary_distribution().round(3))
    print("Expected run length (steps):", {k: round(v, 1) for k, v in mc.expected_run_length().items()})
    print(mc.forecast_profile(current_state=2, n_steps=5).round(3))
