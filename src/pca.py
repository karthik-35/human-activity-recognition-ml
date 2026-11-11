import numpy as np


class PCAFromScratch:
    """PCA using centered data and NumPy's singular value decomposition."""

    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        """Learn the feature means and principal directions from training data."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values.")

        # Reduced SVD returns at most min(samples, features) components.
        if (isinstance(self.n_components, bool)
                or not isinstance(self.n_components, (int, np.integer))
                or not 1 <= self.n_components <= min(X.shape)):
            raise ValueError(
                "n_components must be an integer between 1 and "
                "min(n_samples, n_features)."
            )

        # Calculate the average of each feature
        mean = np.mean(X, axis=0)

        # Center the data
        X_centered = X - mean

        # Find the principal directions
        _, singular_values, Vt = np.linalg.svd(
            X_centered, full_matrices=False
        )

        # Sample variances along all principal directions. A single centered
        # sample has no variation; keep its variances finite and equal to zero.
        all_variances = singular_values ** 2 / max(X.shape[0] - 1, 1)
        total_variance = all_variances.sum()
        if total_variance > 0:
            variance_ratios = all_variances / total_variance
        else:
            variance_ratios = np.zeros_like(all_variances)

        # Save the fitted state only after SVD succeeds.
        self.mean_ = mean
        self.components_ = Vt[:self.n_components]
        self.explained_variance_ = all_variances[:self.n_components]
        self.explained_variance_ratio_ = variance_ratios[:self.n_components]

        return self

    def transform(self, X):
        """Project data using the training mean and fitted components."""
        if not hasattr(self, "components_"):
            raise RuntimeError("Call fit before transform.")

        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.mean_.shape[0]:
            raise ValueError("X must be 2D with the same features as training data.")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values.")

        X_centered = X - self.mean_
        return X_centered @ self.components_.T

    def fit_transform(self, X):
        """Fit on training data and return its principal component scores."""
        self.fit(X)
        return self.transform(X)
