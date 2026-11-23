"""NumPy-only MLP for the DS4420 tennis dataset.
Run from the repository root: python mlp_from_scratch.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path('cleaned-data')
SEED = 42
EPOCHS = 30
BATCH_SIZE = 512
LEARNING_RATE = 0.005
PATIENCE = 5

EXCLUDE = {'match_id', 'winner_player1', 'baseline_opening_prob_player1', 'baseline_closing_prob_player1'}


def load_split(name, feature_names=None):
    df = pd.read_csv(DATA_DIR / f'{name}_model_matrix.csv')
    if feature_names is None:
        feature_names = [c for c in df.columns if c not in EXCLUDE]
    missing = set(feature_names) - set(df.columns)
    if missing:
        raise ValueError(f'{name} missing features: {missing}')
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = df['winner_player1'].to_numpy(dtype=np.float64).reshape(-1, 1)
    baseline = df['baseline_opening_prob_player1'].to_numpy(dtype=np.float64).reshape(-1, 1)
    if not (np.isfinite(X).all() and np.isfinite(y).all() and np.isfinite(baseline).all()):
        raise ValueError(f'Non-finite feature/label/opening probability in {name}')
    if not np.isin(y, [0, 1]).all() or not ((baseline > 0) & (baseline < 1)).all():
        raise ValueError(f'Invalid targets or opening probabilities in {name}')
    return X, y, baseline, feature_names


def sigmoid(z):
    z = np.clip(z, -40, 40)
    return 1 / (1 + np.exp(-z))


def metrics(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return {'brier': float(np.mean((p - y) ** 2)),
            'log_loss': float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            'accuracy': float(np.mean((p >= 0.5) == y))}


class MLP:
    def __init__(self, input_dim, rng):
        sizes = [input_dim, 32, 16, 1]
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros((1, b)) for b in sizes[1:]]

    def forward(self, X):
        activations = [X]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            activations.append(np.maximum(activations[-1] @ W + b, 0))
        activations.append(sigmoid(activations[-1] @ self.W[-1] + self.b[-1]))
        return activations

    def predict(self, X):
        return self.forward(X)[-1]

    def train_batch(self, X, y, learning_rate):
        acts = self.forward(X)
        delta = (acts[-1] - y) / len(y)
        grad_W = [None] * len(self.W)
        grad_b = [None] * len(self.b)
        for i in range(len(self.W) - 1, -1, -1):
            grad_W[i] = acts[i].T @ delta
            grad_b[i] = np.sum(delta, axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.W[i].T) * (acts[i] > 0)
        for i in range(len(self.W)):
            self.W[i] -= learning_rate * grad_W[i]
            self.b[i] -= learning_rate * grad_b[i]


def main():
    rng = np.random.default_rng(SEED)
    X_train, y_train, base_train, features = load_split('train')
    X_val, y_val, base_val, _ = load_split('validation', features)
    X_test, y_test, base_test, _ = load_split('test', features)
    print(f'Features: {len(features)} | train={len(y_train):,}, val={len(y_val):,}, test={len(y_test):,}')
    print('Opening bookmaker validation:', metrics(y_val, base_val))
    model = MLP(len(features), rng)
    best_val = float('inf')
    best_weights = None
    patience_left = PATIENCE
    for epoch in range(1, EPOCHS + 1):
        for indices in np.array_split(rng.permutation(len(y_train)), max(1, int(np.ceil(len(y_train) / BATCH_SIZE)))):
            model.train_batch(X_train[indices], y_train[indices], LEARNING_RATE)
        train_loss = metrics(y_train, model.predict(X_train))['log_loss']
        val_stats = metrics(y_val, model.predict(X_val))
        print(f'Epoch {epoch:02d} train_loss={train_loss:.5f} val_loss={val_stats["log_loss"]:.5f} val_brier={val_stats["brier"]:.5f}', flush=True)
        if val_stats['log_loss'] < best_val - 1e-5:
            best_val = val_stats['log_loss']
            best_weights = ([w.copy() for w in model.W], [b.copy() for b in model.b])
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left == 0:
                print('Early stopping')
                break
    model.W, model.b = best_weights
    print('\nTEST (2026):')
    print('Opening bookmaker:', metrics(y_test, base_test))
    print('Manual NumPy MLP:', metrics(y_test, model.predict(X_test)))
    output_dir = Path('model-results')
    output_dir.mkdir(exist_ok=True)
    np.savez(output_dir / 'mlp_weights.npz', **{f'W{i}': w for i, w in enumerate(model.W)}, **{f'b{i}': b for i, b in enumerate(model.b)}, feature_names=np.array(features))
    pd.DataFrame({'y_true': y_test.ravel(), 'mlp_probability': model.predict(X_test).ravel(), 'opening_bookmaker_probability': base_test.ravel()}).to_csv(output_dir / 'mlp_test_predictions.csv', index=False)
    print('Saved weights and test predictions to model-results/')


if __name__ == '__main__':
    main()
