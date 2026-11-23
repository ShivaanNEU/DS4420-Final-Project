"""Shared helpers for loading the cleaned data and scoring predictions."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path('cleaned-data')
OUTPUT_DIR = Path('model-results')

# columns in the model matrix that are not model inputs
# (closing odds are only for comparison, opening prob is already a feature)
NOT_FEATURES = ['match_id', 'winner_player1',
                'baseline_opening_prob_player1', 'baseline_closing_prob_player1']


def load_split(split):
    """Returns X, y, bookmaker probability, match ids and feature names for one split."""
    df = pd.read_csv(DATA_DIR / f'{split}_model_matrix.csv')
    features = [c for c in df.columns if c not in NOT_FEATURES]
    X = df[features].to_numpy(dtype=float)
    y = df['winner_player1'].to_numpy(dtype=float)
    bookmaker = df['baseline_opening_prob_player1'].to_numpy(dtype=float)
    return X, y, bookmaker, df['match_id'].to_numpy(), features


def scores(y, p):
    """Brier score, log loss and accuracy for predicted P(player 1 wins)."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        'brier': round(float(np.mean((p - y) ** 2)), 5),
        'log_loss': round(float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p))), 5),
        'accuracy': round(float(np.mean((p >= 0.5) == y)), 5),
    }


def save_predictions(name, ids, y, bookmaker, p):
    """Saves test predictions so compare_models.py can line up all the models."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame({'match_id': ids, 'actual': y.astype(int),
                  'bookmaker_probability': bookmaker,
                  f'{name}_probability': p}).to_csv(
        OUTPUT_DIR / f'{name}_test_predictions.csv', index=False)
