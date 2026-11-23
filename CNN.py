"""1D CNN for tennis prediction using each player's 10 preceding matches.

Requires: numpy, pandas, torch. Run from the repository root.
Uses opening odds (not closing odds) and past-match histories only.
"""

from pathlib import Path
import copy
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DATA = Path('cleaned-data')
OUT = Path('model-results')
SEED = 42
HISTORY_LENGTH = 10
BATCH_SIZE = 1024
EPOCHS = 15
PATIENCE = 4
LR = 0.001


def build_history(matches):
    """Shape (matches, 2 players, 10 past matches, 3 values).

    Values: past win, same-surface indicator, years since past match.
    Past matches on the same day are deliberately excluded.
    """
    history_rows = []
    for side in (1, 2):
        rows = matches[['match_id', 'match_day', 'surface', f'joueur{side}_id', 'winner_player1']].copy()
        rows.columns = ['match_id', 'match_day', 'surface', 'player_id', 'winner_player1']
        rows['win'] = (rows['winner_player1'] == (1 if side == 1 else 0)).astype('float32')
        history_rows.append(rows[['match_id', 'match_day', 'surface', 'player_id', 'win']])
    long = pd.concat(history_rows, ignore_index=True)
    long = long.sort_values(['player_id', 'match_day', 'match_id'], kind='stable')
    lookup = {}
    for player_id, rows in long.groupby('player_id', sort=False):
        lookup[player_id] = (
            rows['match_day'].to_numpy(dtype='datetime64[D]').astype('int64'),
            rows['win'].to_numpy(dtype='float32'),
            rows['surface'].astype(str).to_numpy(),
        )

    sequences = np.zeros((len(matches), 2, HISTORY_LENGTH, 3), dtype='float32')
    # Valid-history flag is an extra channel to distinguish padding from a real loss.
    masks = np.zeros((len(matches), 2, HISTORY_LENGTH, 1), dtype='float32')
    dates = matches['match_day'].to_numpy(dtype='datetime64[D]').astype('int64')
    surfaces = matches['surface'].astype(str).to_numpy()
    for side, column in enumerate(['joueur1_id', 'joueur2_id']):
        for i, player_id in enumerate(matches[column].to_numpy()):
            if player_id not in lookup:
                continue
            days, wins, past_surfaces = lookup[player_id]
            end = np.searchsorted(days, dates[i], side='left')
            start = max(0, end - HISTORY_LENGTH)
            count = end - start
            if count == 0:
                continue
            sl = slice(HISTORY_LENGTH - count, HISTORY_LENGTH)
            sequences[i, side, sl, 0] = wins[start:end]
            sequences[i, side, sl, 1] = (past_surfaces[start:end] == surfaces[i]).astype('float32')
            sequences[i, side, sl, 2] = np.minimum((dates[i] - days[start:end]) / 365.0, 5.0) / 5.0
            masks[i, side, sl, 0] = 1.0
    return np.concatenate([sequences, masks], axis=-1)


class TennisCNN(nn.Module):
    def __init__(self, tabular_features):
        super().__init__()
        # The same convolution processes both players' ordered match histories.
        self.history_encoder = nn.Sequential(
            nn.Conv1d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 + tabular_features, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, history, tabular):
        p1 = self.history_encoder(history[:, 0].transpose(1, 2))
        p2 = self.history_encoder(history[:, 1].transpose(1, 2))
        combined = torch.cat([p1, p2, tabular], dim=1)
        return self.classifier(combined).squeeze(1)


def scores(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        'brier': float(np.mean((p - y) ** 2)),
        'log_loss': float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p))),
        'accuracy': float(np.mean((p >= 0.5) == y)),
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    OUT.mkdir(exist_ok=True)

    matches = pd.read_csv(DATA / 'all_clean_matches.csv', parse_dates=['match_day'])
    matches = matches.sort_values(['match_day', 'match_id'], kind='stable').reset_index(drop=True)
    if matches['match_id'].duplicated().any():
        raise ValueError('Duplicate match IDs in cleaned matches')
    print('Building historical sequences from', len(matches), 'matches...')
    histories = build_history(matches)
    print('History shape:', histories.shape)
    del matches

    sets = {}
    for split in ('train', 'validation', 'test'):
        matrix = pd.read_csv(DATA / f'{split}_model_matrix.csv')
        # The original cleaning notebook sorts matches chronologically; use IDs
        # to align safely even if a later cleaning run changes row order.
        sets[split] = matrix

    # Re-read only the ID column to align all rows with their history arrays.
    # all_clean_matches is saved in chronological order by the cleaning pipeline.
    # For robustness, reconstruct the sort order from dates and IDs.
    all_keys = pd.read_csv(DATA / 'all_clean_matches.csv', usecols=['match_id', 'match_day'])
    all_keys = all_keys.sort_values(['match_day', 'match_id'], kind='stable').reset_index(drop=True)
    row_lookup = pd.Series(np.arange(len(all_keys)), index=all_keys['match_id'])

    feature_cols = [c for c in sets['train'].columns if c not in (
        'match_id', 'winner_player1', 'baseline_opening_prob_player1',
        'baseline_closing_prob_player1')]
    tensors = {}
    for split, matrix in sets.items():
        if matrix['match_id'].duplicated().any():
            raise ValueError(f'Duplicate IDs in {split}')
        indices = row_lookup.loc[matrix['match_id']].to_numpy()
        x = matrix[feature_cols].to_numpy(dtype='float32')
        y = matrix['winner_player1'].to_numpy(dtype='float32')
        base = matrix['baseline_opening_prob_player1'].to_numpy(dtype='float32')
        if not np.isfinite(x).all() or not np.isfinite(base).all():
            raise ValueError(f'Nonfinite features or baseline in {split}')
        tensors[split] = (torch.from_numpy(histories[indices].copy()),
                          torch.from_numpy(x), torch.from_numpy(y), base, matrix['match_id'].to_numpy())
        print(split, len(y), 'bookmaker:', scores(y, base))
    del histories

    def loader(split, shuffle=False):
        h, x, y, _, _ = tensors[split]
        return DataLoader(TensorDataset(h, x, y), batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = loader('train', shuffle=True)
    val_loader = loader('validation')
    model = TennisCNN(len(feature_cols))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()
    best_loss = float('inf')
    best_state = None
    bad_epochs = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for h, x, y in train_loader:
            optimizer.zero_grad()
            logits = model(h, x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for h, x, y in val_loader:
                val_total += criterion(model(h, x), y).item() * len(y)
        val_loss = val_total / len(tensors['validation'][2])
        print(f'Epoch {epoch:02d}: train_loss={total / len(tensors["train"][2]):.5f} val_loss={val_loss:.5f}')
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print('Early stopping')
                break
    model.load_state_dict(best_state)
    torch.save({'model': model.state_dict(), 'features': feature_cols,
                'history_length': HISTORY_LENGTH}, OUT / 'cnn_history_weights.pt')

    for split in ('validation', 'test'):
        model.eval()
        probabilities = []
        with torch.no_grad():
            for h, x, _ in loader(split):
                probabilities.append(torch.sigmoid(model(h, x)).numpy())
        p = np.concatenate(probabilities)
        _, _, y_tensor, base, ids = tensors[split]
        y = y_tensor.numpy()
        print(split.upper(), 'CNN:', scores(y, p))
        if split == 'test':
            pd.DataFrame({'match_id': ids, 'actual': y.astype(int),
                          'cnn_probability': p, 'bookmaker_probability': base}).to_csv(
                OUT / 'cnn_test_predictions.csv', index=False)
    print('Saved CNN weights and test predictions to', OUT)


if __name__ == '__main__':
    main()
