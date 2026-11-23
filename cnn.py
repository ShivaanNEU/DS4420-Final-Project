"""1D CNN over each player's last 10 matches, combined with the tabular features.
Run from the repo root: python cnn.py
"""
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from utils import DATA_DIR, OUTPUT_DIR, load_split, scores, save_predictions

np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(4)  # more threads was slower on our laptops

HISTORY_LENGTH = 10
BATCH_SIZE = 1024
EPOCHS = 15
PATIENCE = 4
LR = 0.001
WEIGHT_DECAY = 1e-4  # L2 penalty, same idea as the MLP


def build_history(matches, history):
    """Returns an array of shape (matches, 2 players, 10 past matches, 4 channels).
    Channels: won, same surface as this match, years ago (scaled to 0-1), and a mask
    so padding (no earlier match) isn't confused with a loss.
    Only matches from before the match date are used.
    """
    # player_history.csv is already sorted by player and date
    lookup = {}
    for pid, rows in history.groupby('player_id', sort=False):
        lookup[pid] = (rows['match_day'].to_numpy(dtype='datetime64[D]').astype(int),
                       rows['win'].to_numpy(dtype='float32'),
                       rows['surface'].astype(str).to_numpy())

    out = np.zeros((len(matches), 2, HISTORY_LENGTH, 4), dtype='float32')
    days_now = matches['match_day'].to_numpy(dtype='datetime64[D]').astype(int)
    surface_now = matches['surface'].astype(str).to_numpy()
    for side, col in enumerate(['joueur1_id', 'joueur2_id']):
        for i, pid in enumerate(matches[col].to_numpy()):
            if pid not in lookup:
                continue
            days, wins, surfaces = lookup[pid]
            end = np.searchsorted(days, days_now[i], side='left')  # first match on/after today
            start = max(0, end - HISTORY_LENGTH)
            n = end - start
            if n == 0:
                continue
            # most recent match goes in the last slot, padding at the front
            sl = slice(HISTORY_LENGTH - n, HISTORY_LENGTH)
            out[i, side, sl, 0] = wins[start:end]
            out[i, side, sl, 1] = surfaces[start:end] == surface_now[i]
            out[i, side, sl, 2] = np.minimum((days_now[i] - days[start:end]) / 365, 5) / 5
            out[i, side, sl, 3] = 1
    return out


class TennisCNN(nn.Module):
    def __init__(self, n_tabular):
        super().__init__()
        # same conv layers are shared by both players
        self.history_encoder = nn.Sequential(
            nn.Conv1d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 2 + n_tabular, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        # start the output layer at 0 so training starts from the bookmaker's prediction
        nn.init.zeros_(self.classifier[-1].weight)
        nn.init.zeros_(self.classifier[-1].bias)

    def forward(self, history, tabular, offset):
        # Conv1d wants (batch, channels, length)
        p1 = self.history_encoder(history[:, 0].transpose(1, 2))
        p2 = self.history_encoder(history[:, 1].transpose(1, 2))
        # like the MLP, the network learns a correction to the bookmaker's log-odds
        return self.classifier(torch.cat([p1, p2, tabular], dim=1)).squeeze(1) + offset


# match info (dates, surface, player ids) and every player's past results
info = pd.read_csv(DATA_DIR / 'all_clean_matches.csv',
                   usecols=['match_id', 'match_day', 'surface', 'joueur1_id', 'joueur2_id'],
                   parse_dates=['match_day']).set_index('match_id')
history = pd.read_csv(DATA_DIR / 'player_history.csv', parse_dates=['match_day'])

data = {}
for split in ['train', 'validation', 'test']:
    X, y, bookmaker, ids, features = load_split(split)
    seq = build_history(info.loc[ids].reset_index(), history)
    offset = np.log(bookmaker / (1 - bookmaker))  # bookmaker log-odds
    data[split] = (torch.tensor(seq), torch.tensor(X, dtype=torch.float32),
                   torch.tensor(offset, dtype=torch.float32),
                   torch.tensor(y, dtype=torch.float32), bookmaker, ids)
    print(split, 'sequences:', seq.shape)

train_loader = DataLoader(TensorDataset(*data['train'][:4]), batch_size=BATCH_SIZE, shuffle=True)
val_h, val_x, val_off, val_y = data['validation'][:4]

model = TennisCNN(len(features))
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.BCEWithLogitsLoss()

train_losses, val_losses = [], []
best_val = np.inf
bad_epochs = 0
for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0
    for h, x, off, y in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(h, x, off), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    train_losses.append(total / len(data['train'][3]))

    model.eval()
    with torch.no_grad():
        val_losses.append(loss_fn(model(val_h, val_x, val_off), val_y).item())
    print(f'Epoch {epoch:02d} train_loss={train_losses[-1]:.5f} val_loss={val_losses[-1]:.5f}')

    # early stopping on validation loss
    if val_losses[-1] < best_val - 1e-5:
        best_val = val_losses[-1]
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs == PATIENCE:
            print('Early stopping')
            break

model.load_state_dict(best_state)
model.eval()
print()
for split in ['validation', 'test']:
    h, x, off, y, bookmaker, ids = data[split]
    with torch.no_grad():
        p = torch.sigmoid(model(h, x, off)).numpy()
    y = y.numpy()
    print(f'{split.upper()} bookmaker:', scores(y, bookmaker))
    print(f'{split.upper()} CNN:      ', scores(y, p))
    if split == 'test':
        save_predictions('cnn', ids, y, bookmaker, p)

torch.save(model.state_dict(), OUTPUT_DIR / 'cnn_weights.pt')

plt.plot(range(1, len(train_losses) + 1), train_losses, label='train')
plt.plot(range(1, len(val_losses) + 1), val_losses, label='validation')
plt.xlabel('epoch')
plt.ylabel('log loss')
plt.title('CNN training')
plt.legend()
plt.savefig(OUTPUT_DIR / 'cnn_loss_curve.png', dpi=120)
print('Saved predictions, weights and loss curve to model-results/')
