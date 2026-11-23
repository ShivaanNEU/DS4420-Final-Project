"""Compares all three models to the bookmaker on the 2026 test set.
Run after mlp_from_scratch.py, bayesian_logreg.py and cnn.py.
Run from the repo root: python compare_models.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import OUTPUT_DIR, scores

np.random.seed(42)
MODELS = ['mlp', 'bayesian', 'cnn']
N_BOOT = 1000

# line up every model's test predictions by match id
df = None
for name in MODELS:
    preds = pd.read_csv(OUTPUT_DIR / f'{name}_test_predictions.csv')
    if df is None:
        df = preds
    else:
        df = df.merge(preds[['match_id', f'{name}_probability']], on='match_id')
y = df['actual'].to_numpy(dtype=float)
probs = {'bookmaker': df['bookmaker_probability'].to_numpy()}
for name in MODELS:
    probs[name] = df[f'{name}_probability'].to_numpy()
# simple ensemble: average the three models
probs['ensemble'] = np.mean([probs[name] for name in MODELS], axis=0)

# results table
table = pd.DataFrame({name: scores(y, p) for name, p in probs.items()}).T
print('TEST (2026), n =', len(y))
print(table.to_string())
table.to_csv(OUTPUT_DIR / 'results_table.csv')


def per_match_losses(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return (p - y) ** 2, -(y * np.log(p) + (1 - y) * np.log(1 - p))


# bootstrap the difference (model - bookmaker), negative means the model is better
book_brier, book_ll = per_match_losses(probs['bookmaker'])
rows = []
for name in MODELS + ['ensemble']:
    brier, ll = per_match_losses(probs[name])
    d_brier, d_ll = brier - book_brier, ll - book_ll
    boot_brier, boot_ll = [], []
    for _ in range(N_BOOT):
        idx = np.random.randint(0, len(y), len(y))
        boot_brier.append(d_brier[idx].mean())
        boot_ll.append(d_ll[idx].mean())
    rows.append({'model': name,
                 'brier_diff': d_brier.mean(),
                 'brier_95_ci': np.percentile(boot_brier, [2.5, 97.5]).round(5).tolist(),
                 'log_loss_diff': d_ll.mean(),
                 'log_loss_95_ci': np.percentile(boot_ll, [2.5, 97.5]).round(5).tolist()})
boot = pd.DataFrame(rows).round(5)
print('\nModel minus bookmaker (negative = model better), bootstrap 95% CI:')
print(boot.to_string(index=False))
boot.to_csv(OUTPUT_DIR / 'bootstrap_vs_bookmaker.csv', index=False)

# calibration plot: predicted probability vs how often player 1 actually won
bins = np.linspace(0, 1, 11)
centers = (bins[:-1] + bins[1:]) / 2
plt.plot([0, 1], [0, 1], 'k--', label='perfect')
for name, p in probs.items():
    which = np.clip(np.digitize(p, bins) - 1, 0, 9)
    win_rate = [y[which == b].mean() if (which == b).any() else np.nan for b in range(10)]
    plt.plot(centers, win_rate, marker='o', label=name)
plt.xlabel('predicted P(player 1 wins)')
plt.ylabel('actual win rate')
plt.title('Calibration on 2026 test set')
plt.legend()
plt.savefig(OUTPUT_DIR / 'calibration.png', dpi=120)
print('\nSaved results table, bootstrap and calibration plot to model-results/')
