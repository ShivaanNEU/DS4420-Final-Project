"""MLP written from scratch in NumPy (forward pass, backprop and SGD by hand).
Run from the repo root: python mlp_from_scratch.py
"""
import numpy as np
import matplotlib.pyplot as plt
from utils import load_split, scores, save_predictions, OUTPUT_DIR

np.random.seed(42)

HIDDEN = [32, 16]   # hidden layer sizes
EPOCHS = 50
BATCH_SIZE = 512
LR = 0.05
MOMENTUM = 0.9
L2 = 1e-3           # weight decay, tried 0 to 1e-2 and 1e-3 was best on validation
PATIENCE = 5        # stop if validation loss doesn't improve for this many epochs


def sigmoid(z):
    z = np.clip(z, -40, 40)
    return 1 / (1 + np.exp(-z))


class MLP:
    def __init__(self, input_dim):
        sizes = [input_dim] + HIDDEN + [1]
        # He initialization since we use ReLU
        self.W = [np.random.randn(a, b) * np.sqrt(2 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros((1, b)) for b in sizes[1:]]
        # start the output layer at 0 so training starts from the bookmaker's prediction
        self.W[-1] = np.zeros_like(self.W[-1])
        # velocity terms for momentum
        self.vW = [np.zeros_like(w) for w in self.W]
        self.vb = [np.zeros_like(b) for b in self.b]

    def forward(self, X, offset):
        # keep every layer's output, backprop needs them
        acts = [X]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            acts.append(np.maximum(0, acts[-1] @ W + b))      # ReLU hidden layers
        # the network learns a correction to the bookmaker's log-odds (offset),
        # so with all weights at 0 it would just predict the bookmaker
        z = acts[-1] @ self.W[-1] + self.b[-1] + offset.reshape(-1, 1)
        acts.append(sigmoid(z))                               # sigmoid output
        return acts

    def predict(self, X, offset):
        return self.forward(X, offset)[-1].ravel()

    def train_batch(self, X, y, offset):
        acts = self.forward(X, offset)
        # gradient of log loss wrt the output pre-activation is just (p - y)
        delta = (acts[-1] - y.reshape(-1, 1)) / len(y)
        for i in range(len(self.W) - 1, -1, -1):
            dW = acts[i].T @ delta + L2 * self.W[i]
            db = delta.sum(axis=0, keepdims=True)
            if i > 0:
                # push the error back through the ReLU
                delta = (delta @ self.W[i].T) * (acts[i] > 0)
            # SGD with momentum
            self.vW[i] = MOMENTUM * self.vW[i] - LR * dW
            self.vb[i] = MOMENTUM * self.vb[i] - LR * db
            self.W[i] += self.vW[i]
            self.b[i] += self.vb[i]


X_train, y_train, book_train, _, features = load_split('train')
X_val, y_val, book_val, _, _ = load_split('validation')
X_test, y_test, book_test, test_ids, _ = load_split('test')
# bookmaker log-odds, used as the offset
off_train, off_val, off_test = [np.log(b / (1 - b)) for b in (book_train, book_val, book_test)]
print(f'Features: {len(features)} | train={len(y_train):,} val={len(y_val):,} test={len(y_test):,}')

model = MLP(len(features))
train_losses, val_losses = [], []
best_val = np.inf
best_weights = None
bad_epochs = 0

for epoch in range(1, EPOCHS + 1):
    order = np.random.permutation(len(y_train))
    for start in range(0, len(order), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        model.train_batch(X_train[idx], y_train[idx], off_train[idx])

    train_losses.append(scores(y_train, model.predict(X_train, off_train))['log_loss'])
    val_losses.append(scores(y_val, model.predict(X_val, off_val))['log_loss'])
    print(f'Epoch {epoch:02d} train_loss={train_losses[-1]:.5f} val_loss={val_losses[-1]:.5f}')

    # early stopping: keep the weights from the best validation epoch
    if val_losses[-1] < best_val - 1e-5:
        best_val = val_losses[-1]
        best_weights = ([w.copy() for w in model.W], [b.copy() for b in model.b])
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs == PATIENCE:
            print('Early stopping')
            break

model.W, model.b = best_weights

p_val = model.predict(X_val, off_val)
p_test = model.predict(X_test, off_test)
print('\nVALIDATION bookmaker:', scores(y_val, book_val))
print('VALIDATION MLP:      ', scores(y_val, p_val))
print('TEST bookmaker:      ', scores(y_test, book_test))
print('TEST MLP:            ', scores(y_test, p_test))

save_predictions('mlp', test_ids, y_test, book_test, p_test)

# loss curve
plt.plot(range(1, len(train_losses) + 1), train_losses, label='train')
plt.plot(range(1, len(val_losses) + 1), val_losses, label='validation')
plt.axhline(scores(y_val, book_val)['log_loss'], color='gray', linestyle='--', label='bookmaker (val)')
plt.xlabel('epoch')
plt.ylabel('log loss')
plt.title('MLP training')
plt.legend()
plt.savefig(OUTPUT_DIR / 'mlp_loss_curve.png', dpi=120)
print('Saved predictions and loss curve to model-results/')
