import os
import time
import torch
import torch.nn as nn

from metrics import calculate_ams, find_best_ams_threshold
from sklearn.metrics import roc_auc_score, f1_score


# ==================================================
# 1. Configuration and hyperparameters
# ==================================================

torch.manual_seed(456)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if device.type == "cuda":
    print("Device: GPU -", torch.cuda.get_device_name(0))
else:
    print("Device: CPU (no GPU available)")

NUM_EPOCHS = 30
BATCH_SIZE = 1024
LEARNING_RATE = 0.001

# Quick GPU verification: one fold. Set to None for the full bag.
MAX_FOLDS = 1

# Save the best model by validation AMS.
project_directory = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

results_directory = os.path.join(
    project_directory, "higgs", "results_melis"
)

data_path = os.path.join(
    results_directory, "processed_data_melis.pt"
)

models_directory = os.path.join(
    results_directory, "models_melis"
)

os.makedirs(models_directory, exist_ok=True)


# ==================================================
# 2. Neural network (35 -> 64 -> 32 -> 1, ReLU)
# ==================================================

class MelisClassifier(nn.Module):

    def __init__(self, input_dim=35):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


def get_model_config(model):

    layers = []

    for layer in model.network:

        if isinstance(layer, nn.Linear):
            layers.append({
                "type": "Linear",
                "input_features": layer.in_features,
                "output_features": layer.out_features
            })

        elif isinstance(layer, nn.ReLU):
            layers.append({"type": "ReLU"})

        else:
            layers.append({"type": layer.__class__.__name__})

    linear_layers = [
        layer for layer in layers if layer["type"] == "Linear"
    ]

    return {
        "architecture": model.__class__.__name__,
        "layers": layers,
        "number_of_linear_layers": len(linear_layers),
        "number_of_hidden_layers": len(linear_layers) - 1,
        "input_features": linear_layers[0]["input_features"],
        "output_features": linear_layers[-1]["output_features"]
    }


# ==================================================
# 3. Helpers: per-fold normalisation and metrics
# ==================================================

def normalise_fold(data, fold, num_original):
    """Standardise the 25 original columns with this fold's stats.

    The engineered columns keep their fixed scale, and originally
    missing entries stay 0.
    """

    train_idx = fold["train_indices"]
    val_idx = fold["val_indices"]

    X_train = data["X_train_base"][train_idx].clone()
    X_val = data["X_train_base"][val_idx].clone()
    X_test = data["X_test_base"].clone()

    means = fold["means"]
    stds = fold["stds"]

    train_missing = data["train_missing_original"]
    test_missing = data["test_missing_original"]

    for j in range(num_original):

        mean = means[j]
        std = stds[j]

        valid = ~train_missing[train_idx, j]
        X_train[valid, j] = (X_train[valid, j] - mean) / std

        valid = ~train_missing[val_idx, j]
        X_val[valid, j] = (X_val[valid, j] - mean) / std

        valid = ~test_missing[:, j]
        X_test[valid, j] = (X_test[valid, j] - mean) / std

    return X_train, X_val, X_test


def scale_weights_to_full(weights, full_weight_total):
    """Rescale a subset's raw weights to the full-sample weight total.

    Raw event weights are used for AMS (no class balancing). This only
    applies Melis's scaling-factor so AMS on a validation subset is
    comparable to the full sample.
    """

    weights = weights.clone().double()
    subset_total = weights.sum()

    if subset_total > 0:
        weights *= full_weight_total / subset_total

    return weights


def to_int_labels(labels):

    return torch.as_tensor(labels, dtype=torch.float64).round().long()


def epoch_batch_indices(num_rows, batch_size, device):
    """Yield shuffled batch indices on the GPU.

    Matches torch DataLoader(RandomSampler) RNG consumption exactly:
    the iterator consumes one base seed, then RandomSampler consumes
    a seed for torch.randperm. Verified against DataLoader over
    multiple epochs.
    """

    # DataLoader's iterator consumes a base seed before the sampler.
    torch.empty((), dtype=torch.int64).random_().item()

    seed = int(torch.empty((), dtype=torch.int64).random_().item())
    generator = torch.Generator()
    generator.manual_seed(seed)

    permutation = torch.randperm(
        num_rows, generator=generator
    ).to(device)

    for start in range(0, num_rows, batch_size):
        yield permutation[start:start + batch_size]


# ==================================================
# 4. Load and validate processed_data_melis.pt
# ==================================================

print("Loading:", data_path)

data = torch.load(
    data_path,
    map_location="cpu",
    weights_only=False
)

required_keys = {
    "X_train_base", "X_test_base", "y_train", "w_train",
    "y_test", "w_test", "folds", "original_features",
    "train_missing_original", "test_missing_original"
}

missing = required_keys - set(data.keys())

if missing:
    raise KeyError(
        f"processed_data_melis.pt is missing keys: {missing}. "
        "Run prepare_data_melis_updated.py first."
    )

feature_columns = data["feature_columns"]
original_features = data["original_features"]
num_original = len(original_features)

folds = data["folds"]

if MAX_FOLDS is not None:
    folds = folds[:MAX_FOLDS]

print("Features:", len(feature_columns),
      "| originals:", num_original)
print("Training rows:", data["X_train_base"].shape[0])
print("Test rows:", data["X_test_base"].shape[0])
print("Folds to train:", len(folds))

y_test = data["y_test"]
w_test = data["w_test"]

# Kaggle/Melis AMS uses the raw provided event weights (no class
# balancing). Only scale subset weights up to the full-sample total.
total_train_weight = data["w_train"].double().sum().item()
w_test_ams = w_test.double()

model_config = get_model_config(MelisClassifier())


# ==================================================
# 5. Train a single fold
# ==================================================

def train_one_fold(fold, fold_index):

    torch.manual_seed(456 + fold_index)

    repetition = fold["repetition"]
    fold_number = fold["fold"]

    print("\n" + "=" * 60)
    print(f"Fold {fold_index + 1}/{len(folds)} "
          f"(repetition {repetition}, fold {fold_number})")
    print("=" * 60)

    X_train, X_val, X_test = normalise_fold(data, fold, num_original)

    y_train = data["y_train"][fold["train_indices"]]
    y_val = data["y_train"][fold["val_indices"]]

    w_val = data["w_train"][fold["val_indices"]]
    w_val_ams = scale_weights_to_full(
        w_val, total_train_weight
    ).to(device)

    # Keep the whole fold on the GPU so batches never touch the CPU.
    X_train = X_train.to(device)
    X_val = X_val.to(device)
    X_test = X_test.to(device)
    y_train = y_train.to(device)
    y_val = y_val.to(device)

    model = MelisClassifier().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    best_val_ams = 0.0
    best_threshold = 0.0
    best_epoch = 0
    best_state = None
    best_val_probabilities = None
    history = []

    for epoch in range(NUM_EPOCHS):

        epoch_start = time.time()

        # Training.
        model.train()
        total_train_loss = torch.zeros(
            (), dtype=torch.float64, device=device
        )

        for batch_indices in epoch_batch_indices(
            X_train.shape[0], BATCH_SIZE, device
        ):

            features = X_train[batch_indices]
            labels = y_train[batch_indices]

            optimizer.zero_grad()

            outputs = model(features)
            loss = criterion(outputs, labels.unsqueeze(1))

            loss.backward()
            optimizer.step()

            total_train_loss += (
                loss.detach().double() * features.size(0)
            )

        train_loss = (
            total_train_loss / X_train.shape[0]
        ).item()

        # Validation.
        model.eval()
        total_val_loss = torch.zeros(
            (), dtype=torch.float64, device=device
        )
        all_predictions = []
        all_labels = []

        with torch.no_grad():

            for start in range(0, X_val.shape[0], BATCH_SIZE):

                features = X_val[start:start + BATCH_SIZE]
                labels = y_val[start:start + BATCH_SIZE]

                outputs = model(features)
                loss = criterion(outputs, labels.unsqueeze(1))

                total_val_loss += (
                    loss.detach().double() * features.size(0)
                )

                probabilities = torch.sigmoid(outputs)
                all_predictions.append(
                    probabilities.squeeze(1)
                )
                all_labels.append(labels)

        val_loss = (
            total_val_loss / X_val.shape[0]
        ).item()

        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)

        ams, threshold = find_best_ams_threshold(
            all_labels, all_predictions, w_val_ams
        )

        # sklearn metrics need NumPy, so transfer once per epoch.
        labels_numpy = all_labels.detach().cpu().numpy()
        predictions_numpy = all_predictions.detach().cpu().numpy()

        roc_auc = roc_auc_score(labels_numpy, predictions_numpy)
        f1 = f1_score(
            labels_numpy.astype(int),
            (predictions_numpy >= 0.5).astype(int)
        )

        if ams > best_val_ams:
            best_val_ams = ams
            best_threshold = threshold
            best_epoch = epoch + 1
            best_state = {
                key: value.clone()
                for key, value in model.state_dict().items()
            }
            best_val_probabilities = all_predictions.detach().clone()

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_roc_auc": roc_auc,
            "val_ams": ams,
            "val_f1": f1
        })

        gap = val_loss - train_loss
        epoch_time = time.time() - epoch_start

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Train {train_loss:.4f} | Val {val_loss:.4f} "
            f"(gap {gap:+.4f}) | "
            f"AUC {roc_auc:.4f} | "
            f"AMS {ams:.4f} (best {best_val_ams:.4f}) | "
            f"F1 {f1:.4f} | {epoch_time:.2f}s"
        )

    # Restore the best model for this fold.
    if best_state is not None:
        model.load_state_dict(best_state)

    if best_val_probabilities is not None:
        val_probabilities = best_val_probabilities.float().cpu()
    else:
        val_probabilities = all_predictions.detach().float().cpu()

    fold_model_path = os.path.join(
        models_directory,
        f"fold_{fold_index:02d}_rep{repetition}_f{fold_number}.pth"
    )

    model_state_cpu = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }

    torch.save({
        "model_state_dict": model_state_cpu,
        "model_config": model_config,
        "fold_index": fold_index,
        "repetition": repetition,
        "fold": fold_number,
        "best_val_ams": best_val_ams,
        "best_threshold": best_threshold,
        "best_epoch": best_epoch,
        "history": history
    }, fold_model_path)

    # Predict the test set with this fold's best model.
    model.eval()
    test_probabilities = []

    with torch.no_grad():

        for start in range(0, X_test.shape[0], BATCH_SIZE):

            batch = X_test[start:start + BATCH_SIZE]
            outputs = model(batch)
            probabilities = torch.sigmoid(outputs)

            test_probabilities.append(probabilities.squeeze(1))

    test_probabilities = torch.cat(test_probabilities).float().cpu()

    print(
        f"Fold done | best val AMS {best_val_ams:.4f} "
        f"@ epoch {best_epoch}"
    )

    return test_probabilities, val_probabilities, history


# ==================================================
# 6. Train all selected folds
# ==================================================

start_time = time.time()

all_test_probabilities = []

# Out-of-bag validation predictions, averaged per training example.
# This is the only data used to choose the AMS threshold.
oob_probability_sum = torch.zeros(
    data["y_train"].shape[0], dtype=torch.float64
)
oob_probability_count = torch.zeros(
    data["y_train"].shape[0], dtype=torch.int64
)

for fold_index, fold in enumerate(folds):

    test_probabilities, val_probabilities, _ = train_one_fold(
        fold, fold_index
    )
    all_test_probabilities.append(test_probabilities)

    val_idx = fold["val_indices"]
    oob_probability_sum.index_add_(
        0, val_idx, val_probabilities.to(torch.float64)
    )
    oob_probability_count.index_add_(
        0, val_idx, torch.ones_like(val_idx)
    )


# ==================================================
# 7. Ensemble test predictions and evaluate
# ==================================================

print("\n" + "=" * 60)
print("Averaging test predictions across", len(folds), "fold(s)")
print("=" * 60)

mean_test_probabilities = torch.stack(
    all_test_probabilities
).mean(dim=0)

test_auc = roc_auc_score(
    y_test.tolist(),
    mean_test_probabilities.tolist()
)

# Choose the AMS threshold from out-of-bag validation predictions only,
# then apply that fixed threshold to the test predictions.
oob_mask = oob_probability_count > 0

oob_probabilities = (
    oob_probability_sum[oob_mask]
    / oob_probability_count[oob_mask].to(torch.float64)
)

oob_labels = data["y_train"][oob_mask]
oob_weights = scale_weights_to_full(
    data["w_train"][oob_mask], total_train_weight
)

validation_ams, validation_threshold = find_best_ams_threshold(
    oob_labels.tolist(),
    oob_probabilities.tolist(),
    oob_weights
)

test_ams = calculate_ams(
    to_int_labels(y_test),
    mean_test_probabilities.to(torch.float64),
    w_test_ams,
    validation_threshold
)

print("Ensemble test ROC-AUC:", round(test_auc, 4))
print("Validation (OOB) AMS:", round(validation_ams, 4),
      "@ threshold", validation_threshold)
print("Ensemble test AMS (fixed validation threshold):",
      round(test_ams, 4))
print("Total time:", round((time.time() - start_time) / 60, 2), "min")


# ==================================================
# 8. Save ensemble results
# ==================================================

ensemble_path = os.path.join(
    results_directory, "ensemble_results_melis.pt"
)

torch.save({
    "mean_test_probabilities": mean_test_probabilities,
    "y_test": y_test,
    "w_test": w_test,
    "test_roc_auc": test_auc,
    "test_ams": test_ams,
    "threshold": validation_threshold,
    "validation_ams": validation_ams,
    "threshold_source": "out_of_bag_validation",
    "ams_weight_source": "raw_event_weights",
    "num_folds": len(folds),
    "feature_columns": feature_columns,
    "model_config": model_config
}, ensemble_path)

print("\nEnsemble results saved to:", ensemble_path)