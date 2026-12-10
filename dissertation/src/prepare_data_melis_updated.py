import os
import pandas as pd
import numpy as np
import torch

from sklearn.model_selection import StratifiedKFold


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

project_directory = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

data_path = os.path.join(
    project_directory, "higgs", "data", "higgs.csv"
)

results_directory = os.path.join(
    project_directory, "higgs", "results_melis"
)

os.makedirs(results_directory, exist_ok=True)


# --------------------------------------------------
# 2. Load data and create 35 two-fold splits
# --------------------------------------------------

data = pd.read_csv(data_path)

# Exclude the unused Kaggle partition.
data = data[data["KaggleSet"] != "u"].copy()

train_data = data[data["KaggleSet"] == "t"].copy()
test_data = data[data["KaggleSet"].isin(["b", "v"])].copy()

train_data = train_data.reset_index(drop=True)
test_data = test_data.reset_index(drop=True)

print("Training events:", len(train_data))
print("Testing events:", len(test_data))

NUM_REPETITIONS = 35
training_labels = train_data["Label"].to_numpy()


# --------------------------------------------------
# 3. Define the 35 input features
# --------------------------------------------------

# The five phi columns are used to construct angular and
# momentum features, but are not included as direct inputs.

removed_features = [
    "PRI_tau_phi",
    "PRI_lep_phi",
    "PRI_met_phi",
    "PRI_jet_leading_phi",
    "PRI_jet_subleading_phi"
]

original_features = [
    "DER_mass_MMC",
    "DER_mass_transverse_met_lep",
    "DER_mass_vis",
    "DER_pt_h",
    "DER_deltaeta_jet_jet",
    "DER_mass_jet_jet",
    "DER_prodeta_jet_jet",
    "DER_deltar_tau_lep",
    "DER_pt_tot",
    "DER_sum_pt",
    "DER_pt_ratio_lep_tau",
    "DER_met_phi_centrality",
    "DER_lep_eta_centrality",
    "PRI_tau_pt",
    "PRI_tau_eta",
    "PRI_lep_pt",
    "PRI_lep_eta",
    "PRI_met",
    "PRI_met_sumet",
    "PRI_jet_num",
    "PRI_jet_leading_pt",
    "PRI_jet_leading_eta",
    "PRI_jet_subleading_pt",
    "PRI_jet_subleading_eta",
    "PRI_jet_all_pt"
]

engineered_features = [
    "extra_mass_1",
    "extra_mass_2",
    "extra_mass_3",
    "extra_mass_4",
    "extra_mass_5",
    "extra_modulus",
    "extra_radian_1",
    "extra_radian_2",
    "extra_radian_3",
    "extra_radian_4"
]

feature_columns = original_features + engineered_features

print("\nOriginal features retained:", len(original_features))
print("Engineered features:", len(engineered_features))
print("Total input features:", len(feature_columns))


# --------------------------------------------------
# 4. Missing values and original feature transforms
# --------------------------------------------------

# In the dataset, -999 represents a missing measurement.
# Keep the masks so missing values can be excluded from
# normalisation and engineered features can be handled correctly.

def replace_missing_values(frame):

    frame = frame.copy()
    missing_masks = {}

    for column in original_features + removed_features:

        missing_masks[column] = frame[column].eq(-999)
        frame[column] = frame[column].replace(-999, 0)

    return frame, missing_masks


train_data, train_missing = replace_missing_values(train_data)
test_data, test_missing = replace_missing_values(test_data)


# The original preprocessing applies signed log(1 + |x|)
# to these 14 original features.
log_features = [
    "PRI_jet_leading_pt",
    "PRI_jet_subleading_pt",
    "PRI_tau_pt",
    "PRI_lep_pt",
    "DER_pt_h",
    "PRI_met",
    "PRI_met_sumet",
    "DER_pt_tot",
    "DER_sum_pt",
    "DER_mass_jet_jet",
    "DER_mass_vis",
    "DER_mass_MMC",
    "DER_mass_transverse_met_lep",
    "PRI_jet_all_pt"
]


def signed_log_transform(values):
    return np.sign(values) * np.log1p(np.abs(values))


# --------------------------------------------------
# 5. Feature engineering helper functions
# --------------------------------------------------

def wrap_angle(angle):
    """Wrap angular differences into [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def four_vector(pt, eta, phi):
    """Return energy, px, py and pz for a massless particle."""

    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    energy = pt * np.cosh(eta)

    return energy, px, py, pz


def invariant_mass(object1, object2):
    """Calculate the invariant mass of two four-vectors."""

    energy = object1[0] + object2[0]
    px = object1[1] + object2[1]
    py = object1[2] + object2[2]
    pz = object1[3] + object2[3]

    mass_squared = (
        energy ** 2
        - px ** 2
        - py ** 2
        - pz ** 2
    )

    return np.sqrt(np.maximum(mass_squared, 0))


def transverse_mass(pt1, pt2, phi1, phi2):
    """Calculate transverse mass using transverse momentum and phi."""

    delta_phi = wrap_angle(phi1 - phi2)

    mass_squared = (
        2 * pt1 * pt2 * (1 - np.cos(delta_phi))
    )

    return np.sqrt(np.maximum(mass_squared, 0))


# --------------------------------------------------
# 6. Create the ten Melis engineered features
# --------------------------------------------------

def create_engineered_features(frame):

    frame = frame.copy()

    tau_phi = frame["PRI_tau_phi"]
    lep_phi = frame["PRI_lep_phi"]
    met_phi = frame["PRI_met_phi"]

    # Wrapped angular differences.
    tau_lep = np.abs(wrap_angle(tau_phi - lep_phi))
    tau_met = np.abs(wrap_angle(tau_phi - met_phi))
    lep_met = np.abs(wrap_angle(lep_phi - met_phi))

    # Four angular features, using the original fixed
    # centring and scaling constants.

    frame["extra_radian_1"] = (
        np.minimum.reduce([tau_lep, tau_met, lep_met]) - 0.79
    ) / 0.55

    frame["extra_radian_2"] = (
        np.minimum(lep_met, tau_met) - 0.95
    ) / 0.74

    frame["extra_radian_3"] = (
        np.minimum(tau_lep, tau_met) - 1.37
    ) / 0.86

    frame["extra_radian_4"] = (
        lep_met - 1.735
    ) / 1.02

    # Four-vectors are calculated from the original,
    # untransformed physical measurements.

    tau = four_vector(
        frame["PRI_tau_pt"],
        frame["PRI_tau_eta"],
        tau_phi
    )

    lep = four_vector(
        frame["PRI_lep_pt"],
        frame["PRI_lep_eta"],
        lep_phi
    )

    leading_jet = four_vector(
        frame["PRI_jet_leading_pt"],
        frame["PRI_jet_leading_eta"],
        frame["PRI_jet_leading_phi"]
    )

    subleading_jet = four_vector(
        frame["PRI_jet_subleading_pt"],
        frame["PRI_jet_subleading_eta"],
        frame["PRI_jet_subleading_phi"]
    )

    # Invariant masses for tau + leading/subleading jet.
    mass_1 = np.log1p(invariant_mass(tau, leading_jet))
    mass_2 = np.log1p(invariant_mass(tau, subleading_jet))

    frame["extra_mass_1"] = (mass_1 - 4.76) / 0.66
    frame["extra_mass_2"] = (mass_2 - 4.74) / 0.67

    # The third feature is transverse mass of tau + lepton,
    # not their invariant mass. The original encoder first
    # applies log1p to the transverse mass, then the signed
    # log transform to the centred value.
    mass_3 = np.log1p(transverse_mass(
        frame["PRI_tau_pt"],
        frame["PRI_lep_pt"],
        tau_phi,
        lep_phi
    ))

    frame["extra_mass_3"] = (
        signed_log_transform(mass_3 - 4.13) / 0.345
    )

    # Transverse masses for tau + leading/subleading jet.
    mass_4 = np.log1p(transverse_mass(
        frame["PRI_tau_pt"],
        frame["PRI_jet_leading_pt"],
        tau_phi,
        frame["PRI_jet_leading_phi"]
    ))

    mass_5 = np.log1p(transverse_mass(
        frame["PRI_tau_pt"],
        frame["PRI_jet_subleading_pt"],
        tau_phi,
        frame["PRI_jet_subleading_phi"]
    ))

    frame["extra_mass_4"] = (
        signed_log_transform(mass_4 - 4.18) / 0.509
    )

    frame["extra_mass_5"] = (
        signed_log_transform(mass_5 - 4.05) / 0.498
    )

    # Combined momentum of tau, lepton and both jets.
    # A missing jet has pt=0 after missing-value replacement,
    # so it contributes zero to the combined momentum.

    total_px = (
        tau[1] + lep[1]
        + leading_jet[1] + subleading_jet[1]
    )

    total_py = (
        tau[2] + lep[2]
        + leading_jet[2] + subleading_jet[2]
    )

    total_pz = (
        tau[3] + lep[3]
        + leading_jet[3] + subleading_jet[3]
    )

    total_pt = np.sqrt(total_px ** 2 + total_py ** 2)
    total_momentum = np.sqrt(total_pt ** 2 + total_pz ** 2)

    # Equivalent to log(pt * cosh(eta)) - 4.81.
    frame["extra_modulus"] = np.log(
        np.maximum(total_momentum, 1e-12)
    ) - 4.81

    return frame


train_data = create_engineered_features(train_data)
test_data = create_engineered_features(test_data)


# --------------------------------------------------
# 7. Mark missing engineered features
# --------------------------------------------------

def create_engineered_missing_masks(missing_masks):

    masks = {}

    # Angular feature dependencies.
    all_three_angles_missing = (
        missing_masks["PRI_tau_phi"]
        | missing_masks["PRI_lep_phi"]
        | missing_masks["PRI_met_phi"]
    )

    masks["extra_radian_1"] = all_three_angles_missing
    masks["extra_radian_2"] = all_three_angles_missing
    masks["extra_radian_3"] = all_three_angles_missing

    # extra_radian_4 only uses lepton phi and MET phi.
    masks["extra_radian_4"] = (
        missing_masks["PRI_lep_phi"]
        | missing_masks["PRI_met_phi"]
    )

    # Invariant mass: tau + leading jet.
    masks["extra_mass_1"] = (
        missing_masks["PRI_tau_pt"]
        | missing_masks["PRI_tau_eta"]
        | missing_masks["PRI_tau_phi"]
        | missing_masks["PRI_jet_leading_pt"]
        | missing_masks["PRI_jet_leading_eta"]
        | missing_masks["PRI_jet_leading_phi"]
    )

    # Invariant mass: tau + subleading jet.
    masks["extra_mass_2"] = (
        missing_masks["PRI_tau_pt"]
        | missing_masks["PRI_tau_eta"]
        | missing_masks["PRI_tau_phi"]
        | missing_masks["PRI_jet_subleading_pt"]
        | missing_masks["PRI_jet_subleading_eta"]
        | missing_masks["PRI_jet_subleading_phi"]
    )

    # Transverse mass: tau + lepton. Eta is not required.
    masks["extra_mass_3"] = (
        missing_masks["PRI_tau_pt"]
        | missing_masks["PRI_tau_phi"]
        | missing_masks["PRI_lep_pt"]
        | missing_masks["PRI_lep_phi"]
    )

    # Transverse mass: tau + leading/subleading jet.
    masks["extra_mass_4"] = (
        missing_masks["PRI_tau_pt"]
        | missing_masks["PRI_tau_phi"]
        | missing_masks["PRI_jet_leading_pt"]
        | missing_masks["PRI_jet_leading_phi"]
    )

    masks["extra_mass_5"] = (
        missing_masks["PRI_tau_pt"]
        | missing_masks["PRI_tau_phi"]
        | missing_masks["PRI_jet_subleading_pt"]
        | missing_masks["PRI_jet_subleading_phi"]
    )

    # The modulus requires tau and lepton, but jets are optional:
    # missing jets are treated as zero momentum.
    masks["extra_modulus"] = (
        missing_masks["PRI_tau_pt"]
        | missing_masks["PRI_tau_eta"]
        | missing_masks["PRI_tau_phi"]
        | missing_masks["PRI_lep_pt"]
        | missing_masks["PRI_lep_eta"]
        | missing_masks["PRI_lep_phi"]
    )

    return masks


train_engineered_missing = create_engineered_missing_masks(train_missing)
test_engineered_missing = create_engineered_missing_masks(test_missing)


def get_all_missing_masks(original_masks, engineered_masks):

    all_masks = {}

    for column in original_features:
        all_masks[column] = original_masks[column]

    for column in engineered_features:
        all_masks[column] = engineered_masks[column]

    return all_masks


train_all_missing = get_all_missing_masks(
    train_missing, train_engineered_missing
)

test_all_missing = get_all_missing_masks(
    test_missing, test_engineered_missing
)


# Set missing engineered values to zero, as in the original encoder.
for column in engineered_features:
    train_data.loc[train_all_missing[column], column] = 0
    test_data.loc[test_all_missing[column], column] = 0


# --------------------------------------------------
# 8. Apply signed-log transforms to original features
# --------------------------------------------------

# Do this after engineering, so physical calculations above
# use the original pt, eta and phi measurements.

for column in log_features:

    train_valid = ~train_missing[column]
    test_valid = ~test_missing[column]

    train_data.loc[train_valid, column] = signed_log_transform(
        train_data.loc[train_valid, column]
    )

    test_data.loc[test_valid, column] = signed_log_transform(
        test_data.loc[test_valid, column]
    )


# --------------------------------------------------
# 9. Class weights (global, from the full training set)
# --------------------------------------------------

# The original encoder uses event weights multiplied by
# class-specific weights when calculating feature statistics.
# Class weights are computed once from the full training
# partition (higgs-class-weights in the original), giving
# the two classes equal total event-weight contribution.

label_mapping = {
    "b": 0,
    "s": 1
}

train_labels = train_data["Label"].map(label_mapping).astype(int)
test_labels = test_data["Label"].map(label_mapping).astype(int)

class_weight_totals = {}

for class_label in [0, 1]:

    class_mask = train_labels == class_label

    class_weight_totals[class_label] = train_data.loc[
        class_mask, "Weight"
    ].sum()

    if class_weight_totals[class_label] == 0:
        raise ValueError(
            f"Total event weight for class {class_label} is zero."
        )

class_weights = {
    0: 1.0 / class_weight_totals[0],
    1: 1.0 / class_weight_totals[1]
}

# Per-example normalisation weight (global class weight * event weight).
normalisation_weights = np.array([
    event_weight * class_weights[label]
    for event_weight, label in zip(
        train_data["Weight"].to_numpy(),
        train_labels.to_numpy()
    )
], dtype=np.float64)


# --------------------------------------------------
# 10. Base (un-normalised) feature matrices
# --------------------------------------------------

# The 25 original features are log-transformed and engineered
# above, but are NOT standardised here. In the original, a fresh
# encoder (with its own weighted mean/std) is built per network,
# so standardisation is fold-specific. The base matrices are kept
# and per-fold statistics are computed and stored below.

X_train_base = torch.tensor(
    train_data[feature_columns].to_numpy(dtype=np.float32),
    dtype=torch.float32
)

X_test_base = torch.tensor(
    test_data[feature_columns].to_numpy(dtype=np.float32),
    dtype=torch.float32
)

# Missing-value masks for the 25 original features, aligned to
# original_features. Missing entries must remain zero after any
# fold normalisation.
train_missing_original = np.column_stack([
    train_missing[column].to_numpy() for column in original_features
])

test_missing_original = np.column_stack([
    test_missing[column].to_numpy() for column in original_features
])


# --------------------------------------------------
# 11. Per-fold weighted normalisation statistics
# --------------------------------------------------

# The original builds one encoder per network, computing weighted
# means/stds from that network's in-bag (training) subset only.
# Out-of-bag events never contribute. Statistics are therefore
# recalculated for every one of the 70 networks.

def compute_fold_stats(train_indices):

    means = np.zeros(len(original_features), dtype=np.float64)
    stds = np.ones(len(original_features), dtype=np.float64)

    idx = torch.as_tensor(train_indices, dtype=torch.long)

    for j in range(len(original_features)):

        valid = ~train_missing_original[idx.numpy(), j]

        values = X_train_base[idx, j].numpy().astype(np.float64)[valid]
        weights = normalisation_weights[idx.numpy()][valid]

        weight_total = weights.sum()

        if weight_total == 0:
            raise ValueError(
                f"Normalisation weights sum to zero for "
                f"{original_features[j]}."
            )

        mean = np.sum(values * weights) / weight_total

        variance = np.sum(
            weights * (values - mean) ** 2
        ) / weight_total

        std = np.sqrt(max(variance, 0))

        if std == 0 or not np.isfinite(std):
            std = 1.0

        means[j] = mean
        stds[j] = std

    return means, stds


# Build the 70 per-network folds (35 repetitions x 2 folds).
folds = []

for repetition in range(NUM_REPETITIONS):

    splitter = StratifiedKFold(
        n_splits=2,
        shuffle=True,
        random_state=42 + repetition
    )

    repetition_folds = list(
        splitter.split(
            np.zeros(len(training_labels)),
            training_labels
        )
    )

    for fold_number in range(2):

        train_idx, val_idx = repetition_folds[fold_number]

        means, stds = compute_fold_stats(train_idx)

        folds.append({
            "repetition": repetition,
            "fold": fold_number,
            "train_indices": torch.tensor(train_idx, dtype=torch.long),
            "val_indices": torch.tensor(val_idx, dtype=torch.long),
            "means": torch.tensor(means, dtype=torch.float32),
            "stds": torch.tensor(stds, dtype=torch.float32)
        })

print("\nTotal networks (folds):", len(folds))


# --------------------------------------------------
# 12. Convert labels and weights into tensors
# --------------------------------------------------

y_train = torch.tensor(
    train_labels.to_numpy(dtype=np.float32),
    dtype=torch.float32
)

y_test = torch.tensor(
    test_labels.to_numpy(dtype=np.float32),
    dtype=torch.float32
)

w_train = torch.tensor(
    train_data["Weight"].to_numpy(dtype=np.float32),
    dtype=torch.float32
)

w_test = torch.tensor(
    test_data["Weight"].to_numpy(dtype=np.float32),
    dtype=torch.float32
)


# --------------------------------------------------
# 13. Save processed data and per-fold statistics
# --------------------------------------------------

processed_data = {
    "X_train_base": X_train_base,
    "X_test_base": X_test_base,

    "y_train": y_train,
    "w_train": w_train,

    "y_test": y_test,
    "w_test": w_test,

    "folds": folds,
    "num_repetitions": NUM_REPETITIONS,

    "feature_columns": feature_columns,
    "original_features": original_features,
    "engineered_features": engineered_features,
    "removed_features": removed_features,
    "log_features": log_features,

    "train_missing_original": torch.tensor(
        train_missing_original, dtype=torch.bool
    ),
    "test_missing_original": torch.tensor(
        test_missing_original, dtype=torch.bool
    ),

    "class_weights": class_weights
}

save_path = os.path.join(
    results_directory, "processed_data_melis.pt"
)

torch.save(processed_data, save_path)


# --------------------------------------------------
# 14. Display results
# --------------------------------------------------

print("\nBase feature tensor shapes:")
print("Training:", X_train_base.shape)
print("Testing:", X_test_base.shape)

print("\nLabel tensor shapes:")
print("Training:", y_train.shape)
print("Testing:", y_test.shape)

print("\nEvent weight shapes:")
print("Training:", w_train.shape)
print("Testing:", w_test.shape)

print("\nCross-validation:")
print("Repetitions:", NUM_REPETITIONS)
print("Networks planned:", len(folds))

print("\nClass weights used for feature normalisation:")
print(class_weights)

print("\nPer-fold normalisation example (network 0):")
print("means:", folds[0]["means"].shape)
print("stds:", folds[0]["stds"].shape)

print("\nProcessed Melis data saved successfully!")
print("File location:", save_path)
