import math

import torch

def calculate_ams(labels, predictions, weights, threshold):

    # Select events whose predicted signal probability meets the threshold
    selected = predictions >= threshold

    # Calculate weighted signal and background
    signal = weights[selected & (labels == 1)].sum().item()
    background = weights[selected & (labels == 0)].sum().item()

    # AMS regularisation term
    background_regularisation = 10.0

    # Calculate AMS
    radicand = 2 * (
        (signal + background + background_regularisation)
        * math.log1p(signal / (background + background_regularisation))
        - signal
    )

    return math.sqrt(max(radicand, 0.0))


def find_best_ams_threshold(labels, predictions, weights):
    """Vectorised equivalent of scanning thresholds 0.01..0.99.

    Matches calculate_ams: same formula, b_reg = 10, condition
    predictions >= threshold, raw weights, and the same
    (0.0, 0.0) fallback when no threshold gives AMS > 0.
    Args can be tensors (CPU or GPU) or Python lists.
    """

    predictions = torch.as_tensor(predictions, dtype=torch.float64)
    labels = torch.as_tensor(labels, dtype=torch.float64)
    weights = torch.as_tensor(weights, dtype=torch.float64)

    device = predictions.device
    labels = labels.to(device).round()
    weights = weights.to(device)

    if predictions.numel() == 0:
        return 0.0, 0.0

    thresholds = torch.tensor(
        [i / 100 for i in range(1, 100)],
        dtype=torch.float64,
        device=device,
    )

    order = torch.argsort(predictions)
    sorted_predictions = predictions[order]
    sorted_labels = labels[order]
    sorted_weights = weights[order]

    signal_weights = torch.where(
        sorted_labels == 1.0,
        sorted_weights,
        torch.zeros_like(sorted_weights),
    )
    background_weights = torch.where(
        sorted_labels == 0.0,
        sorted_weights,
        torch.zeros_like(sorted_weights),
    )

    cumulative_signal = torch.cumsum(signal_weights, dim=0)
    cumulative_background = torch.cumsum(background_weights, dim=0)

    total_signal = cumulative_signal[-1]
    total_background = cumulative_background[-1]

    # First position where prediction >= threshold.
    first_included = torch.searchsorted(
        sorted_predictions, thresholds, right=False
    )

    has_prefix = first_included > 0
    prefix_index = (first_included - 1).clamp(min=0)
    zeros = torch.zeros_like(first_included, dtype=torch.float64)

    excluded_signal = torch.where(
        has_prefix, cumulative_signal[prefix_index], zeros
    )
    excluded_background = torch.where(
        has_prefix, cumulative_background[prefix_index], zeros
    )

    signal = total_signal - excluded_signal
    background = total_background - excluded_background

    background_regularisation = 10.0

    radicand = 2 * (
        (signal + background + background_regularisation)
        * torch.log1p(signal / (background + background_regularisation))
        - signal
    )

    ams_values = torch.sqrt(torch.clamp(radicand, min=0.0))

    best_index = torch.argmax(ams_values)
    best_ams = ams_values[best_index].item()

    if best_ams <= 0.0:
        return 0.0, 0.0

    best_threshold = thresholds[best_index].item()

    return best_ams, best_threshold