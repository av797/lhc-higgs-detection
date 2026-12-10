import os
import pandas as pd
import torch


project_directory = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

results_directory = os.path.join(
    project_directory, "higgs", "results_melis"
)

data_path = os.path.join(
    results_directory, "processed_data_melis.pt"
)

print("Loading:", data_path)
data = torch.load(data_path, map_location="cpu", weights_only=False)

feature_columns = data["feature_columns"]


def to_frame(X, y, w):
    frame = pd.DataFrame(
        X.numpy(), columns=feature_columns
    )
    frame["Label"] = y.numpy()
    frame["Weight"] = w.numpy()
    return frame


train_frame = to_frame(
    data["X_train_base"], data["y_train"], data["w_train"]
)
test_frame = to_frame(
    data["X_test_base"], data["y_test"], data["w_test"]
)

train_csv = os.path.join(
    results_directory, "processed_data_melis_train.csv"
)
test_csv = os.path.join(
    results_directory, "processed_data_melis_test.csv"
)

train_frame.to_csv(train_csv, index=False)
test_frame.to_csv(test_csv, index=False)

print("\nSaved:")
print(train_csv, train_frame.shape)
print(test_csv, test_frame.shape)
print("\nColumns:", list(train_frame.columns))