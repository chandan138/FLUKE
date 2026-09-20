import os
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from fluke.data.datasets import DataContainer

def HARDataset(**kwargs) -> DataContainer:
    with open("har_data_root.txt") as f:
        root = f.read().strip()

    X_train = pd.read_csv(os.path.join(root, "train", "X_train.txt"),
                           sep=r"\s+", header=None).values.astype("float32")
    y_train = pd.read_csv(os.path.join(root, "train", "y_train.txt"),
                           sep=r"\s+", header=None).values.ravel()
    X_test = pd.read_csv(os.path.join(root, "test", "X_test.txt"),
                          sep=r"\s+", header=None).values.astype("float32")
    y_test = pd.read_csv(os.path.join(root, "test", "y_test.txt"),
                          sep=r"\s+", header=None).values.ravel()

    y_train = (y_train - 1).astype("int64")
    y_test = (y_test - 1).astype("int64")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype("float32")
    X_test = scaler.transform(X_test).astype("float32")

    return DataContainer(
        X_train=torch.tensor(X_train, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.long),
        X_test=torch.tensor(X_test, dtype=torch.float32),
        y_test=torch.tensor(y_test, dtype=torch.long),
        num_classes=6
    )
