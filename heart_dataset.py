import pandas as pd, torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from fluke.data.datasets import DataContainer

def HeartDataset(**kwargs) -> DataContainer:   # <-- accepts and ignores path, etc.
    df = pd.read_csv("Heart.csv")

    df = df.drop(columns=["Unnamed: 0"])
    df = df.dropna()

    y = (df["AHD"] == "Yes").astype(int).values
    X = df.drop(columns=["AHD"])
    X = pd.get_dummies(X, columns=["ChestPain", "Thal"], drop_first=False)

    print("Final feature count:", X.shape[1])

    X = X.values.astype("float32")
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return DataContainer(
        X_train=torch.tensor(X_train, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.long),
        X_test=torch.tensor(X_test, dtype=torch.float32),
        y_test=torch.tensor(y_test, dtype=torch.long),
        num_classes=2
    )