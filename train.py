import torch
from torch.utils.data import DataLoader, TensorDataset
from dataset import load_data
from model import PhysicsModel
from config import LEARNING_RATE, EPOCHS, HIDDEN_SIZE


def train():
    X_train, Y_train, X_test, Y_test = load_data()

    model     = PhysicsModel(HIDDEN_SIZE)
    loss_fn   = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    X_train = torch.tensor(X_train)
    Y_train = torch.tensor(Y_train)
    X_test  = torch.tensor(X_test)
    Y_test  = torch.tensor(Y_test)

    loader    = DataLoader(TensorDataset(X_train, Y_train), batch_size=256, shuffle=True)
    best_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for X, Y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(X), Y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(X)

        model.eval()
        with torch.no_grad():
            idx       = torch.randperm(len(X_test))[:2000]
            test_loss = loss_fn(model(X_test[idx]), Y_test[idx]).item()

        print(f"Epoch {epoch+1}/{EPOCHS}  train={total/len(X_train):.6f}  test={test_loss:.6f}")

        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(), "weights.pth")
            print(f"  saved (best={best_loss:.6f})")


if __name__ == "__main__":
    train()
