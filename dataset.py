import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from config import WALL_MIN, WALL_MAX, CONTEXT_STEPS, PREDICT_STEPS

WALL_RANGE = WALL_MAX - WALL_MIN


def normalize(frames):
    return ((frames.astype(np.float32) - WALL_MIN) / WALL_RANGE)


def load_data():
    df = pd.read_csv("data/trajectories.csv")
    train_ids, test_ids = train_test_split(df['trajectory_id'].unique(),
                                           test_size=0.2, random_state=42)

    def make_samples(subset):
        inputs, targets = [], []
        for _, group in subset.groupby('trajectory_id', sort=False):
            frames = normalize(group[['x', 'y']].values)
            for i in range(len(frames) - CONTEXT_STEPS - PREDICT_STEPS + 1):
                inputs.append(frames[i : i + CONTEXT_STEPS])
                targets.append(frames[i + CONTEXT_STEPS : i + CONTEXT_STEPS + PREDICT_STEPS])
        return np.array(inputs, dtype=np.float32), np.array(targets, dtype=np.float32)

    X_train, Y_train = make_samples(df[df['trajectory_id'].isin(train_ids)])
    X_test,  Y_test  = make_samples(df[df['trajectory_id'].isin(test_ids)])
    return X_train, Y_train, X_test, Y_test
