# Neural Physics Approximator

A small neural network that learns the motion of a bouncing ball from position data alone, with no equations for gravity, momentum, or collisions. After training on simulated trajectories it can roll its own predictions forward to "dream" how a ball moves, which you can watch against the real simulation in an interactive window.

<p align="center">
  <img src="demo.gif" width="480" alt="Real physics (orange) versus the model's prediction (blue)">
  <br>
  <sub>Orange is the real simulation; blue is the model running on its own predictions. They start together and drift apart.</sub>
</p>

## The idea

A simulator drops a ball in a 2D box under gravity. It bounces off the walls and loses a little energy on each hit. I generate thousands of these runs and keep only the (x, y) positions. The network never sees velocity, gravity, or the bounce rules.

It reads 10 frames of position and predicts the next 10. From positions alone it has to pick up on momentum, the pull of gravity, and what happens at a wall.

The visualizer runs the prediction autoregressively: the model's output is fed back in as its next input, so it keeps simulating forward without ever touching the real physics again. Orange is the true simulation, blue is the model's dream. They start together and drift apart as small errors compound.

## Components

- `config.py` — physics constants and training hyperparameters
- `csv_generation.py` — Euler-integrated bouncing-ball simulator; writes the dataset to `data/trajectories.csv`
- `dataset.py` — loads the CSV and slices each trajectory into (10-frame context, 10-frame target) pairs, normalized to [0, 1]
- `model.py` — a 3-layer MLP (20 → 128 → 128 → 128 → 20)
- `train.py` — MSE loss, Adam, an 80/20 split by trajectory; saves the best checkpoint to `weights.pth`
- `visualize.py` — pygame window; click to drop a ball and compare real vs. predicted

## Setup

```
pip install -r requirements.txt
```

## Running it

```
python csv_generation.py   # build the dataset (data/trajectories.csv)
python train.py            # train, writes weights.pth
python visualize.py        # interactive demo, click to drop a ball
```

`weights.pth` is included, so you can run the visualizer straight away without regenerating the data or retraining.
