import os, csv, random, config

OUTPUT_PATH = "data/trajectories.csv"


def simulate_trajectory(vx0, vy0):
    x  = random.uniform(config.WALL_MIN, config.WALL_MAX)
    y  = random.uniform(config.WALL_MIN, config.WALL_MAX)
    vx, vy = vx0, vy0

    trajectory = []
    for step in range(config.STEPS_PER_TRAJ):
        trajectory.append((step, x, y))

        vy += config.GRAVITY * config.DT

        x_new = x + vx * config.DT
        if x_new < config.WALL_MIN:
            t_hit = (config.WALL_MIN - x) / vx
            vx = -vx * config.RESTITUTION
            x  = config.WALL_MIN + vx * (config.DT - t_hit)
        elif x_new > config.WALL_MAX:
            t_hit = (config.WALL_MAX - x) / vx
            vx = -vx * config.RESTITUTION
            x  = config.WALL_MAX + vx * (config.DT - t_hit)
        else:
            x = x_new

        y_new = y + vy * config.DT
        if y_new < config.WALL_MIN:
            t_hit = (config.WALL_MIN - y) / vy
            vy = -vy * config.RESTITUTION
            y  = config.WALL_MIN + vy * (config.DT - t_hit)
        elif y_new > config.WALL_MAX:
            t_hit = (config.WALL_MAX - y) / vy
            vy = -vy * config.RESTITUTION
            y  = config.WALL_MAX + vy * (config.DT - t_hit)
        else:
            y = y_new

    return trajectory


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trajectory_id", "step", "x", "y"])
        for i in range(config.NUM_TRAJECTORIES):
            vx0 = random.uniform(-10.0, 10.0)
            vy0 = random.uniform(-5.0,   5.0)
            for step, x, y in simulate_trajectory(vx0, vy0):
                writer.writerow([i, step, x, y])
            if (i + 1) % 500 == 0:
                print(f"Generated {i+1}/{config.NUM_TRAJECTORIES} trajectories")
    print(f"Done. Saved to '{OUTPUT_PATH}'")


if __name__ == "__main__":
    main()
