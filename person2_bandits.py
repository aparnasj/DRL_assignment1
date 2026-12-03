"""
Person 2 — Tasks 2 and 3: Uniform Random, Greedy and epsilon-Greedy.

Place this file, card_fraud_env.py and processed_fraud_arms.csv in the same
folder, then run:
    python person2_bandits.py

The experiment uses 50,000 rounds INCLUDING the initial one-pull-per-arm
phase for Greedy and epsilon-Greedy. Uniform Random selects uniformly at
random on every round and has no forced initialization.

Outputs:
    person2_results.csv          one row per strategy/seed
    person2_mean_curves.csv      mean cumulative curves by strategy/round
    person2_reward.png           mean cumulative reward plot
    person2_regret.png           mean cumulative pseudo-regret plot
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from card_fraud_env import CardFraud

# --------------------------- Experiment settings ---------------------------
DATA_PATH = "processed_fraud_arms.csv"
GROUP_NUMBER = 11                 # Confirm this matches your group's G
N_ROUNDS = 50_000                 # Includes initialization
SEEDS = [GROUP_NUMBER + i for i in range(5)]
EPSILONS = [0.01, 0.05, 0.10]
OUTPUT_DIR = Path("person2_outputs")


def strategy_names():
    return ["Uniform Random", "Greedy"] + [
        f"epsilon-Greedy (epsilon={eps:.2f})" for eps in EPSILONS
    ]


def run_one(env, strategy, seed, n_rounds=N_ROUNDS):
    """Run one reproducible strategy/seed combination."""
    env.reset(seed=seed)
    K = env.n_arms

    if n_rounds < K and strategy != "Uniform Random":
        raise ValueError(
            f"{n_rounds=} is smaller than K={K}; cannot initialize every arm."
        )

    rewards = np.zeros(n_rounds, dtype=np.int8)
    cumulative_reward = np.zeros(n_rounds, dtype=np.int64)
    cumulative_regret = np.zeros(n_rounds, dtype=float)
    optimal_pulls = np.zeros(n_rounds, dtype=np.int64)

    # Greedy and epsilon-Greedy: pull each available arm exactly once first.
    # These K initialization pulls are part of the 50,000-round budget.
    if strategy != "Uniform Random":
        for action in range(K):
            t = env.t
            reward = env.step(action)
            rewards[t] = reward
            optimal_pulls[t] = int(action in env.optimal_actions)
            cumulative_reward[t] = env.cumulative_reward
            cumulative_regret[t] = env.cumulative_regret

    # Remaining rounds follow the selected policy.
    while env.t < n_rounds:
        if strategy == "Uniform Random":
            action = int(env.rng.integers(K))
        elif strategy == "Greedy":
            action = env.greedy_action()
        elif strategy.startswith("epsilon-Greedy"):
            epsilon = float(strategy.split("=")[1].rstrip(")"))
            if env.rng.random() < epsilon:
                action = int(env.rng.integers(K))
            else:
                action = env.greedy_action()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        t = env.t
        rewards[t] = env.step(action)
        optimal_pulls[t] = int(action in env.optimal_actions)
        cumulative_reward[t] = env.cumulative_reward
        cumulative_regret[t] = env.cumulative_regret

    return {
        "strategy": strategy,
        "seed": seed,
        "cumulative_reward": cumulative_reward,
        "cumulative_regret": cumulative_regret,
        "optimal_pulls": optimal_pulls,
        "total_reward": int(env.cumulative_reward),
        "total_regret": float(env.cumulative_regret),
        "optimal_pull_pct": 100.0 * float(optimal_pulls.sum()) / n_rounds,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    env = CardFraud.from_csv(DATA_PATH, seed=GROUP_NUMBER)
    K = env.n_arms
    print(f"Loaded {DATA_PATH}: K={K} valid arms")
    print(f"Rounds per run: {N_ROUNDS}; seeds: {SEEDS}")
    print(f"Optimal action(s): {env.optimal_actions.tolist()}")
    print(f"Original optimal arm ID(s): {env.arm_ids[env.optimal_actions].tolist()}")
    print(f"Best empirical fraud probability mu*: {env.mu_star:.6f}")

    names = strategy_names()
    runs = []
    curve_rows = []

    for strategy in names:
        for seed in SEEDS:
            print(f"Running {strategy}, seed={seed} ...")
            result = run_one(env, strategy, seed)
            runs.append({
                "strategy": strategy,
                "seed": seed,
                "rounds": N_ROUNDS,
                "total_reward": result["total_reward"],
                "total_pseudo_regret": result["total_regret"],
                "optimal_pull_pct": result["optimal_pull_pct"],
            })
            for round_no in range(1, N_ROUNDS + 1):
                curve_rows.append({
                    "strategy": strategy,
                    "seed": seed,
                    "round": round_no,
                    "cumulative_reward": int(result["cumulative_reward"][round_no - 1]),
                    "cumulative_pseudo_regret": float(result["cumulative_regret"][round_no - 1]),
                })

    results = pd.DataFrame(runs)
    results.to_csv(OUTPUT_DIR / "person2_results.csv", index=False)

    curves = pd.DataFrame(curve_rows)
    mean_curves = (
        curves.groupby(["strategy", "round"], as_index=False)
        .agg(
            mean_cumulative_reward=("cumulative_reward", "mean"),
            std_cumulative_reward=("cumulative_reward", "std"),
            mean_cumulative_regret=("cumulative_pseudo_regret", "mean"),
            std_cumulative_regret=("cumulative_pseudo_regret", "std"),
        )
    )
    mean_curves.to_csv(OUTPUT_DIR / "person2_mean_curves.csv", index=False)

    summary = (
        results.groupby("strategy", sort=False)
        .agg(
            mean_reward=("total_reward", "mean"),
            std_reward=("total_reward", "std"),
            mean_pseudo_regret=("total_pseudo_regret", "mean"),
            std_pseudo_regret=("total_pseudo_regret", "std"),
            mean_optimal_pull_pct=("optimal_pull_pct", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "person2_summary.csv", index=False)
    print("\nMean results across seeds:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    # Plot mean curves; standard deviation is shown as a shaded band.
    for metric, std_metric, ylabel, title, filename in [
        ("mean_cumulative_reward", "std_cumulative_reward",
         "Mean cumulative reward", "Cumulative reward by strategy", "person2_reward.png"),
        ("mean_cumulative_regret", "std_cumulative_regret",
         "Mean cumulative pseudo-regret", "Cumulative pseudo-regret by strategy", "person2_regret.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))
        for strategy in names:
            part = mean_curves[mean_curves["strategy"] == strategy]
            x = part["round"].to_numpy()
            y = part[metric].to_numpy()
            sd = part[std_metric].fillna(0).to_numpy()
            ax.plot(x, y, label=strategy, linewidth=1.7)
            ax.fill_between(x, y - sd, y + sd, alpha=0.12)
        ax.set_xlabel("Round")
        ax.set_ylabel(ylabel)
        ax.set_title(title + f" (mean ± 1 SD, {len(SEEDS)} seeds)")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / filename, dpi=180)
        plt.close(fig)

    print(f"\nSaved outputs to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
