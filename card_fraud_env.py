"""
card_fraud_env.py
DRL Lab Assignment 1, Part 1 (MAB), Task 1: dataset preparation and the CardFraud environment.

This file is written out by Task1_Dataset_and_Environment.ipynb, so edit the notebook,
not this file. Teammates (Tasks 2 to 5) only need:

    from card_fraud_env import CardFraud, argmax_random_tie
    env = CardFraud.from_csv("processed_fraud_arms.csv", seed=G)

Actions are the integers 0 .. env.n_arms - 1. env.arm_ids[a] gives the original
arm index (cluster_idx * M + category_idx) for action a.
"""

import numpy as np
import pandas as pd

# Columns that identify a card holder or a specific transaction. They are dropped
# straight after loading and are never used.
PII_COLUMNS = [
    "Unnamed: 0", "trans_date_trans_time", "cc_num", "merchant", "first", "last",
    "gender", "street", "city", "state", "zip", "lat", "long", "city_pop", "job",
    "dob", "trans_num", "unix_time", "merch_lat", "merch_long",
]
USED_COLUMNS = ["amt", "category", "is_fraud"]
PROCESSED_COLUMNS = ["transaction_amount", "amount_cluster", "merchant_category",
                     "fraud_label", "arm_index"]


# ---------------------------------------------------------------------------
# 1. Dataset preparation
# ---------------------------------------------------------------------------

def load_raw(path):
    """Read the fraud CSV (a .zip holding one CSV also works), drop personal
    information and keep only amt, category and is_fraud."""
    raw = pd.read_csv(path)
    missing = [c for c in USED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns {missing}. Found: {list(raw.columns)}")
    dropped = [c for c in raw.columns if c not in USED_COLUMNS]
    df = raw[USED_COLUMNS].copy()
    del raw
    before = len(df)
    df = df.dropna()
    df["is_fraud"] = df["is_fraud"].astype(int)
    df["category"] = df["category"].astype(str).str.strip()
    info = {"rows_loaded": before, "rows_after_dropna": len(df), "dropped_columns": dropped}
    return df, info


def amount_clusters(amounts, L, method="quantile", seed=0):
    """Assign each amount to one of L clusters, numbered 0..L-1 from the cheapest
    to the most expensive. Returns (cluster labels, table of cluster ranges)."""
    amounts = np.asarray(amounts, dtype=float)
    if method == "quantile":
        labels, edges = pd.qcut(amounts, q=L, labels=False, retbins=True, duplicates="drop")
        labels = np.asarray(labels, dtype=int)
    elif method == "kmeans":
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=L, n_init=10, random_state=seed)
        raw_labels = km.fit_predict(amounts.reshape(-1, 1))
        # relabel so that cluster 0 has the smallest centre
        order = np.argsort(km.cluster_centers_.ravel())
        remap = np.empty(L, dtype=int)
        remap[order] = np.arange(L)
        labels = remap[raw_labels]
    else:
        raise ValueError("method must be 'quantile' or 'kmeans'")

    rows = []
    for c in range(labels.max() + 1):
        a = amounts[labels == c]
        row = {"amount_cluster": c, "min_amount": a.min(), "max_amount": a.max(),
               "transactions": len(a)}
        if method == "quantile":
            row["interval"] = f"({edges[c]:.2f}, {edges[c + 1]:.2f}]" if c else \
                              f"[{edges[c]:.2f}, {edges[c + 1]:.2f}]"
        rows.append(row)
    return labels, pd.DataFrame(rows)


def preprocess(df, L, method="quantile", seed=0):
    """Build the processed table with the five columns the assignment asks for.
    Categories are encoded 0..M-1 in alphabetical order."""
    clusters, ranges = amount_clusters(df["amt"].values, L, method=method, seed=seed)
    categories = sorted(df["category"].unique())
    M = len(categories)
    cat_index = {c: i for i, c in enumerate(categories)}
    processed = pd.DataFrame({
        "transaction_amount": df["amt"].values,
        "amount_cluster": clusters,
        "merchant_category": df["category"].values,
        "fraud_label": df["is_fraud"].values.astype(int),
    })
    processed["category_index"] = processed["merchant_category"].map(cat_index).astype(int)
    processed["arm_index"] = processed["amount_cluster"] * M + processed["category_index"]
    return processed, ranges, categories


def arm_table(processed, categories, ranges=None):
    """Transaction count, fraud count and mu_k for every valid (non-empty) arm.
    Arms with no transactions never appear in a groupby, so they are removed here."""
    t = (processed.groupby("arm_index")
         .agg(amount_cluster=("amount_cluster", "first"),
              category_index=("category_index", "first"),
              transactions=("fraud_label", "size"),
              frauds=("fraud_label", "sum"))
         .reset_index())
    t = t[t["transactions"] > 0].copy()
    t["merchant_category"] = [categories[i] for i in t["category_index"]]
    t["mu"] = t["frauds"] / t["transactions"]
    if ranges is not None:
        span = {r.amount_cluster: f"{r.min_amount:.2f} - {r.max_amount:.2f}"
                for r in ranges.itertuples()}
        t["amount_range"] = t["amount_cluster"].map(span)
    cols = ["arm_index", "amount_cluster", "category_index", "merchant_category"]
    cols += ["amount_range"] if ranges is not None else []
    cols += ["transactions", "frauds", "mu"]
    return t[cols].sort_values("arm_index").reset_index(drop=True)


def make_synthetic(n=200_000, seed=0):
    """A made-up stand-in with the same columns as the real file, ONLY for testing the
    code before the real dataset is available. Never report numbers from it."""
    rng = np.random.default_rng(seed)
    cats = ["entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
            "health_fitness", "home", "kids_pets", "misc_net", "misc_pos",
            "personal_care", "shopping_net", "shopping_pos", "travel"]
    base = dict(zip(cats, [0.002, 0.002, 0.004, 0.003, 0.014, 0.0015, 0.0015, 0.002,
                           0.014, 0.003, 0.0025, 0.017, 0.007, 0.003]))
    category = rng.choice(cats, size=n)
    amt = np.round(rng.lognormal(mean=3.8, sigma=1.1, size=n), 2) + 1.0
    p = np.array([base[c] for c in category]) * np.where(amt > 200, 6.0, 0.6)
    is_fraud = (rng.random(n) < np.clip(p, 0, 0.9)).astype(int)
    return pd.DataFrame({"cc_num": rng.integers(10**15, 10**16, size=n), "amt": amt,
                         "category": category, "first": "x", "last": "y",
                         "is_fraud": is_fraud})


# ---------------------------------------------------------------------------
# 2. Environment
# ---------------------------------------------------------------------------

def argmax_random_tie(values, rng):
    """Index of the largest value, breaking ties uniformly at random."""
    values = np.asarray(values)
    best = np.flatnonzero(values == values.max())
    return int(best[0]) if len(best) == 1 else int(rng.choice(best))


class CardFraud:
    """Stationary K-armed Bernoulli bandit built from the processed fraud data.

    One round: the agent picks a valid arm (action a in 0..K-1), the environment
    samples one transaction from that arm uniformly WITH replacement and returns its
    fraud label as the reward (+1 fraud, 0 legitimate). The environment then updates
    N(a) += 1 and Q(a) += (R - Q(a)) / N(a), where N(a) includes the current pull.

    mu (the true empirical fraud rates) is kept private. Policies should only read
    Q, N and t. Evaluation code may call true_means() for regret.
    """

    def __init__(self, arm_ids, labels_per_arm, seed=None):
        self.arm_ids = np.asarray(arm_ids, dtype=int)          # action -> original arm index
        self._labels = [np.asarray(l, dtype=np.int8) for l in labels_per_arm]
        self._sizes = np.array([len(l) for l in self._labels])
        if (self._sizes == 0).any():
            raise ValueError("Every arm must hold at least one transaction")
        self.n_arms = len(self.arm_ids)
        self._mu = np.array([l.mean() for l in self._labels])
        self.mu_star = float(self._mu.max())
        self.optimal_actions = np.flatnonzero(np.isclose(self._mu, self.mu_star))
        self.reset(seed)

    @classmethod
    def from_processed(cls, processed, seed=None):
        groups = processed.groupby("arm_index")["fraud_label"]
        arm_ids, labels = zip(*[(k, g.values) for k, g in groups])
        return cls(arm_ids, labels, seed=seed)

    @classmethod
    def from_csv(cls, path, seed=None):
        return cls.from_processed(pd.read_csv(path), seed=seed)

    def reset(self, seed=None):
        """Fresh estimates and counts for a new run. Q starts at zero.
        Returns None, because a bandit has no state to observe."""
        if seed is not None or not hasattr(self, "rng"):
            self.rng = np.random.default_rng(seed)
        self.Q = np.zeros(self.n_arms)
        self.N = np.zeros(self.n_arms, dtype=int)
        self.t = 0
        self.cumulative_reward = 0
        self.cumulative_regret = 0.0
        return None

    def step(self, action):
        """Pull arm `action`, return the reward (0 or 1) and update N and Q."""
        a = int(action)
        if not 0 <= a < self.n_arms:
            raise IndexError(f"action must be in 0..{self.n_arms - 1}, got {action}")
        idx = self.rng.integers(self._sizes[a])                 # with replacement
        reward = int(self._labels[a][idx])
        self.t += 1
        self.N[a] += 1
        self.Q[a] += (reward - self.Q[a]) / self.N[a]
        self.cumulative_reward += reward
        self.cumulative_regret += self.mu_star - self._mu[a]   # pseudo-regret
        return reward

    def true_means(self):
        """Empirical fraud probabilities mu_k. For evaluation only, not for policies."""
        return self._mu.copy()

    def greedy_action(self):
        """Arm with the highest current estimate Q, ties broken at random."""
        return argmax_random_tie(self.Q, self.rng)
