# Context: DRL Lab Assignment 1, Part 1 (Multi-Armed Bandit), BITS Pilani WILP

I'm building the MAB part (6 marks) of a group assignment, due Dec 12, 2026, in one Jupyter
notebook, `mab_master.ipynb`. All five tasks are built and have run on the real data; the full notebook
(code and write-up cells) is at the end of this file. Help me review it and rewrite the
draft discussion cells in my own words.

## Problem

A bank has limited fraud-investigation capacity. Each arm is a combination of transaction
amount range and merchant category. Pulling an arm investigates one transaction from that
segment; the reward is 1 if it is fraud and 0 otherwise. The goal is to maximise cumulative
fraud discoveries over a fixed budget of rounds. It is an investigation scheduling problem,
not a classification problem.

## Settings

- Group number G = 157, so L = (157 mod 3) + 3 = 4 amount clusters.
- `random.seed(157)` and `numpy.random.seed(157)`.
- T = 50,000 rounds per run, including the opening one-pull-per-arm round.
- Run seeds: 157, 158, 159, 160, 161 (the same list for every configuration).
- ε values: 0.01, 0.05, 0.10. UCB c values: 2 and 0.1.

## Assignment rules for the environment

- Sample one transaction uniformly with replacement from the chosen arm; reward = its
  fraud label. Sampling with replacement keeps the environment stationary.
- Estimate update: Q(k) ← Q(k) + (R − Q(k)) / N(k), where N(k) includes the current pull.
- Estimates start at zero; ties are broken randomly; every run starts with fresh
  estimates and counts.
- The empirical fraud probabilities μ_k are hidden from the policies and used only by the
  environment and the evaluation code.

## Tasks

1. (1 mark) Display G, L, M, valid arm count, first 10 processed rows, transaction
   count and fraud probability for every arm. Implement the environment. Explain why this
   is a bandit and not a sequential MDP.
2. (1 mark) Uniform Random and Greedy. Greedy pulls every valid arm once, then always
   picks the highest estimate. 50,000 rounds each, including initialisation. Evaluate
   cumulative reward and regret.
3. (1.5 marks) ε-Greedy with ε = 0.01, 0.05, 0.10. Pull each valid arm once first.
   50,000 rounds including initialisation. Analyse the effect of ε.
4. (1.5 marks) UCB: A_t = argmax_k [Q_t(k) + c·sqrt(ln(t) / N_t(k))], with counts and
   estimates from before the current selection. Pull each valid arm once first. Use c = 2
   and one other value. 50,000 rounds including initialisation. Analyse the influence of c.
5. (1 mark) At least 5 independent runs per configuration with reproducible seeds.
   - Cumulative reward = sum of observed rewards.
   - Cumulative pseudo-regret = Σ_t (μ* − μ_{A_t}), μ* = maximum empirical fraud rate.
   - Plot mean cumulative reward and mean cumulative regret vs rounds, all configurations.
   - Table: final mean reward, mean regret, % of pulls on optimal arms (include all ties).
   - Discuss: which strategy finds high-risk segments best, highest reward, lowest regret;
     the influence of exploration; why Greedy may fail with rare rewards.
   - Discuss conceptually how the algorithms would behave if fraud probabilities changed
     over time (no implementation needed).

That is 7 configurations: Random, Greedy, ε-Greedy × 3, UCB × 2.

## Conventions

- Cell 1 prints the execution timestamp and the virtual machine ID (the final run happens
  in the university's Prayogshala virtual lab). Cell 2 holds every setting.
- Code as functions and classes, not loose cells; modularity is marked.
- Each policy has `select(t)` and `update(arm, reward)`. One function
  `run(policy, env, T, seed)` returns the chosen arm and reward for every round.
- Policies choose only among `env.valid_arms`. Estimates Q and counts N are kept by the
  policies, not the environment.
- Regret uses the true μ of the chosen arm, not the observed reward.
- A clean-kernel re-run must give identical numbers.
- Commented code; show representative iteration output, not all 50,000 rounds.

## Deliverable

A PDF named "Team 157 – MAB" with: formulation, commented source code, implementation
details, representative iteration outputs, convergence plots, results, comparative
analysis, seeds and parameters, and timestamped Prayogshala screenshots. Marking:
correctness, originality, modularity, reproducibility, visualisation, interpretation.
Discussion answers must be in my own words, based on my own plots.

# Dataset (measured on the real file)

## File

- `fraudDataset.csv`, about 87 MB, 555,719 rows, no missing values in the used columns.
- Columns (12): unnamed index, `trans_date_trans_time`, `cc_num`, `merchant`, `category`,
  `amt`, `first`, `last`, `gender`, `job`, `trans_num`, `is_fraud`.
- Only `amt`, `category`, `is_fraud` are read, so the personal columns never enter memory.
- Overall fraud rate: 0.386% (2,145 frauds).

## Arms

- M = 14 merchant categories, numbered alphabetically:
  0 entertainment, 1 food_dining, 2 gas_transport, 3 grocery_net, 4 grocery_pos,
  5 health_fitness, 6 home, 7 kids_pets, 8 misc_net, 9 misc_pos, 10 personal_care,
  11 shopping_net, 12 shopping_pos, 13 travel
- arm index = cluster × 14 + category index.
- Valid arms: 55 of 56. Arm 4 (cluster 0 × grocery_pos) is empty and removed.

## Amount clusters (quantiles, `pd.qcut(amt, q=4, labels=False)`)

| Cluster | Amount range | Transactions | Fraud rate |
|---|---|---|---|
| 0 | 1.00 – 9.63 | 139,027 | 0.097% |
| 1 | 9.64 – 47.29 | 138,836 | 0.226% |
| 2 | 47.30 – 83.01 | 138,952 | 0.020% |
| 3 | 83.02 – 22,768.11 | 138,904 | 1.201% |

## Arms with at least one fraud (22 arms), sorted by fraud probability

| Arm | Cluster | Category | Transactions | Frauds | mu |
|---|---|---|---|---|---|
| 2 | 0 | gas_transport | 63 | 63 | 1.000000 |
| 3 | 0 | grocery_net | 182 | 12 | 0.065934 |
| 53 | 3 | shopping_net | 10,241 | 506 | 0.049409 |
| 50 | 3 | misc_net | 7,175 | 267 | 0.037213 |
| 27 | 1 | travel | 774 | 17 | 0.021964 |
| 54 | 3 | shopping_pos | 11,780 | 213 | 0.018081 |
| 46 | 3 | grocery_pos | 39,055 | 485 | 0.012418 |
| 16 | 1 | gas_transport | 8,414 | 91 | 0.010815 |
| 43 | 3 | food_dining | 7,117 | 54 | 0.007587 |
| 37 | 2 | misc_pos | 2,437 | 16 | 0.006565 |
| 42 | 3 | entertainment | 10,284 | 59 | 0.005737 |
| 48 | 3 | home | 12,126 | 67 | 0.005525 |
| 24 | 1 | personal_care | 15,569 | 58 | 0.003725 |
| 17 | 1 | grocery_net | 7,836 | 29 | 0.003701 |
| 19 | 1 | health_fitness | 14,134 | 52 | 0.003679 |
| 21 | 1 | kids_pets | 19,285 | 64 | 0.003319 |
| 51 | 3 | misc_pos | 6,566 | 17 | 0.002589 |
| 9 | 0 | misc_pos | 15,762 | 36 | 0.002284 |
| 13 | 0 | travel | 14,220 | 23 | 0.001617 |
| 38 | 2 | personal_care | 8,616 | 12 | 0.001393 |
| 23 | 1 | misc_pos | 9,809 | 3 | 0.000306 |
| 7 | 0 | kids_pets | 5,252 | 1 | 0.000190 |

## Arms with zero frauds (33 arms, mu = 0)

0, 1, 5, 6, 8, 10, 11, 12, 14, 15, 18, 20, 22, 25, 26, 28, 29, 30, 31, 32, 33, 34, 35,
36, 39, 40, 41, 44, 45, 47, 49, 52, 55.
Sizes range from 72 transactions (arm 41) to 41,747 (arm 30).

## Key finding that shapes Tasks 2 to 5

- μ* = 1.0, on a single optimal arm: arm 2 (amounts 1.00–9.63 × gas_transport). All 63 of
  its transactions are fraud. The second-best arm has μ = 0.066.
- The opening one-pull-per-arm round always returns reward 1 from arm 2 and almost always
  0 from every other arm, so Greedy locks onto the true best arm at once.
- The question "why Greedy may fail with rare rewards" must be answered conceptually,
  because Greedy will not fail on this data.
- This comes from quantile clustering, which the brief allows. K-means would place the
  amount boundaries elsewhere; it has not been tried.

# Results (five-run means, seeds 157 to 161, T = 50,000)

| Configuration | Mean reward | Mean regret | Pulls on the optimal arm |
|---|---|---|---|
| Greedy | 49,946.0 | 53.93 | 99.89% |
| UCB (c = 0.1) | 49,946.0 | 53.93 | 99.89% |
| ε-Greedy (0.01) | 49,445.8 | 554.29 | 98.89% |
| UCB (c = 2) | 47,773.6 | 2,227.46 | 95.52% |
| ε-Greedy (0.05) | 47,466.6 | 2,532.23 | 94.91% |
| ε-Greedy (0.10) | 45,045.4 | 4,956.28 | 90.04% |
| Random | 1,138.0 | 48,862.41 | 1.79% |

Supplementary experiment with arm 2 removed (54 arms, μ* = 0.066 on arm 3): mean regret
UCB (c = 0.1) 289.65, ε-Greedy (0.10) 674.84, ε-Greedy (0.05) 708.91, ε-Greedy (0.01) 906.25,
Greedy 1,886.37 (0.01% of pulls on the best arm), UCB (c = 2) 2,959.88, Random 3,054.29.

# The notebook as built


```python
# Cell 1: execution timestamp and virtual machine ID (required by the submission rules)
import datetime, getpass, os, platform, socket, uuid


def print_run_header():
    """Print when and where this notebook is being executed."""
    machine_id = "not available"
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        if os.path.exists(path):
            with open(path) as fh:
                machine_id = fh.read().strip()
            break
    print("Execution timestamp :", datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"))
    print("VM hostname         :", socket.gethostname())
    print("VM machine ID       :", machine_id)
    print("VM MAC address      :", ":".join(f"{(uuid.getnode() >> s) & 0xff:02x}" for s in range(40, -8, -8)))
    print("User                :", getpass.getuser())
    print("Platform            :", platform.platform())
    print("Python              :", platform.python_version())


print_run_header()
```

# DRL Lab Assignment 1, Part 1: Multi-Armed Bandit

**Adaptive credit card fraud investigation** · Team 157

A bank can investigate only a limited number of transactions. Every combination of
*amount range* and *merchant category* is one arm. Pulling an arm means investigating one
transaction drawn from that segment; the reward is 1 if it is fraudulent and 0 otherwise.
The goal is to maximise the number of frauds found in a fixed budget of rounds.

```python
# Cell 2: every setting used in this notebook lives here
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

G = 157                                   # group number
L = (G % 3) + 3                           # number of amount clusters
T = 50_000                                # rounds per run, including the opening pulls
RUN_SEEDS = [G + i for i in range(5)]     # one seed per independent run
EPSILONS = [0.01, 0.05, 0.10]             # epsilon-Greedy settings (Task 3)
UCB_CS = [2.0, 0.1]                       # UCB exploration constants (Task 4)

RAW_COLUMNS = ["amt", "category", "is_fraud"]            # the only columns ever read
DATA_FILE = Path("../data-set/fraudDataset.csv")   # path relative to this notebook

random.seed(G)
np.random.seed(G)

print(f"G = {G}  ->  G mod 3 = {G % 3}  ->  L = {L} amount clusters")
print(f"T = {T:,} rounds per run | run seeds = {RUN_SEEDS}")
print(f"epsilon values = {EPSILONS} | UCB c values = {UCB_CS}")
print(f"numpy {np.__version__} | pandas {pd.__version__}")
```

## Task 1: Dataset and environment design

### 1.1 Load the data without personal information

The raw file holds names, card numbers, addresses and dates of birth. None of them is
needed, so only `amt`, `category` and `is_fraud` are read from disk; the personal columns
never enter memory.

```python
def load_transactions(path):
    """Read only the three non-personal columns and drop rows that miss any of them."""
    all_columns = list(pd.read_csv(path, nrows=0).columns)
    dropped = [c for c in all_columns if c not in RAW_COLUMNS]
    df = pd.read_csv(path, usecols=RAW_COLUMNS)[RAW_COLUMNS]
    rows_read = len(df)
    df = df.dropna().reset_index(drop=True)
    df["is_fraud"] = df["is_fraud"].astype(int)
    print(f"File                : {path}")
    print(f"Columns in file     : {len(all_columns)}")
    print(f"Columns kept        : {RAW_COLUMNS}")
    print(f"Columns never read  : {dropped}")
    print(f"Rows read           : {rows_read:,} | rows with a missing value dropped: {rows_read - len(df):,}")
    print(f"Overall fraud rate  : {df['is_fraud'].mean():.4%} ({df['is_fraud'].sum():,} frauds)")
    return df


raw = load_transactions(DATA_FILE)
```

### 1.2 Build the arms

* **Amount clusters**: quantile discretisation into `L` bins, so every cluster holds about
  the same number of transactions. Quantiles are deterministic and need no extra seed.
* **Merchant categories**: sorted alphabetically and numbered from zero.
* **Arm index** = cluster index × M + category index.

```python
def build_arms(df, n_clusters):
    """Add cluster, category and arm columns. Returns (processed frame, cluster ranges, category names)."""
    cluster = pd.qcut(df["amt"], q=n_clusters, labels=False, duplicates="drop")
    categories = sorted(df["category"].unique())
    category_code = df["category"].map({name: i for i, name in enumerate(categories)})

    processed = pd.DataFrame({
        "transaction_amount": df["amt"],
        "amount_cluster": cluster.astype(int),
        "merchant_category": df["category"],
        "fraud_label": df["is_fraud"],
        "arm_index": cluster.astype(int) * len(categories) + category_code.astype(int),
    })
    ranges = (processed.groupby("amount_cluster")["transaction_amount"]
              .agg(min_amount="min", max_amount="max", transactions="count"))
    ranges["fraud_rate"] = processed.groupby("amount_cluster")["fraud_label"].mean()
    return processed, ranges, categories


def summarise_arms(processed, n_clusters, categories):
    """One row per possible arm: size, frauds and empirical fraud probability mu_k."""
    M = len(categories)
    stats = (processed.groupby("arm_index")["fraud_label"]
             .agg(transactions="count", frauds="sum", mu="mean"))
    table = pd.DataFrame({"arm_index": range(n_clusters * M)})
    table["amount_cluster"] = table["arm_index"] // M
    table["merchant_category"] = [categories[i % M] for i in table["arm_index"]]
    table = table.join(stats, on="arm_index")
    table["transactions"] = table["transactions"].fillna(0).astype(int)
    table["frauds"] = table["frauds"].fillna(0).astype(int)
    return table


processed, cluster_ranges, CATEGORIES = build_arms(raw, L)
M = len(CATEGORIES)
assert processed["amount_cluster"].nunique() == L, "quantile edges collapsed: fewer clusters than L"

all_arms = summarise_arms(processed, L, CATEGORIES)
arm_table = all_arms[all_arms["transactions"] > 0].reset_index(drop=True)   # empty arms removed
VALID_ARMS = arm_table["arm_index"].to_numpy()

print(f"G = {G} | L = {L} | M = {M} | possible arms L x M = {L * M} | valid arms = {len(VALID_ARMS)}"
      f" | empty arms removed = {L * M - len(VALID_ARMS)}")
print("\nAmount range of each cluster:")
display(cluster_ranges.style.format({"min_amount": "{:,.2f}", "max_amount": "{:,.2f}",
                                     "transactions": "{:,}", "fraud_rate": "{:.4%}"}))
print("Category encoding:", {i: name for i, name in enumerate(CATEGORIES)})
```

```python
print("First 10 processed rows:")
display(processed.head(10))
```

```python
print(f"Transaction count and empirical fraud probability for all {len(arm_table)} valid arms:")
with pd.option_context("display.max_rows", None):
    display(arm_table.style.format({"transactions": "{:,}", "frauds": "{:,}", "mu": "{:.5f}"}))

mu_star = arm_table["mu"].max()
optimal = arm_table[np.isclose(arm_table["mu"], mu_star)]
print(f"mu* = {mu_star:.5f} | optimal arm(s): {optimal['arm_index'].tolist()}"
      f" | lowest mu = {arm_table['mu'].min():.5f} | arms with mu = 0: {(arm_table['mu'] == 0).sum()}")
```

```python
def plot_arm_rates(arm_table, n_clusters, categories):
    """Heatmap of mu_k over amount cluster (rows) and merchant category (columns)."""
    M = len(categories)
    grid = np.full((n_clusters, M), np.nan)
    grid[arm_table["amount_cluster"], arm_table["arm_index"] % M] = arm_table["mu"]
    fig, ax = plt.subplots(figsize=(1.0 * M + 2, 0.8 * n_clusters + 1.5))
    image = ax.imshow(grid, aspect="auto", cmap="viridis")
    ax.set_xticks(range(M))
    ax.set_xticklabels(categories, rotation=45, ha="right")
    ax.set_yticks(range(n_clusters))
    ax.set_ylabel("amount cluster")
    ax.set_title("Empirical fraud probability per arm (hidden from the policies)")
    threshold = np.nanmax(grid) / 2
    for r in range(n_clusters):
        for c in range(M):
            if not np.isnan(grid[r, c]):
                ax.text(c, r, f"{grid[r, c]:.3f}", ha="center", va="center", fontsize=8,
                        color="black" if grid[r, c] > threshold else "white")
    fig.colorbar(image, ax=ax, label="fraud probability")
    fig.tight_layout()
    plt.show()


plot_arm_rates(arm_table, L, CATEGORIES)
```

### 1.3 The `CardFraud` environment

`step(arm)` draws one transaction uniformly **with replacement** from the chosen arm and
returns its fraud label. Because nothing is removed, every arm keeps the same fraud
probability for the whole run, so the environment is stationary.

The labels of each arm are stored once as a NumPy array, so a pull is a single random
index and no DataFrame filtering happens inside the loop. The true probabilities are kept
in a private attribute; policies only ever see the reward.

```python
class CardFraud:
    """Stationary Bernoulli bandit built from the processed transactions."""

    def __init__(self, processed, seed=G):
        groups = processed.groupby("arm_index")["fraud_label"]
        self._labels = {int(arm): labels.to_numpy(dtype=np.int8) for arm, labels in groups}
        self._mu = {arm: float(labels.mean()) for arm, labels in self._labels.items()}
        self.valid_arms = np.array(sorted(self._labels))
        self.n_arms = len(self.valid_arms)
        self.reset(seed)

    def reset(self, seed=G):
        """Start a fresh run: new random stream, round counter and pull counts back to zero."""
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.pull_counts = {int(arm): 0 for arm in self.valid_arms}

    def step(self, action):
        """Investigate one transaction from arm `action`; return 1 for fraud, 0 otherwise."""
        labels = self._labels.get(int(action))
        if labels is None:
            raise ValueError(f"arm {action} is not a valid arm")
        reward = int(labels[self.rng.integers(labels.size)])
        self.t += 1
        self.pull_counts[int(action)] += 1
        return reward

    def true_means(self):
        """Empirical fraud probabilities. For evaluation code only, never for a policy."""
        return dict(self._mu)


env = CardFraud(processed)
print(f"CardFraud ready: {env.n_arms} valid arms, indices {env.valid_arms.tolist()}")
```

```python
def check_environment(env, arm_table, pulls=20_000, seed=G):
    """Verify the environment against the arm table and show a few sample pulls."""
    # 1. same arms and same probabilities as the table above
    assert env.valid_arms.tolist() == arm_table["arm_index"].tolist()
    assert np.allclose([env.true_means()[a] for a in env.valid_arms], arm_table["mu"])

    # 2. an invalid arm is rejected
    try:
        env.step(-1)
        raise AssertionError("invalid arm was accepted")
    except ValueError as err:
        print("Invalid arm rejected :", err)

    # 3. the same seed gives the same rewards
    best = int(arm_table.loc[arm_table["mu"].idxmax(), "arm_index"])
    env.reset(seed); first = [env.step(best) for _ in range(pulls)]
    env.reset(seed); second = [env.step(best) for _ in range(pulls)]
    assert first == second
    print(f"Reproducible         : two runs with seed {seed} gave identical rewards")

    # 4. the observed reward rate is close to the hidden probability
    mu = env.true_means()[best]
    print(f"Arm {best}: {pulls:,} pulls -> observed rate {np.mean(first):.4f}, true mu {mu:.4f}")

    # 5. a few individual pulls
    env.reset(seed)
    sample_arms = env.valid_arms[:5].tolist()
    print("Sample pulls (arm -> reward):", [(a, env.step(a)) for a in sample_arms])
    print(f"Round counter after the sample pulls: t = {env.t}")
    env.reset(seed)


check_environment(env, arm_table)
```

### 1.4 Why this is a bandit and not a sequential MDP

> Draft: rewrite in your own words before submission.

* **No state that the action changes.** An MDP needs a state that evolves as a result of
  the chosen action. Here every round looks the same: the same arms with the same fraud
  probabilities. Investigating a segment now does not change what any segment will pay
  later, because transactions are sampled with replacement.
* **Rewards are immediate and independent.** The reward of a pull depends only on the arm
  pulled in that round. There are no delayed consequences, so there is nothing to plan
  over and no need for a value of future states.
* **The only difficulty is not knowing the probabilities.** The problem is the trade-off
  between trying segments to learn their fraud rate (exploration) and investigating the
  segment that currently looks best (exploitation). That is the bandit problem, which is
  an MDP with a single state.
* **What would make it an MDP.** If investigating a segment used it up, changed fraudsters'
  behaviour, or if the remaining budget or a queue of pending cases affected the reward,
  the decision would depend on a state and sequential planning would be needed.

## Task 2: Random and Greedy strategies

### 2.1 Policies and the run loop

Every policy keeps its own estimate `Q(k)` and pull count `N(k)` for each valid arm and
exposes two methods: `select(t)` picks the arm for round `t`, and `update(arm, reward)`
applies the incremental mean `Q(k) ← Q(k) + (R − Q(k)) / N(k)`, with `N(k)` already
counting the current pull.

* **Random**: picks one of the valid arms uniformly in every round. It never uses its estimates.
* **Greedy**: rounds 1 to K pull each of the K valid arms once, in arm-index order. From
  round K + 1 on it picks the arm with the highest estimate, breaking ties at random.

`T = 50,000` includes the K opening rounds.

```python
class Policy:
    """Base class: holds the estimate Q(k) and pull count N(k) of every valid arm."""

    name = "policy"

    def __init__(self, valid_arms):
        self.arms = np.asarray(valid_arms)
        self.n_arms = len(self.arms)
        self._position = {int(arm): i for i, arm in enumerate(self.arms)}   # arm index -> slot in Q and N
        self.reset(np.random.default_rng(G))

    def reset(self, rng):
        """Fresh estimates and counts for a new run; `rng` drives every random choice of the policy."""
        self.rng = rng
        self.Q = np.zeros(self.n_arms)
        self.N = np.zeros(self.n_arms, dtype=int)

    def select(self, t):
        raise NotImplementedError

    def update(self, arm, reward):
        """Incremental mean. N(k) is increased first, so it includes the current pull."""
        i = self._position[int(arm)]
        self.N[i] += 1
        self.Q[i] += (reward - self.Q[i]) / self.N[i]

    def _opening_arm(self, t):
        """Rounds 1..K pull every valid arm once in index order; returns None once that is over."""
        return int(self.arms[t - 1]) if t <= self.n_arms else None

    def _best_arm(self, scores):
        """Arm with the highest score; ties are broken uniformly at random."""
        best = np.flatnonzero(scores == scores.max())
        return int(self.arms[best[self.rng.integers(best.size)]])


class RandomPolicy(Policy):
    """Uniform random selection among the valid arms."""

    name = "Random"

    def select(self, t):
        return int(self.arms[self.rng.integers(self.n_arms)])


class GreedyPolicy(Policy):
    """Pull every valid arm once, then always exploit the highest estimate."""

    name = "Greedy"

    def select(self, t):
        arm = self._opening_arm(t)
        return arm if arm is not None else self._best_arm(self.Q)
```

```python
import time


def run(policy, env, T, seed):
    """Play T rounds of `policy` on `env`. Returns the chosen arm and the reward of every round."""
    env_seed, policy_seed = np.random.SeedSequence(seed).spawn(2)   # independent streams from one seed
    env.reset(env_seed)
    policy.reset(np.random.default_rng(policy_seed))
    arms = np.empty(T, dtype=int)
    rewards = np.empty(T, dtype=np.int8)
    for t in range(1, T + 1):
        arm = policy.select(t)
        reward = env.step(arm)
        policy.update(arm, reward)
        arms[t - 1], rewards[t - 1] = arm, reward
    return arms, rewards


def evaluate(arms, rewards, true_means):
    """Cumulative reward, cumulative pseudo-regret and share of pulls on the optimal arm(s)."""
    mu = np.zeros(max(true_means) + 1)
    mu[list(true_means)] = list(true_means.values())
    mu_star = mu.max()
    chosen_mu = mu[arms]                                   # true mean of the arm chosen in each round
    return {
        "cum_reward": np.cumsum(rewards, dtype=np.int64),
        "cum_regret": np.cumsum(mu_star - chosen_mu),      # uses true means, not observed rewards
        "optimal_pull_pct": 100 * np.isclose(chosen_mu, mu_star).mean(),
    }


def run_and_evaluate(policy, env, T, seed):
    """Run one policy once and return its evaluation together with the raw arms and rewards."""
    started = time.perf_counter()
    arms, rewards = run(policy, env, T, seed)
    result = evaluate(arms, rewards, env.true_means())
    result.update(arms=arms, rewards=rewards, policy=policy, seconds=time.perf_counter() - started)
    return result


def iteration_log(arms, rewards, result, rounds):
    """Representative rounds of one run (the full 50,000 rounds are not printed)."""
    idx = np.asarray(rounds) - 1
    return pd.DataFrame({
        "round": rounds,
        "arm": arms[idx],
        "reward": rewards[idx],
        "cum_reward": result["cum_reward"][idx],
        "cum_regret": result["cum_regret"][idx].round(2),
    })


TRUE_MEANS = env.true_means()      # evaluation only; no policy reads this
K = env.n_arms
```

### 2.2 One run of each strategy

Both strategies are run once for 50,000 rounds with seed `G`. The multi-seed averages are
in Task 5.

```python
import time

LOG_ROUNDS = [1, 2, 3, 4, 5, K - 1, K, K + 1, K + 2, K + 3, 100, 1_000, 10_000, 25_000, T]

task2_results = {}
for policy in (RandomPolicy(env.valid_arms), GreedyPolicy(env.valid_arms)):
    result = run_and_evaluate(policy, env, T, seed=G)
    task2_results[policy.name] = result
    print(f"{policy.name}: representative rounds (seed {G}, {result['seconds']:.2f} s)")
    display(iteration_log(result["arms"], result["rewards"], result, LOG_ROUNDS))
```

```python
def summarise_run(name, result, true_means):
    """One table row describing a single run."""
    arms, policy = result["arms"], result["policy"]
    pulled, counts = np.unique(arms, return_counts=True)
    top = pulled[counts.argmax()]
    return {
        "strategy": name,
        "total_reward": int(result["cum_reward"][-1]),
        "final_regret": round(float(result["cum_regret"][-1]), 2),
        "optimal_pull_%": round(result["optimal_pull_pct"], 2),
        "arms_pulled": len(pulled),
        "most_pulled_arm": int(top),
        "its_share_%": round(100 * counts.max() / len(arms), 2),
        "its_estimate_Q": round(float(policy.Q[policy._position[int(top)]]), 4),
        "its_true_mu": round(true_means[int(top)], 4),
    }


task2_table = pd.DataFrame([summarise_run(n, r, TRUE_MEANS) for n, r in task2_results.items()])
print(f"Task 2 results after T = {T:,} rounds (seed {G}); optimal arm(s): "
      f"{[a for a, m in TRUE_MEANS.items() if np.isclose(m, mu_star)]}, mu* = {mu_star:.4f}")
display(task2_table)

greedy = task2_results["Greedy"]
opening_rewards = greedy["rewards"][:K]
print(f"Greedy opening round: {int(opening_rewards.sum())} of {K} arms returned a fraud "
      f"(arms {greedy['arms'][:K][opening_rewards == 1].tolist()}).")
print(f"Greedy after the opening round: arms pulled = {np.unique(greedy['arms'][K:]).tolist()}")
```

```python
# One fixed colour per configuration, used by every plot in this notebook.
CONFIG_COLORS = {
    "Random": "#257de0", "Greedy": "#f47230",
    "eps-Greedy (0.01)": "#00b894", "eps-Greedy (0.05)": "#f2a600", "eps-Greedy (0.1)": "#ee7fac",
    "UCB (c=2)": "#008a17", "UCB (c=0.1)": "#6a4ce2",
}


def label_line_ends(ax, series, min_gap_pt=12):
    """Write each curve's final value at its right end next to a colour dot, moving labels apart if they collide."""
    px_per_pt = ax.figure.dpi / 72
    ends = sorted((float(np.asarray(y)[-1]), name, len(y)) for name, y in series.items())
    placed_px = -np.inf
    for value, name, n in ends:
        true_px = ax.transData.transform((n, value))[1]
        placed_px = max(true_px, placed_px + min_gap_pt * px_per_pt)   # keep a minimum gap to the label below
        shift_pt = (placed_px - true_px) / px_per_pt
        ax.annotate("\u25cf", (n, value), xytext=(7, shift_pt), textcoords="offset points",
                    va="center", fontsize=8, color=CONFIG_COLORS[name])
        ax.annotate(f"{value:,.0f}", (n, value), xytext=(16, shift_pt), textcoords="offset points",
                    va="center", fontsize=9, color="#333333")


def plot_reward_and_regret(curves, title, log_regret=False):
    """Cumulative reward and cumulative regret against rounds. `curves` maps name -> (reward, regret)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    panels = [(0, "Cumulative reward (frauds found)"), (1, "Cumulative pseudo-regret")]
    for ax, (which, label) in zip(axes, panels):
        for name, series in curves.items():
            y = np.asarray(series[which], dtype=float)
            ax.plot(np.arange(1, len(y) + 1), y, color=CONFIG_COLORS[name], linewidth=2, label=name)
        ax.set_xlabel("round")
        ax.set_title(label, loc="left", fontsize=11)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        n_rounds = max(len(series[which]) for series in curves.values())
        ax.set_xlim(-0.02 * n_rounds, 1.17 * n_rounds)       # room on the right for the end labels
        ax.set_xticks(np.linspace(0, n_rounds, 6))
        ax.set_ylim(top=1.14 * max(float(np.max(series[which])) for series in curves.values()))   # headroom for stacked labels
    if log_regret:
        axes[1].set_yscale("log")
        axes[1].set_title("Cumulative pseudo-regret (log scale)", loc="left", fontsize=11)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    for ax, (which, _) in zip(axes, panels):
        label_line_ends(ax, {name: series[which] for name, series in curves.items()})
    plt.show()


plot_reward_and_regret(
    {name: (r["cum_reward"], r["cum_regret"]) for name, r in task2_results.items()},
    f"Task 2: Random vs Greedy, one run of {T:,} rounds (seed {G})",
)
```

### 2.3 Observations

> Draft: rewrite in your own words before submission. Numbers are from the run above (seed 157).

| Strategy | Total reward | Final regret | Pulls on the optimal arm |
|---|---|---|---|
| Random | 1,151 | 48,846.63 | 1.83% |
| Greedy | 49,946 | 53.74 | 99.89% |

* **Random** spreads its pulls evenly over the 55 arms, so it lands on the optimal arm about
  once in 55 rounds (1.83%). Its reward rate is the average fraud probability across arms
  (about 2.3%), and its regret grows in a straight line at about 0.98 per round. It never
  improves, because it ignores what it has observed.
* **Greedy** pays its whole regret in the 55 opening rounds (53.74) and none afterwards. In
  the opening round only arm 2 returned a fraud, so from round 56 it was the only arm with
  an estimate above zero and Greedy pulled it for the remaining 49,945 rounds.
* **Why Greedy works here.** Arm 2 (amounts 1.00 to 9.63 in `gas_transport`) contains only
  fraudulent transactions, so its single opening pull is certain to return 1. One sample is
  enough to identify it, and its estimate can never fall below 1.
* **This is a property of this dataset, not of Greedy.** Greedy does no exploration after
  the opening round. If the best arm had a fraud probability of a few percent, its one
  opening pull would most likely return 0 and Greedy would lock onto whichever weaker arm
  happened to pay first. Task 5 returns to this point.

## Task 3: Controlled exploration with ε-Greedy

### 3.1 The policy

ε-Greedy starts like Greedy: rounds 1 to K pull every valid arm once. From round K + 1 on,
each round is

* an **exploration** round with probability ε: pick one of the K valid arms uniformly, or
* an **exploitation** round with probability 1 − ε: pick the arm with the highest estimate,
  ties broken at random.

An exploration round can land on the currently best arm, because it draws from all valid
arms. ε = 0 would be the Greedy policy of Task 2.

```python
class EpsilonGreedyPolicy(Policy):
    """Pull every valid arm once, then explore with probability epsilon and exploit otherwise."""

    def __init__(self, valid_arms, epsilon):
        self.epsilon = epsilon
        self.name = f"eps-Greedy ({epsilon:g})"
        super().__init__(valid_arms)

    def reset(self, rng):
        super().reset(rng)
        self.exploration_rounds = 0          # how many rounds after the opening were exploratory

    def select(self, t):
        arm = self._opening_arm(t)
        if arm is not None:
            return arm
        if self.rng.random() < self.epsilon:                         # explore
            self.exploration_rounds += 1
            return int(self.arms[self.rng.integers(self.n_arms)])
        return self._best_arm(self.Q)                                # exploit
```

### 3.2 One run for each ε

Each configuration runs once for 50,000 rounds with seed `G`. The multi-seed averages are
in Task 5.

```python
task3_results = {}
for epsilon in EPSILONS:
    policy = EpsilonGreedyPolicy(env.valid_arms, epsilon)
    result = run_and_evaluate(policy, env, T, seed=G)
    task3_results[policy.name] = result
    print(f"{policy.name}: representative rounds (seed {G}, {result['seconds']:.2f} s)")
    display(iteration_log(result["arms"], result["rewards"], result, LOG_ROUNDS))
```

```python
def epsilon_table(results, greedy_result, true_means, T):
    """Compare the epsilon settings; Greedy is included as the epsilon = 0 reference."""
    mu = np.array(list(true_means.values()))
    mean_gap = mu.max() - mu.mean()                  # expected regret of one uniformly random pull
    opening_regret = (mu.max() - mu).sum()           # regret of pulling every arm once
    rows = []
    for name, result in [("Greedy", greedy_result), *results.items()]:
        policy = result["policy"]
        epsilon = getattr(policy, "epsilon", 0.0)
        explored = getattr(policy, "exploration_rounds", 0)
        rows.append({
            "configuration": name,
            "epsilon": epsilon,
            "total_reward": int(result["cum_reward"][-1]),
            "final_regret": round(float(result["cum_regret"][-1]), 2),
            "predicted_regret": round(opening_regret + epsilon * (T - len(mu)) * mean_gap, 2),
            "optimal_pull_%": round(result["optimal_pull_pct"], 2),
            "exploration_rounds": explored,
            "arms_tried_after_opening": len(np.unique(result["arms"][len(mu):])),
            "best_estimate_arm": int(policy.arms[policy.Q.argmax()]),
        })
    return pd.DataFrame(rows)


task3_table = epsilon_table(task3_results, task2_results["Greedy"], TRUE_MEANS, T)
print(f"Task 3 results after T = {T:,} rounds (seed {G}); "
      f"predicted_regret = opening regret + epsilon x (T - K) x mean gap")
display(task3_table)
```

```python
task3_curves = {"Greedy": (task2_results["Greedy"]["cum_reward"], task2_results["Greedy"]["cum_regret"])}
task3_curves.update({name: (r["cum_reward"], r["cum_regret"]) for name, r in task3_results.items()})
plot_reward_and_regret(task3_curves, f"Task 3: effect of epsilon, one run of {T:,} rounds (seed {G}); Greedy shown as epsilon = 0")
```

```python
def estimate_accuracy(results, true_means, top=6):
    """How well each configuration learned the fraud probability of the highest-risk arms."""
    best_arms = sorted(true_means, key=true_means.get, reverse=True)[:top]
    table = pd.DataFrame({"arm": best_arms, "true_mu": [round(true_means[a], 4) for a in best_arms]})
    for name, result in results.items():
        policy = result["policy"]
        slots = [policy._position[a] for a in best_arms]
        table[f"Q  {name}"] = policy.Q[slots].round(4)
        table[f"N  {name}"] = policy.N[slots]
    return table


print("Estimates Q and pull counts N for the six highest-risk arms at the end of each run:")
display(estimate_accuracy({"Greedy": task2_results["Greedy"], **task3_results}, TRUE_MEANS))
```

### 3.3 Analysis: effect of ε

> Draft: rewrite in your own words before submission. Numbers are from the single runs above (seed 157).

| ε | Total reward | Final regret | Predicted regret | Pulls on the optimal arm | Exploration rounds |
|---|---|---|---|---|---|
| 0 (Greedy) | 49,946 | 53.74 | 53.74 | 99.89% | 0 |
| 0.01 | 49,439 | 559.96 | 541.71 | 98.87% | 521 |
| 0.05 | 47,407 | 2,590.32 | 2,493.59 | 94.80% | 2,594 |
| 0.10 | 45,087 | 4,919.84 | 4,933.45 | 90.11% | 4,994 |

* **Regret grows in proportion to ε.** All three settings identify arm 2 in the opening
  round, exactly as Greedy does, so every later exploration round is a pull that was not
  needed to find the best arm. Each one costs the average gap to the best arm (about 0.98),
  which gives the straight regret lines in the plot. The simple prediction *opening regret +
  ε × (T − K) × mean gap* matches the measured regret to within 4%.
* **Share of optimal pulls is about 1 − ε.** Exploitation rounds always choose arm 2, and an
  exploration round lands on it by chance once in 55 times.
* **ε never decays, so regret never flattens.** A constant ε keeps paying the same price in
  round 50,000 as in round 100. On this dataset the smallest ε is best and ε = 0 is better
  still.
* **What the exploration buys.** The last table shows that larger ε gives better estimates
  of the other high-risk arms: with ε = 0.10 arms 3, 53 and 50 have 84 to 89 pulls each and
  estimates of the right order, while Greedy has one pull and an estimate of 0 for each. The
  ranking of the second-best segments is knowledge that Greedy never acquires. It has no
  value for reward here, but it would matter if the best arm were not obvious from one pull
  or if fraud rates changed (Task 5).

## Task 4: Confidence-based strategy (UCB)

### 4.1 The policy

After pulling every valid arm once, UCB picks in round `t`

$$A_t = \arg\max_k \left[ Q_t(k) + c \sqrt{\frac{\ln t}{N_t(k)}} \right]$$

where `Q` and `N` are the estimates and counts from before the current selection. The
second term is an optimism bonus: it is large for arms that have been pulled rarely and
shrinks as an arm is pulled more. Exploration is therefore directed at the arms whose
value is still uncertain, instead of being spread uniformly as in ε-Greedy. The constant
`c` sets how much weight the bonus gets. Ties are broken at random.

```python
class UCBPolicy(Policy):
    """Pull every valid arm once, then choose the arm with the highest upper confidence bound."""

    def __init__(self, valid_arms, c):
        self.c = c
        self.name = f"UCB (c={c:g})"
        super().__init__(valid_arms)

    def select(self, t):
        arm = self._opening_arm(t)
        if arm is not None:
            return arm
        bonus = self.c * np.sqrt(np.log(t) / self.N)     # Q and N are from before this selection
        return self._best_arm(self.Q + bonus)
```

### 4.2 One run for each c

`c = 2` is required; `c = 0.1` is the second value, chosen to contrast a large bonus with a
small one. Each configuration runs once for 50,000 rounds with seed `G`.

```python
task4_results = {}
for c in UCB_CS:
    policy = UCBPolicy(env.valid_arms, c)
    result = run_and_evaluate(policy, env, T, seed=G)
    task4_results[policy.name] = result
    print(f"{policy.name}: representative rounds (seed {G}, {result['seconds']:.2f} s)")
    display(iteration_log(result["arms"], result["rewards"], result, LOG_ROUNDS))
```

```python
def ucb_table(results, true_means, T):
    """Compare the c settings: outcome, and how the pulls were spread over the non-optimal arms."""
    mu = np.array(list(true_means.values()))
    rows = []
    for name, result in results.items():
        policy = result["policy"]
        other = policy.N[~np.isclose(mu, mu.max())]              # pulls of the non-optimal arms
        final_bonus = policy.c * np.sqrt(np.log(T) / policy.N)
        rows.append({
            "configuration": name,
            "c": policy.c,
            "total_reward": int(result["cum_reward"][-1]),
            "final_regret": round(float(result["cum_regret"][-1]), 2),
            "optimal_pull_%": round(result["optimal_pull_pct"], 2),
            "other_arm_pulls_min": int(other.min()),
            "other_arm_pulls_median": float(np.median(other)),
            "other_arm_pulls_max": int(other.max()),
            "c^2 ln(T)": round(policy.c ** 2 * np.log(T), 2),
            "final_bonus_optimal_arm": round(float(final_bonus[np.isclose(mu, mu.max())].max()), 4),
            "final_bonus_other_arms_median": round(float(np.median(final_bonus[~np.isclose(mu, mu.max())])), 4),
        })
    return pd.DataFrame(rows)


task4_table = ucb_table(task4_results, TRUE_MEANS, T)
print(f"Task 4 results after T = {T:,} rounds (seed {G})")
display(task4_table)

print("Estimates Q and pull counts N for the six highest-risk arms at the end of each run:")
display(estimate_accuracy(task4_results, TRUE_MEANS))
```

```python
task4_curves = {"Greedy": (task2_results["Greedy"]["cum_reward"], task2_results["Greedy"]["cum_regret"])}
task4_curves.update({name: (r["cum_reward"], r["cum_regret"]) for name, r in task4_results.items()})
plot_reward_and_regret(task4_curves, f"Task 4: effect of c, one run of {T:,} rounds (seed {G}); Greedy shown for reference")
```

### 4.3 Analysis: influence of c

> Draft: rewrite in your own words before submission. Numbers are from the single runs above (seed 157).

| c | Total reward | Final regret | Pulls on the optimal arm | Pulls of each other arm |
|---|---|---|---|---|
| 2 | 47,775 | 2,224.91 | 95.53% | 41 to 52 (median 41) |
| 0.1 | 49,946 | 53.74 | 99.89% | 1 |

* **c decides how many times each weak arm is re-tried.** After the opening round arm 2 has
  an estimate of 1 and nearly every other arm an estimate of 0. An arm with estimate 0 is
  selected again only while its bonus `c·sqrt(ln t / N)` exceeds 1, that is while
  `N < c² ln t`. For c = 2 this limit is 4 × ln 50,000 ≈ 43 pulls, which matches the 41 to
  52 pulls measured for every non-optimal arm. For c = 0.1 the limit is 0.11, so the single
  opening pull is already enough and no arm other than arm 2 is ever pulled again.
* **c = 2 pays about 2,200 regret for certainty it did not need.** 54 arms × about 41
  pulls × a gap of about 1 gives the measured regret. Its regret curve is logarithmic: 813
  by round 1,000, 1,791 by round 10,000 and 2,227 by round 50,000 (five-run means, Task 5).
  Most of the cost is paid early and the curve keeps flattening, unlike ε-Greedy, whose
  regret grows at a constant rate.
* **c = 0.1 behaves exactly like Greedy on this data.** Total reward, regret and pull counts
  are identical to the Greedy run of Task 2. A bonus of at most 0.33 can never lift an arm
  with estimate 0 above an arm with estimate 1.
* **UCB explores by need, not at random.** With c = 2 the arms with the highest true fraud
  rates received the most pulls (arm 3: 52, arm 53: 51, against 41 for most arms with no
  fraud), because a higher estimate keeps the index above the threshold for longer. ε-Greedy
  spreads its exploration equally over all arms.
* **The right c depends on the size of the reward gaps.** c = 2 is the standard choice for
  rewards spread over [0, 1]. Here the gap between the best arm and the rest is almost the
  whole range, so a far smaller bonus is sufficient. The supplementary experiment in
  section 5.2 shows the opposite failure, where c = 2 is too large to separate arms that
  differ by a few percent.

## Task 5: Comparative performance analysis

### 5.1 Five independent runs per configuration

All seven configurations are run with the same five seeds (`RUN_SEEDS`). Every run starts
with fresh estimates and counts.

* cumulative reward = sum of the observed rewards
* cumulative pseudo-regret = Σ (μ\* − μ of the chosen arm), using the true empirical
  probabilities, where μ\* is the largest of them
* optimal pulls = share of rounds spent on an arm whose μ equals μ\* (all ties count)

```python
def make_configurations(valid_arms):
    """The seven configurations of the study, as fresh policy objects keyed by name."""
    policies = [RandomPolicy(valid_arms), GreedyPolicy(valid_arms)]
    policies += [EpsilonGreedyPolicy(valid_arms, epsilon) for epsilon in EPSILONS]
    policies += [UCBPolicy(valid_arms, c) for c in UCB_CS]
    return {policy.name: policy for policy in policies}


def run_experiment(env, T, seeds):
    """Run every configuration once per seed. Returns name -> reward curves, regret curves, optimal-pull shares."""
    experiment = {}
    for name, policy in make_configurations(env.valid_arms).items():
        reward = np.empty((len(seeds), T))
        regret = np.empty((len(seeds), T))
        optimal = np.empty(len(seeds))
        started = time.perf_counter()
        for i, seed in enumerate(seeds):
            result = run_and_evaluate(policy, env, T, seed)
            reward[i], regret[i], optimal[i] = result["cum_reward"], result["cum_regret"], result["optimal_pull_pct"]
        experiment[name] = {"reward": reward, "regret": regret, "optimal_pct": optimal,
                            "seconds": time.perf_counter() - started}
        print(f"{name:<18} {len(seeds)} runs in {experiment[name]['seconds']:5.1f} s | "
              f"final regret per seed: {np.round(regret[:, -1], 1).tolist()}")
    return experiment


def results_table(experiment):
    """Final mean reward, mean regret and share of optimal pulls, averaged over the runs."""
    rows = []
    for name, data in experiment.items():
        reward, regret = data["reward"][:, -1], data["regret"][:, -1]
        rows.append({
            "configuration": name,
            "mean_reward": round(reward.mean(), 1),
            "std_reward": round(reward.std(ddof=1), 1),
            "mean_regret": round(regret.mean(), 2),
            "std_regret": round(regret.std(ddof=1), 2),
            "optimal_pull_%": round(data["optimal_pct"].mean(), 2),
        })
    table = pd.DataFrame(rows)
    table.insert(1, "rank_by_regret", table["mean_regret"].rank(method="min").astype(int))
    return table


def mean_curves(experiment):
    """name -> (mean cumulative reward, mean cumulative regret) across the runs."""
    return {name: (data["reward"].mean(axis=0), data["regret"].mean(axis=0)) for name, data in experiment.items()}


print(f"T = {T:,} rounds | seeds = {RUN_SEEDS} | K = {K} valid arms | mu* = {mu_star:.4f}")
experiment = run_experiment(env, T, RUN_SEEDS)
```

```python
final_table = results_table(experiment)
print(f"Task 5 results: mean over {len(RUN_SEEDS)} runs of {T:,} rounds (std = sample standard deviation across runs)")
display(final_table)

checkpoints = [100, 1_000, 10_000, 25_000, T]
print("Mean cumulative regret at selected rounds:")
display(pd.DataFrame({name: curves[1][np.array(checkpoints) - 1].round(1) for name, curves in mean_curves(experiment).items()},
                     index=pd.Index(checkpoints, name="round")).T)
```

```python
plot_reward_and_regret(mean_curves(experiment),
                       f"Task 5: mean cumulative reward and regret over {len(RUN_SEEDS)} runs, all configurations")
```

```python
def plot_regret_log(curves, title):
    """Mean cumulative regret on log-log axes, so configurations that differ by orders of magnitude are all readable."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    n_rounds = max(len(series[1]) for series in curves.values())
    for name, series in curves.items():
        ax.plot(np.arange(1, n_rounds + 1), series[1], color=CONFIG_COLORS[name], linewidth=2, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, n_rounds * 6)                       # room on the right for the end labels
    ax.set_xticks([1, 10, 100, 1_000, 10_000, n_rounds])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("round (log scale)")
    ax.set_title("Mean cumulative pseudo-regret (log scale)", loc="left", fontsize=11)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    label_line_ends(ax, {name: series[1] for name, series in curves.items()})
    plt.show()


plot_regret_log(mean_curves(experiment), f"Task 5: the same regret curves on log axes ({len(RUN_SEEDS)}-run means)")
```

```python
def check_reproducibility(env, experiment, T, seed):
    """Re-run every configuration with one seed and confirm the regret curve is identical to the stored one."""
    for name, policy in make_configurations(env.valid_arms).items():
        again = run_and_evaluate(policy, env, T, seed)
        same = np.array_equal(again["cum_regret"], experiment[name]["regret"][RUN_SEEDS.index(seed)])
        print(f"{name:<18} seed {seed}: {'identical' if same else 'DIFFERENT'}")
        assert same


check_reproducibility(env, experiment, T, RUN_SEEDS[0])
```

### 5.2 Supplementary experiment: the same algorithms without the pure-fraud arm

This is an addition to the required results, made to support the discussion. Arm 2 has a
fraud probability of exactly 1, so one pull identifies it and the main experiment cannot
show how the algorithms behave when rewards are rare on every arm. Here the optimal arm is
removed from the environment and the same seven configurations are run again with the same
seeds. Nothing else changes.

```python
optimal_arms = [arm for arm, mean in TRUE_MEANS.items() if np.isclose(mean, mu_star)]
env_rare = CardFraud(processed[~processed["arm_index"].isin(optimal_arms)])
rare_means = env_rare.true_means()
rare_best = max(rare_means, key=rare_means.get)
print(f"Arms removed: {optimal_arms} | remaining valid arms: {env_rare.n_arms} | "
      f"new mu* = {rare_means[rare_best]:.4f} on arm {rare_best} | mean mu = {np.mean(list(rare_means.values())):.4f}")

experiment_rare = run_experiment(env_rare, T, RUN_SEEDS)
```

```python
rare_table = results_table(experiment_rare)
print(f"Supplementary results (optimal arm removed): mean over {len(RUN_SEEDS)} runs of {T:,} rounds")
display(rare_table)


def greedy_lock_in(env, T, seeds):
    """Which arm Greedy settles on in each run, and that arm's true fraud probability."""
    means, rows = env.true_means(), []
    for seed in seeds:
        result = run_and_evaluate(GreedyPolicy(env.valid_arms), env, T, seed)
        pulled, counts = np.unique(result["arms"], return_counts=True)
        top = int(pulled[counts.argmax()])
        rows.append({"seed": seed, "frauds_in_opening_round": int(result["rewards"][:env.n_arms].sum()),
                     "most_pulled_arm": top, "share_%": round(100 * counts.max() / T, 2),
                     "its_true_mu": round(means[top], 4), "best_arm_mu": round(max(means.values()), 4),
                     "final_regret": round(float(result["cum_regret"][-1]), 1)})
    return pd.DataFrame(rows)


print("Greedy, run by run: the arm it settled on")
display(greedy_lock_in(env_rare, T, RUN_SEEDS))

plot_reward_and_regret(mean_curves(experiment_rare),
                       f"Supplementary: optimal arm removed, mean over {len(RUN_SEEDS)} runs (mu* = {rare_means[rare_best]:.3f})")
```

### 5.3 Discussion

> Draft: rewrite in your own words before submission. Numbers are five-run means from sections 5.1 and 5.2.

**Main experiment (55 arms, μ\* = 1 on arm 2)**

| Rank | Configuration | Mean reward | Mean regret | Pulls on the optimal arm |
|---|---|---|---|---|
| 1 | Greedy | 49,946.0 | 53.93 | 99.89% |
| 1 | UCB (c = 0.1) | 49,946.0 | 53.93 | 99.89% |
| 3 | ε-Greedy (0.01) | 49,445.8 | 554.29 | 98.89% |
| 4 | UCB (c = 2) | 47,773.6 | 2,227.46 | 95.52% |
| 5 | ε-Greedy (0.05) | 47,466.6 | 2,532.23 | 94.91% |
| 6 | ε-Greedy (0.10) | 45,045.4 | 4,956.28 | 90.04% |
| 7 | Random | 1,138.0 | 48,862.41 | 1.79% |

* **Highest reward and lowest regret: Greedy and UCB with c = 0.1, tied.** Both spend 55
  rounds pulling every arm once and then stay on arm 2 for the remaining 49,945 rounds. Their
  regret of about 54 is the unavoidable cost of the opening round; in one of the five runs a
  second arm also paid in the opening round and cost one extra pull.
* **Identifying the high-risk segment.** Every strategy except Random finds the single
  highest-risk segment in the opening round, because arm 2 (amounts 1.00 to 9.63 in
  `gas_transport`, 63 transactions, all fraudulent) pays with certainty. The strategies
  differ in how much they keep spending afterwards. For ranking the *other* risky segments,
  UCB with c = 2 and ε-Greedy with ε = 0.10 are the most informative, since they are the
  only ones that pull those arms 40 times or more.
* **Influence of exploration.** On this data exploration after the opening round is pure
  cost. ε-Greedy loses in proportion to ε at a constant rate per round. UCB with c = 2 loses
  about as much as ε = 0.05 in total, but its regret is logarithmic: it is the worst of the
  learning strategies up to about round 20,000 and is overtaken by ε = 0.10 and then
  ε = 0.05 as their linear regret keeps growing. Over a longer horizon UCB would beat every
  fixed ε.
* **Variation between runs is small.** The standard deviation of the final regret is below
  85 for every configuration, so the ranking is the same in all five runs.

**Why Greedy may fail with rare rewards**

Greedy's success above depends on arm 2 paying on its very first pull. The supplementary
experiment removes that arm, leaving 54 arms whose best fraud probability is 0.066
(arm 3) and whose average is 0.005.

| Rank | Configuration | Mean reward | Mean regret | Std of regret | Pulls on the optimal arm |
|---|---|---|---|---|---|
| 1 | UCB (c = 0.1) | 2,975.8 | 289.65 | 372.18 | 74.77% |
| 2 | ε-Greedy (0.10) | 2,610.4 | 674.84 | 395.62 | 58.39% |
| 3 | ε-Greedy (0.05) | 2,559.4 | 708.91 | 386.49 | 55.20% |
| 4 | ε-Greedy (0.01) | 2,361.2 | 906.25 | 692.02 | 36.46% |
| 5 | Greedy | 1,392.8 | 1,886.37 | 959.44 | 0.01% |
| 6 | UCB (c = 2) | 322.4 | 2,959.88 | 10.68 | 3.38% |
| 7 | Random | 249.8 | 3,054.29 | 1.97 | 1.84% |

* **Greedy never found the best arm.** Across the five runs it settled on arm 53 twice
  (μ = 0.049), arm 46 twice (μ = 0.012) and arm 54 once (μ = 0.018), and spent 0.01% of its
  pulls on arm 3. The mechanism: with a fraud probability of 0.066, the single opening pull
  of the best arm returns 0 about 93% of the time, so its estimate starts at 0. The first
  arm that happens to return a fraud gets a positive estimate, and a sample mean that has
  seen one success can never return to exactly 0. Every arm still at 0 is therefore never
  pulled again, including the best one. Which arm Greedy locks onto is decided by luck in
  the first few dozen rounds, which is why its regret varies so much between runs
  (834 to 2,676).
* **A little exploration repairs this.** Every ε-Greedy setting beats Greedy here, and the
  ordering of the ε values is the reverse of the main experiment: more exploration is
  better, because the best arm has to be discovered through repeated sampling.
* **Too much exploration is as bad as none.** UCB with c = 2 is barely better than Random.
  With 54 arms each pulled about 900 times, the bonus is still about 0.2, several times
  larger than any difference between arms (at most 0.066), so UCB keeps cycling through all
  of them. With c = 0.1 the bonus is on the same scale as the gaps and UCB is the best
  strategy.
* **Caution on the fine ranking.** With five runs and standard deviations of 370 to 960, the
  order among the three ε values and the size of the UCB (c = 0.1) lead are not firmly
  established. The two clear results are that Greedy misses the best arm in every run and
  that UCB with c = 2 performs like Random.

**Overall.** No single setting is best in both situations. Greedy wins only when the best
arm reveals itself immediately; a large UCB constant or a large ε wastes the budget when it
does. UCB with a bonus matched to the scale of the reward gaps (c = 0.1 here) is the only
configuration that is first in both experiments.

### 5.4 If fraud probabilities changed over time (conceptual)

> Draft: rewrite in your own words before submission. No non-stationary run was made, as the brief states none is required.

All four algorithms here estimate each arm's value with the sample mean
`Q ← Q + (R − Q) / N`. The step size `1 / N` shrinks as an arm is pulled, so after thousands
of pulls a new observation barely moves the estimate. That is correct for a stationary
environment and is the main weakness if fraud rates drift.

* **Greedy** would be the most fragile. It stops sampling every arm except its favourite,
  so it would notice a fall in that arm's fraud rate only slowly (the old average is heavy)
  and would never notice another segment becoming more fraudulent, because it never pulls
  it again.
* **ε-Greedy** keeps sampling every arm at rate ε / K for ever, so a change is eventually
  seen. A larger ε reacts faster and pays more regret while nothing is changing, which is
  the reverse of the ranking found on the stationary data. The sample-mean estimate still
  slows the reaction.
* **UCB** reduces an arm's bonus as its count grows, and the bonus of a neglected arm grows
  only with ln t. An arm written off early would be revisited very rarely, so UCB in this
  form is tuned for a fixed world and adapts poorly.
* **Random** is unaffected in behaviour, since it ignores its estimates. It stays equally
  poor, but it is the only one whose data would track the change without bias.

The usual remedies are to forget old data: a constant step size α in place of `1 / N`
(an exponentially weighted average), a sliding window of recent pulls, or discounted and
sliding-window versions of UCB, in which the counts themselves decay so that the bonus of
an unvisited arm grows back.

## Reproducibility summary

| Setting | Value |
|---|---|
| Group number G | 157 |
| Global seeds | `random.seed(157)`, `numpy.random.seed(157)` |
| Amount clusters L | 4, by quantile discretisation (`pandas.qcut`) |
| Merchant categories M | 14, numbered alphabetically |
| Arm index | cluster × M + category; 55 valid arms of 56 |
| Rounds per run T | 50,000, including the opening pull of every valid arm |
| Run seeds | 157, 158, 159, 160, 161 for every configuration |
| Per-run random streams | `numpy.random.SeedSequence(seed).spawn(2)`: one stream for the environment, one for the policy |
| ε values | 0.01, 0.05, 0.10 |
| UCB c values | 2 and 0.1 |
| Opening round | arms pulled once each in increasing arm-index order (Greedy, ε-Greedy, UCB) |
| Tie-breaking | uniformly at random among the arms with the highest score |
| Estimate update | Q ← Q + (R − Q) / N, with N including the current pull; Q starts at 0 |

A second run from a clean kernel reproduces every number; the check in section 5.1 re-runs
all seven configurations with seed 157 and compares the regret curves value by value.
