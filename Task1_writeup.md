# Task 1: Dataset and Environment Design

## Dataset preparation

We used the credit card transaction dataset provided for the assignment and kept only three columns: `amt` (transaction amount), `category` (merchant category) and `is_fraud` (1 for fraud, 0 for legitimate). All personal and identifying columns, such as card number, card holder name, gender, address, city, location, date of birth, job and transaction id, were dropped immediately after loading and were never used. Rows with missing values in the three columns were removed (555,719 rows loaded, none had missing values, so 555,719 were kept; overall fraud rate 0.386%).

With group number G = 11, we set `random.seed(G)` and `numpy.random.seed(G)`. The number of amount clusters is L = (11 mod 3) + 3 = 5. Amounts were discretised with one-dimensional K-means (scikit-learn, 10 initialisations, random_state = G). We chose K-means over quantile binning because amounts are heavily skewed: quantile bins put every amount above 94.41 into one bin, which hides the large-amount segments where most fraud happens, and left one tiny arm (20 small gas_transport transactions, all fraud) with mu = 1.0, which would make every strategy trivially optimal. K-means separates the large amounts into their own clusters. Clusters were relabelled so that 0 to L-1 run from the lowest to the highest amounts. The resulting ranges were:

| amount_cluster | min amount | max amount | transactions |
|---|---|---|---|
| 0 | 1.00 | 107.63 | 468511 |
| 1 | 107.64 | 509.21 | 81376 |
| 2 | 509.29 | 2336.65 | 5557 |
| 3 | 2348.63 | 9410.41 | 263 |
| 4 | 11052.59 | 22768.11 | 12 |

There are M = 14 distinct merchant categories, encoded 0 to M-1 in alphabetical order. Each transaction is assigned to arm

    arm index = amount cluster index x M + category index

which gives at most L x M = 70 arms. Arms with no transactions were removed, leaving 44 valid arms. The 26 empty arms were 30, 31, 32, 34, 42 to 49, 52 and 56 to 68, almost all in the two highest amount clusters, which contain only 275 transactions between them.

The processed table has the columns `transaction_amount`, `amount_cluster`, `merchant_category`, `fraud_label` and `arm_index`. The first 10 rows were:

| transaction_amount | amount_cluster | merchant_category | fraud_label | arm_index |
|---|---|---|---|---|
| 2.86 | 0 | personal_care | 0 | 10 |
| 29.84 | 0 | personal_care | 0 | 10 |
| 41.28 | 0 | health_fitness | 0 | 5 |
| 60.05 | 0 | misc_pos | 0 | 9 |
| 3.19 | 0 | travel | 0 | 13 |
| 19.55 | 0 | kids_pets | 0 | 7 |
| 133.93 | 1 | health_fitness | 0 | 19 |
| 10.37 | 0 | personal_care | 0 | 10 |
| 4.37 | 0 | shopping_pos | 0 | 12 |
| 66.54 | 0 | food_dining | 0 | 1 |

For each valid arm k, the empirical fraud probability is

    mu_k = number of fraudulent transactions in arm k / total transactions in arm k

| arm_index | amount_cluster | merchant_category | amount_range | transactions | frauds | mu |
|---|---|---|---|---|---|---|
| 0 | 0 | entertainment | 1.00 - 107.63 | 33670 | 0 | 0.00000 |
| 1 | 0 | food_dining | 1.00 - 107.63 | 34972 | 10 | 0.00029 |
| 2 | 0 | gas_transport | 1.00 - 107.63 | 55970 | 154 | 0.00275 |
| 3 | 0 | grocery_net | 1.00 - 107.63 | 18979 | 41 | 0.00216 |
| 4 | 0 | grocery_pos | 1.00 - 107.63 | 27862 | 0 | 0.00000 |
| 5 | 0 | health_fitness | 1.00 - 107.63 | 32695 | 52 | 0.00159 |
| 6 | 0 | home | 1.00 - 107.63 | 46201 | 0 | 0.00000 |
| 7 | 0 | kids_pets | 1.00 - 107.63 | 42175 | 65 | 0.00154 |
| 8 | 0 | misc_net | 1.00 - 107.63 | 21840 | 0 | 0.00000 |
| 9 | 0 | misc_pos | 1.00 - 107.63 | 29184 | 55 | 0.00188 |
| 10 | 0 | personal_care | 1.00 - 107.63 | 35326 | 70 | 0.00198 |
| 11 | 0 | shopping_net | 1.00 - 107.63 | 35608 | 0 | 0.00000 |
| 12 | 0 | shopping_pos | 1.00 - 107.63 | 38924 | 0 | 0.00000 |
| 13 | 0 | travel | 1.00 - 107.63 | 15105 | 40 | 0.00265 |
| 14 | 1 | entertainment | 107.64 - 509.21 | 6380 | 30 | 0.00470 |
| 15 | 1 | food_dining | 107.64 - 509.21 | 4295 | 44 | 0.01024 |
| 16 | 1 | gas_transport | 107.64 - 509.21 | 400 | 0 | 0.00000 |
| 17 | 1 | grocery_net | 107.64 - 509.21 | 447 | 0 | 0.00000 |
| 18 | 1 | grocery_pos | 107.64 - 509.21 | 24691 | 485 | 0.01964 |
| 19 | 1 | health_fitness | 107.64 - 509.21 | 3978 | 0 | 0.00000 |
| 20 | 1 | home | 107.64 - 509.21 | 6144 | 67 | 0.01090 |
| 21 | 1 | kids_pets | 107.64 - 509.21 | 6516 | 0 | 0.00000 |
| 22 | 1 | misc_net | 107.64 - 509.21 | 4679 | 0 | 0.00000 |
| 23 | 1 | misc_pos | 107.64 - 509.21 | 4795 | 0 | 0.00000 |
| 24 | 1 | personal_care | 107.64 - 509.21 | 4000 | 0 | 0.00000 |
| 25 | 1 | shopping_net | 107.64 - 509.21 | 4484 | 0 | 0.00000 |
| 26 | 1 | shopping_pos | 107.64 - 509.21 | 9285 | 0 | 0.00000 |
| 27 | 1 | travel | 107.64 - 509.21 | 1282 | 0 | 0.00000 |
| 28 | 2 | entertainment | 509.29 - 2336.65 | 54 | 29 | 0.53704 |
| 29 | 2 | food_dining | 509.29 - 2336.65 | 1 | 0 | 0.00000 |
| 33 | 2 | health_fitness | 509.29 - 2336.65 | 1 | 0 | 0.00000 |
| 35 | 2 | kids_pets | 509.29 - 2336.65 | 1 | 0 | 0.00000 |
| 36 | 2 | misc_net | 509.29 - 2336.65 | 841 | 267 | 0.31748 |
| 37 | 2 | misc_pos | 509.29 - 2336.65 | 593 | 17 | 0.02867 |
| 38 | 2 | personal_care | 509.29 - 2336.65 | 1 | 0 | 0.00000 |
| 39 | 2 | shopping_net | 509.29 - 2336.65 | 1617 | 506 | 0.31293 |
| 40 | 2 | shopping_pos | 509.29 - 2336.65 | 1513 | 213 | 0.14078 |
| 41 | 2 | travel | 509.29 - 2336.65 | 935 | 0 | 0.00000 |
| 50 | 3 | misc_net | 2348.63 - 9410.41 | 7 | 0 | 0.00000 |
| 51 | 3 | misc_pos | 2348.63 - 9410.41 | 2 | 0 | 0.00000 |
| 53 | 3 | shopping_net | 2348.63 - 9410.41 | 70 | 0 | 0.00000 |
| 54 | 3 | shopping_pos | 2348.63 - 9410.41 | 69 | 0 | 0.00000 |
| 55 | 3 | travel | 2348.63 - 9410.41 | 115 | 0 | 0.00000 |
| 69 | 4 | travel | 11052.59 - 22768.11 | 12 | 0 | 0.00000 |

The highest fraud probability is mu* = 0.53704, at arm 28 (entertainment, amount cluster 2, amounts 509.29 to 2336.65; 29 frauds out of 54). It is followed closely by arm 36 (misc_net, same cluster, mu = 0.31748) and arm 39 (shopping_net, same cluster, mu = 0.31293). Fraud is concentrated in large transactions: the low-amount cluster has fraud rates below 0.3% in every category, and 27 of the 44 arms have no fraud at all. The optimal arm holds only 54 transactions, so a learner that sees a single 0 on its first pull (probability 0.46) can wrongly write it off. These probabilities are hidden from the learning policies and are used only inside the environment and by the evaluation code (for regret and the share of optimal pulls).

## Environment

The `CardFraud` class models the problem as a stationary K-armed Bernoulli bandit, with K equal to the number of valid arms.

- `reset(seed)` starts a new run. All estimates Q(k) and counts N(k) are set to zero, and the random generator is reseeded so runs are reproducible.
- `step(action)` takes a valid arm, samples one transaction from that arm uniformly at random with replacement, and returns its fraud label as the reward (+1 if fraud, 0 otherwise). It then updates the count and the estimate of the chosen arm:

      N(k) <- N(k) + 1
      Q(k) <- Q(k) + (R - Q(k)) / N(k)

  N(k) includes the current pull, so Q(k) is always the sample mean of the rewards seen on arm k.
- Ties in the estimates are broken uniformly at random (`argmax_random_tie`).
- Because sampling is with replacement, the reward distribution of each arm stays Bernoulli(mu_k) for the whole run, so the environment is stationary.

We checked that the incremental estimate equals the sample mean of observed rewards, that Q(k) approaches mu_k when every arm is pulled many times, and that `reset()` clears all estimates and counts.

## Why this is a bandit and not a sequential MDP

A Markov decision process needs states that change in response to the agent's actions, so that an action now affects which rewards are possible later. This problem has none of that. Before every round the investigator faces the same situation: the same valid arms with the same fraud probabilities. Investigating a transaction from one segment does not change the pool of any segment, since we sample with replacement, and nothing the agent does alters the probabilities. The reward depends only on the arm chosen in that round, R_t ~ Bernoulli(mu_k), and not on any earlier action. There is no state transition, no delayed reward and no need to plan ahead, so the value of an arm is just its expected immediate reward mu_k. The only thing that carries over between rounds is the agent's own knowledge (Q and N), which is the exploration versus exploitation problem that defines a multi-armed bandit. If investigations removed transactions from the pool, or fraud patterns shifted in response to the investigator, the arm probabilities would depend on history and the problem would need a state, moving it towards an MDP or a non-stationary bandit.
