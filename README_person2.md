# Person 2 — Tasks 2 and 3

## Files needed
Keep these three files in one directory:
- `person2_bandits.py` (included)
- `card_fraud_env.py` (from Person 1)
- `processed_fraud_arms.csv` (from Person 1)

## Run
Install dependencies if needed:
```bash
pip install numpy pandas matplotlib
```
Then run:
```bash
python person2_bandits.py
```

## Experiment design
- 50,000 rounds per run, including initialization.
- Five reproducible seeds: `G, G+1, ..., G+4`; `G=11` is copied from the supplied Task 1 write-up/notebook and must be confirmed by the group.
- Uniform Random selects an arm uniformly on every round.
- Greedy first pulls every valid arm once, then chooses an arm with maximum current sample-average estimate `Q`; ties are broken randomly.
- Each epsilon-Greedy version first pulls every valid arm once, then explores uniformly at random with probability epsilon and otherwise exploits a maximum-Q arm.
- The policy only reads `Q`, `N`, and `t`; it does not inspect true arm means. The environment's cumulative pseudo-regret is used only for evaluation.

## Outputs
The script creates `person2_outputs/` containing:
- `person2_results.csv`: one row per strategy and seed.
- `person2_summary.csv`: mean and standard deviation across seeds.
- `person2_mean_curves.csv`: mean curves at every round.
- `person2_reward.png` and `person2_regret.png`: mean curves with ±1 standard deviation shading.

## Important Person 1 data validation issue
The ZIP currently contains a mismatch between `Task1_writeup.md` / notebook and the processed CSVs:
- The notebook says `AMOUNT_METHOD = "kmeans"` and the write-up reports 555,719 rows, 44 valid arms, and K-means amount ranges ending at 22,768.11.
- The included `processed_fraud_arms.csv` has only 168,330 rows, 47 valid arms, and ranges ending at 13,149.15.
- Therefore these CSVs do not appear to be the output of the Task 1 notebook/configuration described in the write-up. Regenerate the processed CSV and arm table from the final raw dataset using the notebook, then rerun this script before submitting.
