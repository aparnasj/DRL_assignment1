# Task 1 review — repository audit

## What is already implemented
The Task 1 notebook and write-up cover the assignment's required work:
- G=11 and L=(G mod 3)+3=5 are set in the notebook.
- The notebook keeps `amt`, `category`, and `is_fraud`, and drops the other raw columns.
- K-means clustering is configured with `random_state=G`, 10 initializations, and ordered cluster labels.
- Categories are alphabetically encoded and the arm index is `cluster_idx * M + category_idx`.
- Empty arms are removed; the notebook displays the first 10 processed rows and every valid arm's counts and empirical fraud probability.
- `CardFraud` samples with replacement, returns the fraud label, and updates Q and N using the required incremental sample-mean update.
- Sanity checks cover sample-mean correctness, convergence, and reset behaviour.
- The write-up explains why this is a stationary bandit rather than a sequential MDP.

## Blocking inconsistency
The notebook's saved outputs and Task1_writeup.md report:
- 555,719 processed transactions
- 44 valid arms
- 712? [do not use this; this count belongs to the different CSV and is not asserted for notebook output]
- maximum arm fraud probability 0.53704

The currently committed `processed_fraud_arms.csv` and `arm_table.csv` instead contain:
- 168,330 processed transactions
- 47 valid arms
- 712 fraudulent transactions
- maximum arm fraud probability 0.468085

The two CSVs agree with one another, but do not agree with the notebook's saved outputs/write-up. The raw dataset is not present in the repository or supplied ZIP, so the correct processed CSV cannot be regenerated here. Do not change the write-up to match the CSV or vice versa until the group confirms which raw dataset/configuration is the final one and regenerates the outputs.

## Submission requirement still needing user action
The notebook prints a timestamp, hostname, and machine ID. The assignment asks for a timestamp and Virtual Machine ID, plus timestamped screenshots from Prayogshala. Rerun the final notebook in the assigned virtual lab, record the VM ID shown by the platform, and capture the required screenshots. Do not reuse the old saved timestamp as evidence of the final run.
