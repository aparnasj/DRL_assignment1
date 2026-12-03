# DRL Assignment 1 — MAB (Person 1 + Person 2)

## Person 1 — Task 1
- `Task1_Dataset_and_Environment.ipynb`: dataset preprocessing and environment notebook.
- `Task1_writeup.md`: Task 1 report.
- `card_fraud_env.py`: reusable `CardFraud` environment.
- `processed_fraud_arms.csv`, `arm_table.csv`, `processed_snippet.csv`: processed outputs.

Run the notebook from top to bottom in the BITS/Prayogshala environment after placing the official raw dataset at the path configured in the notebook. Capture the required timestamped screenshots and actual VM ID from that session.

## Person 2 — Tasks 2 and 3
Run:

```bash
pip install -r requirements.txt
python person2_bandits.py
```

The script uses `CardFraud.from_csv`, runs Uniform Random, Greedy, and epsilon-Greedy (0.01, 0.05, 0.10) for 50,000 rounds per run, five seeds, and writes results/plots under `person2_outputs/`.

## Important data validation warning
The supplied Task 1 write-up/notebook report 555,719 rows and 44 valid arms. The committed processed CSV currently contains 168,330 rows and 47 valid arms. The CSV and arm table agree with each other, but do not match the saved Task 1 report. The original official raw dataset was not included in the repository bundle used for this update, so the processed files have deliberately not been overwritten or falsely reconciled. Regenerate the CSV and arm table from the official raw dataset, update Task 1 reported statistics, then rerun Person 2 experiments before final submission.

The assignment also requires timestamped Prayogshala screenshots and VM ID evidence. These must be captured during the group's actual run; this bundle does not fabricate them.
