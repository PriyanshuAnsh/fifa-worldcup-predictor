#!/usr/bin/env python3
"""
train_model.py — train the model ONCE and save it to disk.

    python train_model.py

This reads players_fc26.csv + results.csv, trains the classifier, and writes
`model.joblib`. After this, predict.py loads that file and runs instantly —
no retraining needed. Re-run this only when you update the data.
"""
from wc_model import Engine

def main():
    print("Training model from data (this is the slow step, done once)...")
    eng = Engine()
    path = eng.save("model.joblib")
    print(f"Done. Trained on {len(eng.train_df)} matches.")
    print(f"Saved -> {path}")
    print("Now run:  python predict.py lineups_sample.txt")

if __name__ == "__main__":
    main()
