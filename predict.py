#!/usr/bin/env python3
"""
CLI: predict a match result from a lineup .txt file.

    python predict.py lineups_sample.txt

Uses the pre-trained model in `model.joblib` if it exists (fast). If it doesn't,
it trains once and saves it for you. The .txt lists each team's starting XI
(see lineups_sample.txt for the format).
"""
import os, sys
from wc_model import load_predictor, Engine, format_prediction

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")

def get_predictor():
    if os.path.exists(MODEL_PATH):
        print("Loading pre-trained model (model.joblib)...")
        return load_predictor(MODEL_PATH)
    print("No saved model found - training once and saving it for next time...")
    eng = Engine()
    eng.save(MODEL_PATH)
    return eng

def main():
    if len(sys.argv) < 2:
        print("usage: python predict.py <lineups.txt>"); sys.exit(1)
    predictor = get_predictor()
    out = predictor.predict_file(sys.argv[1])
    print(format_prediction(out))

if __name__ == "__main__":
    main()
