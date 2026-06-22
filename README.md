# Player-based World Cup Match Predictor ⚽

Predicts the result of an international football match — **Team A win / Draw / Team B win** —
from the **actual starting XI** of each side. Change the eleven players and the prediction
changes: a weak Argentina lineup loses to France, a full-strength one is a coin flip.

It's a multiclass classifier. Each player's strength comes from the EA **FC26** ratings; a
starting XI is turned into strength features (mean rating, star power, and goalkeeper /
defense / midfield / attack strength), and the model maps the gap between the two XIs to an
outcome, with team Elo and venue as light context.

---

## 1. Requirements

- Python 3.9+
- Packages: `pandas`, `numpy`, `scikit-learn` (plus `jupyter` and `matplotlib` only if you want to run the notebook)

Install everything at once with the included requirements file:

```bash
pip install -r requirements.txt
```

Or install just the core (without the notebook extras):

```bash
pip install pandas numpy scikit-learn
```

---

## 2. Files

| File | What it is |
|------|------------|
| `train_model.py` | Trains the model **once** and saves it to `model.joblib`. |
| `predict.py` | Command-line tool: loads the saved model and predicts from a lineup `.txt`. |
| `evaluate.py` | Command-line tool: measures model accuracy, log-loss, and baselines. |
| `wc_model.py` | The engine — builds features, trains, saves/loads, exposes `predict_xis()` / `predict_file()`. |
| `model.joblib` | The saved trained model (created by `train_model.py`). |
| `lineups_sample.txt` | Example input (Argentina vs France) showing the required format. |
| `example_lineup.txt` | Another worked example (Brazil vs England) with inline instructions. |
| `world_cup_player_predictor.ipynb` | Full walkthrough: feature building, evaluation, sensitivity demo, 2026 fixtures. |
| `players_fc26.csv` | Player rating database (~18k players). **Required.** |
| `results.csv` | International match results 1872→2026, used for team Elo. **Required.** |

All files must stay in the **same folder** — the scripts load `players_fc26.csv` and
`results.csv` from next to `wc_model.py`.

---

## 3. Quick start — train once, then predict

**Step 1 — train the model once** (reads the data, saves `model.joblib`, ~few seconds):

```bash
python train_model.py
```

**Step 2 — predict any match** (loads the saved model instantly, no retraining):

```bash
python predict.py lineups_sample.txt
```

You only re-run `train_model.py` when you change the data. Every prediction after that just
loads `model.joblib`. (If you skip step 1, `predict.py` will train once automatically the first
time and save the model for you.)

Example output:

```
====================================================
Argentina  vs  France   (neutral venue)
====================================================
  Argentina              win :  32.8%
  Draw                       :  33.5%
  France                 win :  33.7%
  ----
  XI strength  Argentina: 82.8   France: 86.2
  Most likely  : France
```

(The model trains on startup, which takes a few seconds, then prints the result.)

---

## 4. The input `.txt` format

Create a plain-text file with each team's starting XI:

```
# Venue: neutral

[Argentina]
E. Martínez
N. Molina
C. Romero
L. Martínez Quarta
N. Tagliafico
R. De Paul
E. Fernández
A. Mac Allister
L. Messi
J. Alvarez
A. Di María

[France]
M. Maignan
... (11 names)
```

Rules:

- `[Team Name]` headers mark each side; the **first** team is "A", the **second** is "B".
- List the **11 starting players**, one name per line, under each header.
- Names are matched against FC26. `F. Lastname` (e.g. `L. Messi`) or the full name both work.
  Unrecognised names fall back to a default rating and are flagged in the output.
- Optional venue line:
  - `# Venue: neutral` → neutral ground (default; typical for World Cup knockouts)
  - `# Venue: home` → the **first** team plays at home (adds home advantage)
- Lines beginning with `#`, and blank lines, are ignored.

Then run:

```bash
python predict.py path/to/your_lineups.txt
```

---

## 5. Use it from Python

```python
from wc_model import Engine

eng = Engine()      # loads data + trains once

argentina = ["E. Martínez","N. Molina","C. Romero","L. Martínez Quarta","N. Tagliafico",
             "R. De Paul","E. Fernández","A. Mac Allister","L. Messi","J. Alvarez","A. Di María"]
france    = ["M. Maignan","J. Kounde","W. Saliba","D. Upamecano","T. Hernandez","A. Tchouameni",
             "E. Camavinga","A. Griezmann","K. Mbappé","O. Dembélé","M. Thuram"]

out = eng.predict_xis(argentina, france, teamA="Argentina", teamB="France", neutral=True)
print(out["proba"])          # [P(Argentina win), P(draw), P(France win)]
```

`Engine.predict_file("lineups.txt")` does the same starting from a `.txt`.

---

## 6. Check the accuracy

Run the evaluation script:

```bash
python evaluate.py
```

It trains on older matches, tests on the most recent ones the model has never seen, and prints:

- **Accuracy** and **log-loss** for the full model
- The same metrics for **players-only** and **Elo-only**, plus **naive baselines**, so you can see the model beats guessing
- A **per-class report** and **confusion matrix** (how it does on wins vs draws)
- A **5-fold cross-validation** score (stability across different splits)

How to read it:

- **Plain 3-way accuracy ≈ 0.55** — it calls the exact outcome (win/draw/loss) about 55% of the time, vs ~46% for always picking the favourite. This is the *strictest* metric and it understates the model.
- **Top-2 accuracy ≈ 0.83** — the true result is in the model's two likeliest outcomes 83% of the time.
- **Win/Loss accuracy ≈ 0.76** — if you ignore draws and just ask "which side wins", it's right ~76%.
- **Selective prediction** — accuracy rises as you only act on confident calls: ~70% at the 60%-confidence level, **~81% at the 70%-confidence level** (on fewer matches). This is exactly how betting models operate.
- **Log-loss ≈ 0.93** (lower is better) — beats the class-prior baseline (~1.06), so the probabilities are genuinely informative.
- **Draws** are predicted rarely — they're the minority class and almost never the single most-likely outcome. Read draw probability as a number, not the headline pick. This is normal for football models.

### Why not 90%?

Three-way football prediction has a hard ceiling around **53–58%** — that's where professional
bookmakers and published academic models sit. Football is low-scoring and high-variance (one
deflection, one red card decides a match), and draws are close to random. **Any model that claims
~90% on win/draw/loss is leaking the answer into training and will fail on real unseen matches.**
The honest way to get high accuracy is *selective prediction* (above): only commit when the model
is confident, and you reach the 80s — on the subset of matches where the result is more predictable.

> Note: accuracy here is measured with each team represented by its strongest XI (see Limitations).
> It tells you how well player-strength predicts results in general; a single match with real
> lineups is then scored the same way.

---

## 7. Run the notebook

```bash
jupyter notebook world_cup_player_predictor.ipynb
```

Run the cells top to bottom. It explains the features, shows an honest time-based evaluation
(train pre-June-2023, test after), demonstrates that swapping players changes the prediction,
and predicts the remaining 2026 World Cup fixtures assuming each team fields its strongest XI.

---

## 8. How it works (short version)

1. **Player strength** — each player has an FC26 `overall` rating and a position.
2. **XI → features** — an XI becomes: mean rating, top-3 mean (star power), average international
   reputation, and per-line strength for GK / defense / midfield / attack.
3. **Training** — for ~4,900 internationals (2014–2026), each team is represented by its strongest
   available XI; the model learns how the **XI-strength gap** maps to win / draw / loss. Team Elo
   (from 150+ years of results) and venue are added as context.
4. **Model** — multinomial logistic regression: calibrated, and monotone (a stronger XI never
   lowers your win probability).
5. **Prediction** — your two XIs are scored with the same features.

**Validation:** trained before June 2023, tested after. Players + Elo gives the best log-loss
(≈0.93) versus the naive class-prior baseline (≈1.06).

---

## 9. Limitations

- **Lineup proxy in training.** Public data has no historical match lineups, so training
  approximates each team by its strongest current FC26 players. The model learns the
  *relationship* between XI strength and results, which transfers to any XI you enter. Plugging
  in per-season player ratings would make training fully era-accurate (the code is structured for
  that upgrade).
- **Name matching.** Use names as they appear in FC26; unmatched names use a default rating and
  are flagged.
- **Conservative tails.** International football is high-variance, so probabilities rarely exceed
  ~90%.
- **Single match only.** For full tournament-win odds, wrap `predict_xis()` in a Monte-Carlo
  bracket simulation.

---

## 10. Data sources

- Player ratings: EA Sports **FC26** dataset (`players_fc26.csv`).
- Match results: [martj42/international_results](https://github.com/martj42/international_results) (`results.csv`).
