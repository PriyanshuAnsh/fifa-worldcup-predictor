"""
wc_model.py — Player/XI-based football match outcome predictor.

Given the starting XI of each team, predicts P(team A win / draw / team B win).
The model learns how a gap in *player strength* (from FC26 ratings) maps to match
results, using ~150 years of international results for context (team Elo + venue).

Public API
----------
    eng = Engine()                       # loads data + trains (a few seconds)
    eng.predict_xis(namesA, namesB, teamA, teamB, neutral=True)
    eng.predict_file("lineups.txt")
    parse_lineup_file(path)              # -> (teamA, namesA, teamB, namesB, neutral)

Data files expected next to this module:
    players_fc26.csv   (EA FC26 player ratings; columns: short_name, long_name,
                        overall, player_positions, nationality_name, international_reputation)
    results.csv        (international match results 1872->; martj42/international_results)
"""
import os, re, unicodedata, difflib
import numpy as np, pandas as pd, joblib
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))

# FC26 nationality_name -> results.csv team name
NAT_MAP = {"Cabo Verde":"Cape Verde","Curacao":"Curaçao","Czechia":"Czech Republic",
           "Congo DR":"DR Congo","Côte d'Ivoire":"Ivory Coast","Korea Republic":"South Korea",
           "Türkiye":"Turkey","Korea DPR":"North Korea","China PR":"China"}
GROUPS = ["GK","DEF","MID","FWD"]
DIFFS  = ["xi_mean","xi_top3","xi_rep","str_GK","str_DEF","str_MID","str_FWD"]
FEATS  = [f"d_{k}" for k in DIFFS] + ["elo_diff","neutral"]
DEFAULT_OVERALL = 68.0   # rating assumed for an unrecognised player name


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii","ignore").decode()
    return re.sub(r"[^a-z ]", "", s.lower()).strip()

def _pos_group(p):
    p = str(p).split(",")[0].strip()
    if p == "GK": return "GK"
    if p in {"CB","LB","RB","LWB","RWB","LCB","RCB"}: return "DEF"
    if p in {"CDM","CM","CAM","LM","RM","LCM","RCM","LDM","RDM","CF"}: return "MID"
    return "FWD"

def _xi_features(rows):
    """rows: DataFrame with columns overall, grp, international_reputation (<=11 rows)."""
    ov = rows["overall"].values.astype(float)
    f = {"xi_mean": ov.mean(),
         "xi_top3": np.sort(ov)[::-1][:3].mean(),
         "xi_rep":  rows["international_reputation"].mean()}
    for g in GROUPS:
        sub = rows.loc[rows["grp"] == g, "overall"]
        f[f"str_{g}"] = sub.mean() if len(sub) else ov.mean() - 6
    return f


class BasePredictor:
    """Runtime prediction from two starting XIs.
    Requires the attributes: self.model (trained), self.elo (dict), self.P (player table)."""

    # ---- runtime player lookup ----
    def find_player(self, name):
        n = _norm(name)
        if not n: return None
        for col in ("n_short", "n_long"):
            m = self.P[self.P[col] == n]
            if len(m): return m.sort_values("overall", ascending=False).iloc[0]
        last = n.split()[-1]
        m = self.P[self.P.n_long.str.contains(r"\b"+re.escape(last)+r"\b", regex=True, na=False)]
        if len(m): return m.sort_values("overall", ascending=False).iloc[0]
        cand = difflib.get_close_matches(n, self.P.n_short.tolist(), n=1, cutoff=0.82)
        if cand: return self.P[self.P.n_short == cand[0]].sort_values("overall", ascending=False).iloc[0]
        return None

    def _xi_from_names(self, names):
        recs, matched, missing = [], [], []
        for nm in names:
            p = self.find_player(nm)
            if p is None:
                missing.append(nm)
                recs.append({"overall": DEFAULT_OVERALL, "grp": "MID", "international_reputation": 1})
            else:
                matched.append((nm, p.short_name, float(p.overall), p.grp))
                recs.append({"overall": float(p.overall), "grp": p.grp,
                             "international_reputation": float(p.international_reputation)})
        return pd.DataFrame(recs), matched, missing

    def predict_xis(self, namesA, namesB, teamA=None, teamB=None, neutral=True):
        xa, matA, misA = self._xi_from_names(namesA)
        xb, matB, misB = self._xi_from_names(namesB)
        fa, fb = _xi_features(xa), _xi_features(xb)
        row = {f"d_{k}": fa[k]-fb[k] for k in DIFFS}
        ea = self.elo.get(teamA, 1500.0); eb = self.elo.get(teamB, 1500.0)
        hb = 0 if neutral else 65
        row["elo_diff"] = (ea+hb)-eb; row["neutral"] = int(neutral)
        proba = self.model.predict_proba(pd.DataFrame([row])[FEATS])[0]
        return {"proba": proba, "feat_A": fa, "feat_B": fb,
                "matched_A": matA, "matched_B": matB, "missing_A": misA, "missing_B": misB,
                "elo_A": ea, "elo_B": eb}

    def predict_file(self, path):
        teamA, namesA, teamB, namesB, neutral = parse_lineup_file(path)
        out = self.predict_xis(namesA, namesB, teamA, teamB, neutral)
        out.update(teamA=teamA, teamB=teamB, neutral=neutral)
        return out

    # ---- persistence ----
    def save(self, path="model.joblib"):
        """Save the trained model + everything prediction needs to a single file."""
        if not os.path.isabs(path):
            path = os.path.join(HERE, path)
        joblib.dump({"model": self.model,
                     "elo": dict(self.elo),                 # plain dict (picklable)
                     "players": self.P,
                     "nat_feat": getattr(self, "nat_feat", {})}, path)
        return path


class Predictor(BasePredictor):
    """Lightweight predictor loaded from a saved bundle — no data loading, no training."""
    def __init__(self, bundle):
        self.model = bundle["model"]
        self.elo = bundle["elo"]
        self.P = bundle["players"]
        self.nat_feat = bundle.get("nat_feat", {})


def load_predictor(path="model.joblib"):
    """Load a previously trained model saved with Engine.save()."""
    if not os.path.isabs(path):
        path = os.path.join(HERE, path)
    return Predictor(joblib.load(path))


class Engine(BasePredictor):
    def __init__(self, players_csv=None, results_csv=None, train_since="2014-01-01"):
        self.P = pd.read_csv(players_csv or os.path.join(HERE, "players_fc26.csv"), low_memory=False)
        self.R = pd.read_csv(results_csv or os.path.join(HERE, "results.csv"))
        self._prep_players()
        self._build_elo()
        self._build_nation_xis()
        self._train(train_since)

    # ---- players ----
    def _prep_players(self):
        P = self.P
        P["nation"] = P["nationality_name"].replace(NAT_MAP)
        P["grp"] = P["player_positions"].map(_pos_group)
        P["international_reputation"] = pd.to_numeric(P["international_reputation"], errors="coerce").fillna(1)
        P["overall"] = pd.to_numeric(P["overall"], errors="coerce")
        P = P.dropna(subset=["overall"])
        P["n_short"] = P["short_name"].map(_norm)
        P["n_long"]  = P["long_name"].map(_norm)
        self.P = P

    def _nation_xi(self, nation, formation=(1,4,3,3)):
        pool = self.P[self.P["nation"] == nation]
        if len(pool) < 8: return None
        pick = [pool[pool["grp"] == g].sort_values("overall", ascending=False).head(k)
                for g, k in zip(GROUPS, formation)]
        xi = pd.concat(pick)
        if len(xi) < 11:
            rest = pool[~pool.index.isin(xi.index)].sort_values("overall", ascending=False)
            xi = pd.concat([xi, rest.head(11 - len(xi))])
        return xi.head(11)

    def _build_nation_xis(self):
        self.nat_feat = {}
        for n in self.P["nation"].dropna().unique():
            xi = self._nation_xi(n)
            if xi is not None and len(xi) >= 10:
                self.nat_feat[n] = _xi_features(xi)

    # ---- elo (team context) ----
    @staticmethod
    def _tw(t):
        t = str(t)
        if t == "FIFA World Cup": return 60
        if "qualification" in t.lower(): return 40
        if t in ("UEFA Euro","Copa América","African Cup of Nations","AFC Asian Cup","Gold Cup"): return 50
        if t == "Friendly": return 20
        return 35

    def _build_elo(self):
        R = self.R
        R["date"] = pd.to_datetime(R["date"])
        R["neutral"] = R["neutral"].map({"TRUE":True,"FALSE":False,True:True,False:False})
        R = R.sort_values("date").reset_index(drop=True)
        played = R[R.home_score.notna() & R.away_score.notna()].copy()
        played["home_score"] = played.home_score.astype(int)
        played["away_score"] = played.away_score.astype(int)
        elo = defaultdict(lambda: 1500.0); hist = {}
        for r in played.itertuples(index=False):
            h, a = r.home_team, r.away_team; rh, ra = elo[h], elo[a]
            hb = 0 if r.neutral else 65
            eh = 1/(1+10**((ra-(rh+hb))/400))
            hist[(r.date, h, a)] = (rh, ra)
            sh = 1 if r.home_score > r.away_score else (0.5 if r.home_score == r.away_score else 0)
            gd = abs(r.home_score - r.away_score)
            m = 1 if gd <= 1 else (1.5 if gd == 2 else 1.75 + (gd-3)/8)
            K = self._tw(r.tournament) * m
            elo[h] = rh + K*(sh-eh); elo[a] = ra + K*((1-sh)-(1-eh))
        self.elo = elo; self._elo_hist = hist; self.played = played

    # ---- training ----
    def _train(self, since):
        rows = []
        for r in self.played[self.played.date >= since].itertuples(index=False):
            h, a = r.home_team, r.away_team
            if h not in self.nat_feat or a not in self.nat_feat: continue
            fh, fa = self.nat_feat[h], self.nat_feat[a]
            rh, ra = self._elo_hist[(r.date, h, a)]; hb = 0 if r.neutral else 65
            d = {f"d_{k}": fh[k]-fa[k] for k in DIFFS}
            d["elo_diff"] = (rh+hb)-ra; d["neutral"] = int(r.neutral); d["date"] = r.date
            d["target"] = 0 if r.home_score > r.away_score else (1 if r.home_score == r.away_score else 2)
            rows.append(d)
        self.train_df = pd.DataFrame(rows)
        self.model = make_pipeline(StandardScaler(),
                                   LogisticRegression(max_iter=2000, C=1.0))
        self.model.fit(self.train_df[FEATS], self.train_df["target"])


def parse_lineup_file(path):
    """
    Lineup .txt format:

        # Venue: neutral            (optional: 'neutral' or 'home' = team A at home)
        [Argentina]
        E. Martínez
        N. Molina
        ... (11 names)
        [France]
        M. Maignan
        ... (11 names)
    """
    teamA = teamB = None; A, B = [], []; cur = None; neutral = True
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line: continue
            low = line.lower()
            if low.startswith("#"):
                if "venue" in low and "home" in low: neutral = False
                if "venue" in low and "neutral" in low: neutral = True
                continue
            m = re.match(r"^\[(.+)\]$", line)
            if m:
                name = m.group(1).strip()
                if teamA is None: teamA, cur = name, A
                else: teamB, cur = name, B
                continue
            if cur is not None:
                cur.append(line)
    if not A or not B:
        raise ValueError("Could not parse two teams. Use [Team] headers, then 11 player names each.")
    return teamA, A, teamB, B, neutral


def format_prediction(out):
    pa, pd_, pb = out["proba"]
    A, B = out.get("teamA","Team A"), out.get("teamB","Team B")
    lines = [f"{'='*52}",
             f"{A}  vs  {B}   ({'neutral venue' if out.get('neutral',True) else A+' at home'})",
             f"{'='*52}",
             f"  {A:<22s} win : {pa*100:5.1f}%",
             f"  {'Draw':<22s}     : {pd_*100:5.1f}%",
             f"  {B:<22s} win : {pb*100:5.1f}%",
             f"  ----",
             f"  XI strength  {A}: {out['feat_A']['xi_mean']:.1f}   {B}: {out['feat_B']['xi_mean']:.1f}",
             f"  Most likely  : {[A,'Draw',B][int(np.argmax(out['proba']))]}"]
    if out["missing_A"]: lines.append(f"  [!] {A} unrecognised (used default {DEFAULT_OVERALL:.0f}): {', '.join(out['missing_A'])}")
    if out["missing_B"]: lines.append(f"  [!] {B} unrecognised (used default {DEFAULT_OVERALL:.0f}): {', '.join(out['missing_B'])}")
    return "\n".join(lines)
