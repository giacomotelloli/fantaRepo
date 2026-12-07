"""Reti neurali bayesiane per la predizione di voto e fantavoto.

Porting del notebook 6_neural_network_training_and_prediction.

Richiede TensorFlow + TensorFlow Probability (solo questo modulo: il resto
dell'app funziona senza). Installazione nel venv del progetto (Python 3.10),
stesse versioni dell'ambiente fantabeto già collaudato:
    pip install tensorflow-cpu==2.20.* tensorflow-probability==0.25.* tf-keras

Uso da riga di comando:
    python -m fantarepo.models.nn_votes train [--no-load] [--with-current]
    python -m fantarepo.models.nn_votes predict --matchday 8
    python -m fantarepo.models.nn_votes predict-avg

Output del training: pesi e scaler in data/saves/.
Output delle predizioni: data/outputs/pred_matchday_N.xlsx e pred_avg_seriea.xlsx,
con i parametri delle distribuzioni (loc, scale, skewness, tailweight) usati
dalle simulazioni NumPy.
"""

import pickle
import shutil
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from fantarepo import config
from fantarepo.datasets.calendar import load_calendar, match_for_team
from fantarepo.models.features import (features_abs, features_rel, features_rel_gamecorr,
                                       features_abs_gk, features_rel_gk_predict)

# Le colonne dei database prima delle feature (matchday..fantavote) e le feature
# assolute iniziali escluse dal training: vedi notebook 6.
F_START = 14      # giocatori di movimento: salta anche r, games, games_starts, minutes
F_START_GK = 13   # portieri: salta anche gk_games, gk_games_starts, gk_minutes


def _import_tf():
    # TFP 0.25 richiede Keras 2: con TF >= 2.16 va usato tf-keras
    import os
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    try:
        import tensorflow as tf
        import tensorflow_probability as tfp
        tf.keras.backend.set_floatx("float32")
        return tf, tfp
    except ImportError as e:
        raise RuntimeError(
            "TensorFlow/TFP non installati. Nel venv del progetto esegui:\n"
            "pip install tensorflow-cpu==2.20.* tensorflow-probability==0.25.* tf-keras") from e


# --- Caricamento dati di training -------------------------------------------

def load_training_data(log: Callable = print, include_current: bool = False,
                       n_seasons: int = 3, exclude: Optional[list] = None):
    """Concatena i database delle stagioni disponibili.

    n_seasons: quante stagioni concluse usare, le più recenti (0 = tutte). I
    dati recenti sono i più rappresentativi (rose e stili di gioco cambiano),
    quindi di default si allena sulle ultime 3.

    include_current: se True aggiunge anche la stagione in corso. È comodo
    quando servono più dati, ma toglie il senso alla valutazione: il modello
    verrebbe usato per prevedere giornate di una stagione da cui ha già
    imparato, e ogni misura di bontà fatta su quelle giornate risulterebbe
    ottimistica. Per allenare oggi e predire le prossime giornate, lasciarlo a
    False: si allena sulle stagioni concluse e la corrente resta terreno
    vergine.
    """
    dbs, dbs_gk = [], []

    season_dirs = sorted(config.MID_DIR.glob("season*"))
    if exclude:
        # validazione walk-forward: si toglie la stagione da prevedere, cosi'
        # il modello non ha mai visto quei giocatori in quell'annata ne' dopo
        season_dirs = [d for d in season_dirs if d.name not in set(exclude)]
        log(f"Stagioni escluse dal training: {', '.join(exclude)}")
    if n_seasons and n_seasons > 0:
        season_dirs = season_dirs[-n_seasons:]   # le più recenti (nomi ordinati)

    paths = list(season_dirs)
    if include_current:
        paths = [config.MID_DIR] + paths
        log("ATTENZIONE: la stagione in corso è inclusa nel training. "
            "Le predizioni su di essa non sono più fuori campione.")
    else:
        log(f"Training sulle {len(season_dirs)} stagioni concluse più recenti "
            f"({', '.join(p.name for p in season_dirs)}); "
            "la stagione in corso resta fuori.")

    # Raccoglie tutti i database e poi tiene solo quelli con la larghezza
    # (numero di colonne) più comune: le liste feature possono cambiare, ma
    # tutti i database rigenerati insieme condividono lo stesso formato. Così
    # non serve un numero fisso e i formati vecchi/incoerenti vengono scartati.
    raw, raw_gk = [], []
    for p in paths:
        f = p / "database_entries.xlsx"
        f_gk = p / "database_entries_gk.xlsx"
        if f.exists():
            raw.append((f, pd.read_excel(f, index_col=0)))
        if f_gk.exists():
            raw_gk.append((f_gk, pd.read_excel(f_gk, index_col=0)))

    def _keep_consistent(items, kind):
        if not items:
            return []
        from collections import Counter
        ref = Counter(df.shape[1] for _, df in items).most_common(1)[0][0]
        kept = []
        for path, df in items:
            if df.shape[1] == ref:
                kept.append(df)
                log(f"{path}: {len(df)} righe")
            else:
                log(f"{path}: SCARTATO ({kind}: {df.shape[1]} colonne, atteso {ref}). "
                    "Rigenera i database con rebuild_all_databases.")
        return kept

    dbs = _keep_consistent(raw, "movimento")
    dbs_gk = _keep_consistent(raw_gk, "portieri")

    if not dbs:
        raise RuntimeError(
            "Nessun database di training trovato in mid_outputs/seasonXXXX. "
            "Servono almeno una stagione conclusa con i suoi dataset costruiti, "
            "oppure includi la stagione in corso (--with-current), accettando "
            "che le predizioni su di essa non siano più fuori campione.")

    db = pd.concat(dbs, ignore_index=True)
    db_gk = pd.concat(dbs_gk, ignore_index=True) if dbs_gk else pd.DataFrame()
    return db, db_gk


def build_xy(db: pd.DataFrame):
    npdb = np.array(db)
    y = npdb[:, [5, 9]]  # vote, fantavote

    X = npdb[:, F_START:]

    # aggiungi fattore casa e ruolo (one-hot D/C/A)
    toadd = np.zeros((X.shape[0], 4))
    toadd[:, 0] = npdb[:, 4]           # home
    toadd[:, 1] = npdb[:, 10] == "D"
    toadd[:, 2] = npdb[:, 10] == "C"
    toadd[:, 3] = npdb[:, 10] == "A"

    return np.concatenate((X, toadd), axis=1), y


def build_xy_gk(db_gk: pd.DataFrame):
    npdb = np.array(db_gk)
    y = npdb[:, [5, 9, 6]]             # vote, fantavote, goals
    y[:, 2] = (y[:, 2] == 0) * 1       # clean sheet

    X = npdb[:, F_START_GK:]

    toadd = np.zeros((X.shape[0], 1))
    toadd[:, 0] = npdb[:, 4]           # home
    return np.concatenate((X, toadd), axis=1), y


# --- Modelli ------------------------------------------------------------------

def build_model_outfield(x_len: int, compile_model: bool = True):
    tf, tfp = _import_tf()
    tfk = tf.keras

    tailweight_min, tailweight_range = 0.5, 1.2

    def prob_dist(t):
        return tfp.distributions.SinhArcsinh(
            loc=t[..., 0], scale=1e-3 + tf.math.softplus(t[..., 1]),
            skewness=t[..., 2],
            tailweight=tailweight_min + tailweight_range * tf.math.sigmoid(t[..., 3]),
            allow_nan_stats=False)

    inputs = tfk.layers.Input(shape=(x_len,), name="input")
    x = tfk.layers.Dropout(0.2)(inputs)
    x = tfk.layers.Dense(16, activation="relu")(x)
    x = tfk.layers.Dropout(0.2)(x)
    x = tfk.layers.Dense(16, activation="relu")(x)

    x1 = tfk.layers.Dense(8, activation="sigmoid")(x)
    x1 = tfk.layers.Dense(4, activation="linear")(x1)
    out_1 = tfp.layers.DistributionLambda(prob_dist)(x1)

    x2 = tfk.layers.Dense(8, activation="sigmoid")(x)
    x2 = tfk.layers.Dense(4, activation="linear")(x2)
    out_2 = tfp.layers.DistributionLambda(prob_dist)(x2)

    model = tf.keras.Model(inputs, [out_1, out_2])
    # in inferenza l'optimizer non serve: senza compile non ci sono slot da
    # ripristinare e i pesi salvati (checkpoint con optimizer legacy) si
    # caricano senza il ValueError "legacy optimizer into v2.11+ Optimizer".
    if compile_model:
        model.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=0.001),
                      loss=lambda x_, rv_x: -rv_x.log_prob(x_))
    return model


def build_model_gk(x_len: int, compile_model: bool = True):
    tf, tfp = _import_tf()
    tfk = tf.keras

    tailweight_min, tailweight_range = 0.5, 0.8

    def prob_dist(t):
        return tfp.distributions.SinhArcsinh(
            loc=t[..., 0], scale=1e-3 + tf.math.softplus(t[..., 1]),
            skewness=t[..., 2],
            tailweight=tailweight_min + tailweight_range * tf.math.sigmoid(t[..., 3]),
            allow_nan_stats=False)

    inputs = tfk.layers.Input(shape=(x_len,), name="input")
    x = tfk.layers.Dense(16, activation="relu")(inputs)
    x = tfk.layers.Dropout(0.3)(x)
    x = tfk.layers.Dense(16, activation="relu")(x)

    x1 = tfk.layers.Dense(16, activation="sigmoid")(x)
    x1 = tfk.layers.Dropout(0.2)(x1)
    x1 = tfk.layers.Dense(4, activation="linear")(x1)
    out_1 = tfp.layers.DistributionLambda(prob_dist)(x1)

    x2 = tfk.layers.Dense(16, activation="sigmoid")(x)
    x2 = tfk.layers.Dense(4, activation="linear")(x2)
    out_2 = tfp.layers.DistributionLambda(prob_dist)(x2)

    x3 = tfk.layers.Dense(8, activation="sigmoid")(x)
    x3 = tfk.layers.Dropout(0.2)(x3)
    x3 = tfk.layers.Dense(1, activation="sigmoid")(x3)
    out_3 = tfp.layers.DistributionLambda(
        lambda t: tfp.distributions.Bernoulli(probs=t[..., 0]))(x3)

    model = tf.keras.Model(inputs, [out_1, out_2, out_3])
    if compile_model:
        model.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=0.001),
                      loss=lambda x_, rv_x: -rv_x.log_prob(x_))
    return model


# --- Training -----------------------------------------------------------------

def train(load_weights: bool = True, log: Callable = print,
          include_current: bool = False, n_seasons: int = 3,
          exclude: Optional[list] = None, save_dir=None) -> None:
    """Allena entrambe le reti e salva pesi + scaler in data/saves.

    load_weights=True: riparte dai pesi salvati (fine tuning);
    load_weights=False: training da zero (nuovi scaler).
    include_current: includere anche la stagione in corso nei dati di training
    (vedi `load_training_data`: normalmente no).
    """
    tf, tfp = _import_tf()
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score

    save_dir = Path(save_dir) if save_dir else config.SAVES_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    db, db_gk = load_training_data(log, include_current=include_current,
                                   n_seasons=n_seasons, exclude=exclude)

    # ---- giocatori di movimento ----
    X, y = build_xy(db)
    X_train_, X_test_, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=12)

    if load_weights and (save_dir / "scaler.pkl").exists():
        scaler = pickle.load(open(save_dir / "scaler.pkl", "rb"))
    else:
        scaler = StandardScaler()
        scaler.fit(X)

    X_train = scaler.transform(X_train_)
    X_test = scaler.transform(X_test_)

    model = build_model_outfield(X_train.shape[1])
    if load_weights and (save_dir / "modelb.index").exists():
        model.load_weights(str(save_dir / "modelb")).expect_partial()
        log("Pesi outfield caricati, fine tuning...")

    callback = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10)
    model.fit(X_train.astype("float32"),
              [y_train[:, 0].astype("float32"), y_train[:, 1].astype("float32")],
              validation_data=(X_test.astype("float32"),
                               [y_test[:, 0].astype("float32"), y_test[:, 1].astype("float32")]),
              batch_size=256, shuffle=True, epochs=1000, verbose=2, callbacks=[callback])

    def sample_predict(model_, X_, iterations=100):
        out = np.zeros((2, X_.shape[0]))
        dist = model_(X_.astype("float32"))
        for _ in range(iterations):
            out[0, :] += dist[0].sample()
            out[1, :] += dist[1].sample()
        return out.transpose() / iterations

    y_pred = sample_predict(model, X_test)
    log(f"R2 outfield (test) - voto: {r2_score(y_test[:, 0].astype(float), y_pred[:, 0]):.3f}, "
        f"fantavoto: {r2_score(y_test[:, 1].astype(float), y_pred[:, 1]):.3f}")

    pickle.dump(scaler, open(save_dir / "scaler.pkl", "wb"))
    model.save_weights(str(save_dir / "modelb"))
    log("Salvati scaler.pkl e pesi modelb")

    # ---- portieri ----
    X_gk, y_gk = build_xy_gk(db_gk)
    X_gk_train_, X_gk_test_, y_gk_train, y_gk_test = train_test_split(
        X_gk, y_gk, test_size=0.2, random_state=18)

    if load_weights and (save_dir / "scaler_gk.pkl").exists():
        scaler_gk = pickle.load(open(save_dir / "scaler_gk.pkl", "rb"))
    else:
        scaler_gk = StandardScaler()
        scaler_gk.fit(X_gk)

    X_gk_train = scaler_gk.transform(X_gk_train_)
    X_gk_test = scaler_gk.transform(X_gk_test_)

    model_gk = build_model_gk(X_gk_train.shape[1])
    if load_weights and (save_dir / "modelb_gk.index").exists():
        model_gk.load_weights(str(save_dir / "modelb_gk")).expect_partial()
        log("Pesi gk caricati, fine tuning...")

    callback = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=50)
    model_gk.fit(X_gk_train.astype("float32"),
                 [y_gk_train[:, 0].astype("float32"), y_gk_train[:, 1].astype("float32"),
                  y_gk_train[:, 2].astype("int")],
                 validation_data=(X_gk_test.astype("float32"),
                                  [y_gk_test[:, 0].astype("float32"),
                                   y_gk_test[:, 1].astype("float32"),
                                   y_gk_test[:, 2].astype("int")]),
                 batch_size=128, shuffle=True, epochs=2500, verbose=2, callbacks=[callback])

    pickle.dump(scaler_gk, open(save_dir / "scaler_gk.pkl", "wb"))
    model_gk.save_weights(str(save_dir / "modelb_gk"))
    log("Salvati scaler_gk.pkl e pesi modelb_gk")


# --- Predizione -----------------------------------------------------------------

class VotePredictor:
    """Carica pesi e scaler salvati e genera predizioni per i giocatori."""

    def __init__(self, log: Callable = print, save_dir=None):
        """save_dir: da dove leggere pesi e scaler (default data/saves).
        Serve per usare modelli di validazione walk-forward senza toccare
        quelli di produzione."""
        self.tf, self.tfp = _import_tf()
        self.log = log
        save_dir = Path(save_dir) if save_dir else config.SAVES_DIR

        self.players_orig = pd.read_excel(config.MID_DIR / "players_stats.xlsx", index_col=3)
        # players_stats_rwk affina le statistiche con le stagioni passate, ma va
        # usato solo se il suo indice sono davvero i nomi dei giocatori e combacia
        # col listino: una vecchia versione del rework salvava nomi interi
        # (0,1,2...), che poi non si agganciano al listone dell'asta. In quel caso
        # (o se il file manca) si ripiega su players_stats.xlsx, che i nomi giusti
        # ce li ha sempre.
        self.players = self.players_orig
        rwk = config.MID_DIR / "players_stats_rwk.xlsx"
        if rwk.exists():
            cand = pd.read_excel(rwk, index_col=3)
            overlap = len(set(cand.index) & set(self.players_orig.index))
            if overlap >= 0.5 * len(self.players_orig):
                self.players = cand
            else:
                log("players_stats_rwk.xlsx ha indici non coerenti col listino "
                    "(rework da rigenerare): uso players_stats.xlsx")
        else:
            log("players_stats_rwk.xlsx mancante: uso players_stats.xlsx")

        team_data = pd.read_excel(config.MID_DIR / "team_data.xlsx", index_col=0)
        avg_row = pd.DataFrame(index=["Avg"], data=[team_data.mean(numeric_only=True)],
                               columns=team_data.columns)
        avg_row.loc["Avg", "team"] = "Avg"
        self.team_data = pd.concat([team_data, avg_row])

        self.scaler = pickle.load(open(save_dir / "scaler.pkl", "rb"))
        self.scaler_gk = pickle.load(open(save_dir / "scaler_gk.pkl", "rb"))

        self.model = build_model_outfield(self.scaler.n_features_in_, compile_model=False)
        self.model.load_weights(str(save_dir / "modelb")).expect_partial()
        self.model_gk = build_model_gk(self.scaler_gk.n_features_in_, compile_model=False)
        self.model_gk.load_weights(str(save_dir / "modelb_gk")).expect_partial()

        self.cal_df = load_calendar()

    # -- feature per una partita --

    def _player_match_data(self, player, pteam, oppteam):
        if player not in self.players.index:
            return None
        pdata = self.players.loc[[player]]
        pteam_stats = self.team_data.loc[[pteam]].rename(index={pteam: player})
        oppteam_stats = self.team_data.loc[[oppteam]].rename(index={oppteam: player})
        oppteam_stats = oppteam_stats.rename(lambda x: "opp_" + x, axis="columns")
        return pd.concat([pdata, pteam_stats, oppteam_stats], axis=1)

    def _ext(self, player, pteam, oppteam):
        pdata = self._player_match_data(player, pteam, oppteam)
        if not isinstance(pdata, pd.DataFrame):
            return None
        out = pd.concat([pdata[features_abs], pdata[features_rel]], axis=1)
        out[features_rel] = out[features_rel] / max(pdata["minutes"].iloc[0], 1)
        out[features_rel_gamecorr] = out[features_rel_gamecorr] * (
            pdata["minutes"].iloc[0] / max(pdata["games"].iloc[0], 1) / 90)
        return out

    def _ext_gk(self, player, pteam, oppteam):
        pdata = self._player_match_data(player, pteam, oppteam)
        if not isinstance(pdata, pd.DataFrame):
            return None
        if pdata["gk_games"].iloc[0] <= 0:
            return None
        out = pd.concat([pdata[features_abs_gk], pdata[features_rel_gk_predict]], axis=1)
        out[features_rel_gk_predict] = (out[features_rel_gk_predict].to_numpy()
                                        / max(pdata["minutes"].iloc[0], 1))
        return out

    # -- predizione --

    def predict(self, player, team, opp_team, home=1):
        """Ritorna dict con MV/FV (media e ampiezza attesa) e parametri distribuzione."""
        np_grid = np.arange(0, 40, 0.002)

        if self.players["r"][player] == "P":
            ptest = self._ext_gk(player, team, opp_team)
            x = np.array(ptest)[:, 3:]
            x = np.concatenate((x, [[home]]), axis=1)
            dist = self.model_gk(self.scaler_gk.transform(x).astype("float32"))
            clean_sheet_prob = float(dist[2].probs.numpy()[0])
        else:
            ptest = self._ext(player, team, opp_team)
            x = np.array(ptest)[:, 4:]
            r = np.array(ptest)[0, 0]
            xadd = [[home, r == "D", r == "C", r == "A"]]
            x = np.concatenate((x, np.array(xadd, dtype=float)), axis=1)
            dist = self.model(self.scaler.transform(x).astype("float32"))
            clean_sheet_prob = 0.0

        px1 = dist[0].prob(np_grid)
        px2 = dist[1].prob(np_grid)
        m1 = float(np.average(np_grid, weights=px1))
        m2 = float(np.average(np_grid, weights=px2))

        if self.players["r"][player] == "P":
            s1 = (float(dist[0].quantile(0.9545)) - m1) / 2
            s2 = -(float(dist[1].quantile(1 - 0.9)) - m2) / 2
        else:
            s1 = (float(dist[0].quantile(0.9545)) - m1) / 2
            s2 = (float(dist[1].quantile(0.9)) - m2) / 2

        return {
            "MV": m1, "MV std": s1, "FV": m2, "FV std": s2,
            "MV loc": float(dist[0].loc.numpy()[0]), "MV scale": float(dist[0].scale.numpy()[0]),
            "MV skewness": float(dist[0].skewness.numpy()[0]),
            "MV tailweight": float(dist[0].tailweight.numpy()[0]),
            "FV loc": float(dist[1].loc.numpy()[0]), "FV scale": float(dist[1].scale.numpy()[0]),
            "FV skewness": float(dist[1].skewness.numpy()[0]),
            "FV tailweight": float(dist[1].tailweight.numpy()[0]),
            "Clean Sheet %": clean_sheet_prob * 100,
        }

    # -- generazione file di output --

    OUT_COLUMNS = ["player", "role", "team", "oppteam", "home", "starter", "vote%",
                   "MV", "MV std", "FV", "FV std",
                   "MV loc", "MV scale", "MV skewness", "MV tailweight",
                   "FV loc", "FV scale", "FV skewness", "FV tailweight", "Clean Sheet %"]

    def _write_output(self, output: pd.DataFrame, dest_name: str):
        output = output.set_index("player")
        output = output.sort_values(["team", "role", "FV"], ascending=[True, False, False])

        dest_file = config.OUT_DIR / dest_name
        template = config.OUT_DIR / "pred_matchday_base.xlsx"
        if template.exists():
            shutil.copyfile(template, dest_file)
            with pd.ExcelWriter(dest_file, mode="a", engine="openpyxl",
                                if_sheet_exists="replace") as writer:
                output.to_excel(writer, sheet_name="data")
        else:
            output.to_excel(dest_file, sheet_name="data")
        self.log(f"Salvato {dest_file}")
        return dest_file

    def generate_matchday(self, matchday: int, verbose: bool = True) -> pd.DataFrame:
        """Predizioni per tutti i giocatori per una giornata del calendario."""
        probables_file = config.MID_DIR / "match_probable_players.xlsx"
        probables = (pd.read_excel(probables_file, index_col=0)
                     if probables_file.exists() else pd.DataFrame())

        rows = []
        for player in self.players.index:
            try:
                team = self.players.loc[player]["team"]
                oppteam, home = match_for_team(self.cal_df, team, matchday)
                if oppteam is None:
                    continue
                p = self.predict(player, team, oppteam, home=home)

                starter, voteperc = 0, 0
                if len(probables) and player in probables.index:
                    starter = probables["starter"][player]
                    voteperc = probables["percentage"][player]

                rows.append([player, self.players["r"][player], team, oppteam, home,
                             starter, voteperc] + [p[c] for c in self.OUT_COLUMNS[7:]])
                if verbose:
                    self.log(f"{player}: MV {p['MV']:.2f}, FV {p['FV']:.2f}")
            except Exception:
                if verbose:
                    self.log(f"{player}: dati non disponibili")

        output = pd.DataFrame(rows, columns=self.OUT_COLUMNS)
        self._write_output(output, f"pred_matchday_{matchday}.xlsx")
        return output

    def generate_season(self, first: int = 1, last: int = 38) -> pd.DataFrame:
        """Previsioni voti/fantavoto per OGNI giornata della stagione.

        Per ogni giornata del calendario (tra `first` e `last`) genera le
        predizioni di tutti i giocatori del listone e salva il consueto file
        pred_matchday_N.xlsx; produce inoltre un file stagionale unico
        pred_season.xlsx con tutte le giornate impilate (colonna 'matchday'),
        con i parametri della distribuzione del voto per ogni giocatore-partita.
        """
        mds = [int(m) for m in sorted(self.cal_df["matchday"].unique())
               if first <= m <= last]
        if not mds:
            raise RuntimeError("Nessuna giornata nel calendario nell'intervallo richiesto")

        frames = []
        for md in mds:
            out = self.generate_matchday(md, verbose=False)
            out = out.copy()
            out.insert(0, "matchday", md)
            frames.append(out)
            self.log(f"Giornata {md}: {len(out)} giocatori previsti")

        season = pd.concat(frames, ignore_index=True)
        dest = config.OUT_DIR / "pred_season.xlsx"
        config.ensure_dirs()
        season.to_excel(dest, index=False, sheet_name="data")
        self.log(f"Salvato {dest} ({len(season)} righe, {len(mds)} giornate)")
        return season

    def generate_avg(self) -> pd.DataFrame:
        """Predizione media (avversario medio, casa e trasferta) per ogni giocatore.

        È il file usato dal listone d'asta (pred_avg_seriea.xlsx).
        """
        current_season_games = max(self.players_orig["games"])

        # portiere titolare = più presenze della sua squadra
        gk = self.players_orig[self.players_orig["r"] == "P"]
        gk_starters = set(gk.loc[gk.groupby("team")["gk_games"].idxmax()].index)

        rows = []
        for i, player in enumerate(self.players.index):
            try:
                team = self.players["team"][i]
                role = self.players["r"][player]

                acc = None
                for home in (1, 0):
                    p = self.predict(player, team, "Avg", home=home)
                    vals = [p[c] for c in self.OUT_COLUMNS[7:]]
                    acc = vals if acc is None else [a + v for a, v in zip(acc, vals)]
                acc = [v / 2 for v in acc]

                games = max(self.players_orig["games"][i], self.players_orig["gk_games"][i])
                mins = max(self.players_orig["minutes"][i], self.players_orig["gk_minutes"][i])

                if role == "P":
                    starter = int(player in gk_starters)
                    voteperc = 100 * starter
                else:
                    starter = int(games >= current_season_games * 2 / 3 and mins / max(games, 1) >= 45)
                    voteperc = int(min(1, games / max(current_season_games, 1)) * 100)

                rows.append([player, role, team, "Avg", 1, starter, voteperc] + acc)
                self.log(f"{player}: FV medio {acc[2]:.2f}")
            except Exception:
                self.log(f"{player}: dati non disponibili")

        output = pd.DataFrame(rows, columns=self.OUT_COLUMNS)
        self._write_output(output, "pred_avg_seriea.xlsx")
        return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "predict", "predict-avg",
                                            "predict-season"])
    parser.add_argument("--matchday", type=int, default=0)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=38)
    parser.add_argument("--no-load", action="store_true",
                        help="training da zero senza caricare i pesi salvati")
    parser.add_argument("--exclude", nargs="*", default=None,
                        help="cartelle stagione da escludere dal training, es. season2526 "
                             "(validazione walk-forward)")
    parser.add_argument("--save-dir", default=None,
                        help="dove salvare pesi e scaler (default data/saves)")
    parser.add_argument("--seasons", type=int, default=3,
                        help="quante stagioni concluse usare, le più recenti (0 = tutte)")
    parser.add_argument("--with-current", action="store_true",
                        help="includi anche la stagione in corso nel training "
                             "(le predizioni su di essa non saranno più fuori campione)")
    args = parser.parse_args()

    if args.command == "train":
        train(load_weights=not args.no_load, include_current=args.with_current,
              n_seasons=args.seasons, exclude=args.exclude,
              save_dir=args.save_dir)
    elif args.command == "predict":
        if not args.matchday:
            raise SystemExit("Serve --matchday N")
        VotePredictor().generate_matchday(args.matchday)
    elif args.command == "predict-avg":
        VotePredictor().generate_avg()
    elif args.command == "predict-season":
        VotePredictor().generate_season(args.first, args.last)
