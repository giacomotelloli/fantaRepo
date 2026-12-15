"""Test della matematica del filone "giocatori come titoli" (senza file di dati)."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from fantarepo.models.dixon_coles import score_matrix
from fantarepo.titoli import mercato, portafoglio, previsore, tasso


def test_psi_coincide_con_la_simulazione():
    rng = np.random.default_rng(0)
    a, b, w = 3.0, 30.0, 1.2
    theta = rng.gamma(a, 1.0 / b, 400_000)
    p_mc = np.mean(rng.poisson(theta * w) >= 1)
    assert tasso.psi(a, b, w) == pytest.approx(p_mc, abs=2e-3)


def test_stima_priori_ritrova_i_parametri():
    rng = np.random.default_rng(1)
    n = 3000
    car = pd.DataFrame({"role": rng.choice(["D", "C", "A"], n), "lq": rng.normal(0, 0.7, n),
                        "h": rng.normal(0, 0.3, n), "rigorista": (rng.uniform(size=n) < 0.1) * 1.0,
                        "nuovo": (rng.uniform(size=n) < 0.2) * 1.0}, index=np.arange(n))
    vero = tasso.Priori(ruolo={"D": np.log(0.04), "C": np.log(0.08), "A": np.log(0.14)},
                        coef={"lq": 0.3, "h": 0.3, "rigorista": 0.2, "nuovo": 0.1},
                        forma={"D": 6.0, "C": 3.0, "A": 3.0})
    a0, b0 = vero.parametri(car)
    E = rng.uniform(5, 35, n)
    S = rng.poisson(rng.gamma(a0, 1.0 / b0) * E)
    st = tasso.stima_priori(car, pd.Series(S, car.index), pd.Series(E, car.index))
    assert st.coef["lq"] == pytest.approx(0.3, abs=0.06)
    assert st.coef["h"] == pytest.approx(0.3, abs=0.12)
    assert np.exp(st.ruolo["A"]) == pytest.approx(0.14, rel=0.1)


def test_kelly_singola_coincide_con_il_risolutore():
    p, o, K = 0.2, 6.0, 10_000
    R = np.where(np.arange(K) < p * K, o - 1.0, -1.0)[:, None]
    f = portafoglio.kelly(R, np.array([1.0]), np.array(["x"]), 1.0, 1.0)
    assert f[0] == pytest.approx(portafoglio.kelly_singola(p, o), abs=1e-3)


def test_kelly_annullata_non_cambia_la_frazione():
    # proposizione 4: la probabilità di annullamento non sposta f*
    p, o, K = 0.2, 6.0, 10_000
    k = np.arange(K)
    R = np.where(k < 0.3 * K, 0.0, np.where(k < 0.3 * K + p * 0.7 * K, o - 1.0, -1.0))[:, None]
    f = portafoglio.kelly(R, np.array([1.0]), np.array(["x"]), 1.0, 1.0)
    assert f[0] == pytest.approx(portafoglio.kelly_singola(p, o), abs=2e-3)


def test_kelly_rispetta_i_tetti():
    rng = np.random.default_rng(2)
    R = np.where(rng.uniform(size=(5000, 6)) < 0.3, 4.0, -1.0)      # vantaggio 50% su tutte
    gruppi = np.array(["a", "a", "a", "b", "b", "c"])
    f = portafoglio.kelly(R, np.full(6, 0.05), gruppi, 0.08, 0.15)
    assert np.all(f <= 0.05 + 1e-6)
    assert f[:3].sum() <= 0.08 + 1e-6 and f[3:5].sum() <= 0.08 + 1e-6
    assert f.sum() <= 0.15 + 1e-6


def test_omega_ritrova_la_probabilita():
    M = score_matrix(1.6, 1.1, -0.08)
    pg = M.sum(axis=1) / M.sum()
    w = portafoglio._omega(0.25, pg)
    g = np.arange(len(pg))
    assert 1 - np.sum(pg * (1 - w) ** g) == pytest.approx(0.25, abs=1e-9)


def test_scenari_hanno_le_marginali_giuste():
    cand = pd.DataFrame({"team": ["X", "X", "Y"], "opp": ["Y", "Y", "X"], "casa": [True, True, False],
                         "mu": [1.6, 1.6, 1.1], "mu_opp": [1.1, 1.1, 1.6],
                         "p_c": [0.30, 0.15, 0.20], "p_play": [0.9, 0.7, 1.0], "o": [4.0, 8.0, 5.0]})
    R = portafoglio.scenari(cand, 60_000, np.random.default_rng(3))
    gioca = R != 0
    assert gioca.mean(axis=0) == pytest.approx([0.9, 0.7, 1.0], abs=0.01)
    vince = (R > 0).sum(axis=0) / gioca.sum(axis=0)
    assert vince == pytest.approx([0.30, 0.15, 0.20], abs=0.01)


def test_posizione_uniforme_se_il_modello_e_giusto():
    rng = np.random.default_rng(4)
    n, a0, b0 = 20_000, 3.0, 30.0
    E = rng.uniform(2, 30, n)
    S = rng.poisson(rng.gamma(a0, 1.0 / b0, n) * E)
    u = previsore._pit(S, E, a0, b0, rng.uniform(size=n))
    conteggi = np.histogram(u, bins=10, range=(0, 1))[0] / n
    assert np.all(np.abs(conteggi - 0.1) < 0.01)


def test_recupero_cresce_come_rho_alla_k():
    # proposizione 5: dopo k sconfitte la puntata è g ρ^k / (o − 1)
    o = 5.5
    rec = portafoglio.Recupero({1: 99}, budget=1e6, guadagno=1e-5)
    g, rho = rec.g, o / (o - 1)
    for k in range(6):
        s = rec.puntata(1, o)
        assert s == pytest.approx(g * rho ** k / (o - 1), rel=1e-9)
        rec.regola(1, s, o, giocato=True, segnato=False)
    s = rec.puntata(1, o)
    utile = rec.regola(1, s, o, giocato=True, segnato=True)
    assert utile - sum(g * rho ** k / (o - 1) for k in range(6)) == pytest.approx(g, rel=1e-9)


def test_combinatore_pesa_chi_sa_di_piu():
    rng = np.random.default_rng(5)
    n = 40_000
    vera = expit(rng.normal(-2.4, 0.6, n))
    y = rng.uniform(size=n) < vera
    buono = expit(logit(vera) + rng.normal(0, 0.05, n))
    scarso = expit(logit(vera) + rng.normal(0, 0.8, n))
    o_buone = 1.0 / (buono * 1.05)
    o_scarse = 1.0 / (scarso * 1.05)
    assert mercato.Combinatore().fit(scarso, o_buone, y).w < 0.2      # mercato migliore
    assert mercato.Combinatore().fit(buono, o_scarse, y).w > 0.8      # modello migliore
