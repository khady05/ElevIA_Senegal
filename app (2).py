"""ElevIA Sénégal : outil de gestion technico-économique d'UNE exploitation d'élevage.

Deux niveaux d'information sont séparés :
  1. les indicateurs de l'exploitation, calculés uniquement à partir des données saisies ;
  2. un repère régional de mortalité, estimé par un modèle d'IA (gradient boosting) appris sur
     l'EAA 2020-2021 (ANSD/DAPSA), au niveau région × espèce. Ce n'est pas une prédiction
     validée pour le troupeau de l'éleveur.
Le simulateur compare ensuite quatre décisions à partir d'une hypothèse de risque choisie par
l'utilisateur (repère régional, taux observé dans son troupeau, ou valeur libre).
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

VARIABLES = ["Espece", "Region", "taille_moy", "tx_natalite", "tx_exploitation", "tx_transhumance", "tx_achat"]
ESPECES = ["Bovins", "Ovins", "Caprins"]
# Exemple proposé à l'ouverture : exploitation fictive inspirée du profil moyen de Kolda (EAA 2022)
EXEMPLE = {"Bovins": dict(n=0, nes=0, morts=0, ventes=0, achats=0),
           "Ovins": dict(n=6, nes=2, morts=1, ventes=1, achats=0),
           "Caprins": dict(n=5, nes=2, morts=2, ventes=1, achats=0)}
PRIX = {"Bovins": 185487, "Ovins": 74500, "Caprins": 47500}   # Sow et al. (2021) ; IPAR (2023)
COULEUR = {"Vert": "#2e7d32", "Orange": "#ef6c00", "Rouge": "#c62828"}


# ------------------------------------------------------------------ calculs (sans interface)
def fcfa(x):
    return f"{x:,.0f}".replace(",", " ") + " FCFA"


def pct(x):
    return f"{x:.1f} %".replace(".", ",")


def entrainer_modele(df):
    """Modèle du mémoire : gradient boosting appris sur 2020-2021 ; seuils d'alerte sur ces années."""
    train = df[df["Annee"] <= 2021]
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["Espece", "Region"])],
                             remainder="passthrough")
    modele = Pipeline([("prep", prep), ("modele", GradientBoostingRegressor(
        n_estimators=200, max_depth=2, learning_rate=0.05, random_state=42))])
    modele.fit(train[VARIABLES], train["tx_mortalite"])
    y = train["tx_mortalite"]
    return modele, (float(y.median()), float(y.quantile(0.75)))


def niveau(taux, seuils):
    return "Rouge" if taux > seuils[1] else ("Orange" if taux > seuils[0] else "Vert")


def repere_regional(df, modele, seuils, region, espece):
    """Repère de mortalité pour la région et l'espèce : le modèle reçoit le profil moyen
    de la région dans l'EAA (dernière année publiée), jamais les chiffres de l'éleveur."""
    r = df[(df["Region"] == region) & (df["Espece"] == espece)].sort_values("Annee")
    if len(r):
        ref, portee = r.iloc[-1], "région"
    else:   # aucune donnée publiée pour cette région et cette espèce : profil national
        e = df[(df["Espece"] == espece)]
        e = e[e["Annee"] == e["Annee"].max()]
        ref = e[VARIABLES[2:]].mean()
        ref["Espece"], ref["Region"], ref["Annee"] = espece, "AUTRE", e["Annee"].iloc[0]
        ref["tx_mortalite"] = e["morts"].sum() / e["effectif"].sum() * 100
        ref["femelles"], ref["effectif"] = e["femelles"].sum(), e["effectif"].sum()
        portee = "profil national : pas de donnée publiée pour la région"
    estime = float(np.clip(modele.predict(ref[VARIABLES].to_frame().T)[0], 0, 100))
    return dict(estime=estime, niveau=niveau(estime, seuils), observe_eaa=float(ref["tx_mortalite"]),
                annee=int(ref["Annee"]), portee=portee, part_femelles=float(ref["femelles"] / ref["effectif"]))


def indicateurs(t):
    """Indicateurs d'une espèce, calculés seulement à partir des données saisies."""
    n, fem = t["n"], t["femelles"]
    final = n + t["nes"] + t["achats"] - t["morts"] - t["ventes"]
    return dict(
        mortalite=t["morts"] / n * 100 if n else None,
        natalite=t["nes"] / fem * 100 if fem else None,
        exploitation=t["ventes"] / n * 100 if n else None,
        recettes=t["ventes"] * t["prix"],
        achats_val=t["achats"] * t["prix"],
        pertes_val=t["morts"] * t["prix"],
        effectif_final=final,
        variation_cheptel=(final - n) * t["prix"],
    )


def comparer_decisions(N, P, risque, prix_urgence, cout_soin, effet):
    """Valeur espérée (FCFA) de chaque décision pour les 12 prochains mois, sur un troupeau de N
    animaux de prix P. Référence : la valeur du troupeau sans aucune perte. Tout repose sur des
    hypothèses : risque, effet supposé des soins, prix d'une vente rapide."""
    k = min(N, max(1, int(np.ceil(risque * N))))   # animaux jugés fragiles par l'éleveur
    return {
        "Garder le troupeau sans action": -risque * N * P,
        "Soigner tout le troupeau": -risque * N * P * (1 - effet) - cout_soin * N,
        f"Vendre {k} animal(aux) fragile(s)": k * (prix_urgence - P) - risque * (N - k) * P,
        f"Vendre {k} animal(aux) fragile(s) et soigner le reste":
            k * (prix_urgence - P) - risque * (N - k) * P * (1 - effet) - cout_soin * (N - k),
    }


def erreurs_saisie(t):
    msgs = []
    if t["femelles"] > t["n"]:
        msgs.append("le nombre de femelles dépasse le nombre d'animaux")
    if t["morts"] + t["ventes"] > t["n"] + t["nes"] + t["achats"]:
        msgs.append("les sorties (morts + ventes) dépassent les animaux disponibles")
    return msgs


# ------------------------------------------------------------------ interface
@st.cache_data
def charger():
    return pd.read_csv("data/panel.csv")


@st.cache_resource
def modele_en_cache(_df):
    return entrainer_modele(_df)


def main():
    st.set_page_config(page_title="ElevIA Sénégal", page_icon="🐐", layout="centered")
    df = charger()
    modele, seuils = modele_en_cache(df)

    st.title("🐐 ElevIA Sénégal")
    st.write("Suivi technico-économique de **votre exploitation** et simulation de décisions. "
             "Les calculs portent sur les chiffres que vous saisissez ; le risque de l'IA est un "
             "repère régional, signalé comme tel.")

    onglets = st.tabs(["1. Mon exploitation", "2. Mes indicateurs", "3. Repère IA régional", "4. Simuler une décision"])

    # ---------------------------------------------------------- 1. saisie
    with onglets[0]:
        region = st.selectbox("Région", sorted(df["Region"].unique()), index=sorted(df["Region"].unique()).index("KOLDA"))
        st.caption("Chiffres des 12 derniers mois. Mettez 0 pour une espèce que vous n'élevez pas.")
        troupeau = []
        for esp in ESPECES:
            rep = repere_regional(df, modele, seuils, region, esp)
            with st.expander(esp, expanded=(esp != "Bovins")):
                c1, c2, c3 = st.columns(3)
                ex = EXEMPLE[esp]
                n = c1.number_input("Animaux au début", 0, 5000, ex["n"], key=f"n{esp}")
                fem = c2.number_input("dont femelles", 0, 5000, int(round(n * rep["part_femelles"])),
                                      key=f"f{esp}{n}", help="Proposé d'après la part de femelles de la "
                                      "région (EAA) : corrigez avec votre chiffre.")
                prix = c3.number_input("Prix d'un animal (FCFA)", 0, 2000000, PRIX[esp], 500, key=f"p{esp}")
                c1, c2, c3, c4 = st.columns(4)
                nes = c1.number_input("Naissances", 0, 5000, ex["nes"], key=f"b{esp}")
                morts = c2.number_input("Morts", 0, 5000, ex["morts"], key=f"m{esp}")
                ventes = c3.number_input("Ventes", 0, 5000, ex["ventes"], key=f"v{esp}")
                achats = c4.number_input("Achats", 0, 5000, ex["achats"], key=f"a{esp}")
            if n > 0:
                t = dict(esp=esp, n=n, femelles=fem, prix=prix, nes=nes, morts=morts, ventes=ventes,
                         achats=achats, rep=rep)
                for m in erreurs_saisie(t):
                    st.error(f"{esp} : {m}. Vérifiez la saisie.")
                troupeau.append(t)
        st.subheader("Charges de l'année (FCFA)")
        c1, c2, c3, c4 = st.columns(4)
        charges = (c1.number_input("Aliment", 0, 10**8, 30000, 1000)
                   + c2.number_input("Soins", 0, 10**8, 10000, 1000)
                   + c3.number_input("Main-d'œuvre", 0, 10**8, 15000, 1000)
                   + c4.number_input("Autres", 0, 10**8, 5000, 1000))

    if not troupeau:
        st.info("Indiquez au moins une espèce avec des animaux dans l'onglet « Mon exploitation ».")
        st.stop()
    ind = {t["esp"]: indicateurs(t) for t in troupeau}

    # ---------------------------------------------------------- 2. indicateurs de l'exploitation
    with onglets[1]:
        st.caption("Calculés uniquement avec vos chiffres.")
        st.dataframe(pd.DataFrame({
            t["esp"]: {"Mortalité": pct(ind[t["esp"]]["mortalite"]),
                       "Natalité": pct(ind[t["esp"]]["natalite"]) if ind[t["esp"]]["natalite"] is not None else "–",
                       "Exploitation (ventes)": pct(ind[t["esp"]]["exploitation"]),
                       "Effectif en fin de période": f"{ind[t['esp']]['effectif_final']}",
                       "Recettes des ventes": fcfa(ind[t["esp"]]["recettes"]),
                       "Valeur des animaux morts": fcfa(ind[t["esp"]]["pertes_val"])}
            for t in troupeau}), use_container_width=True)
        recettes = sum(i["recettes"] for i in ind.values())
        marge = recettes - charges
        c1, c2, c3 = st.columns(3)
        c1.metric("Recettes des ventes", fcfa(recettes))
        c2.metric("Charges", fcfa(charges))
        c3.metric("Marge brute simplifiée", fcfa(marge),
                  pct(marge / recettes * 100) + " des recettes" if recettes else None, delta_color="off")
        st.metric("Variation de la valeur du troupeau (naissances, achats, morts, ventes)",
                  fcfa(sum(i["variation_cheptel"] for i in ind.values())))
        st.caption("La marge brute simplifiée = recettes des ventes − charges. Les naissances ne sont pas "
                   "des recettes : elles augmentent la valeur du troupeau, comptée à part. Les achats "
                   "d'animaux sont un investissement dans le troupeau. La valeur des animaux morts est une "
                   "estimation au prix saisi, pas une dépense.")

    # ---------------------------------------------------------- 3. repère IA régional
    with onglets[2]:
        st.caption("Le modèle a appris sur des moyennes région × espèce de l'EAA 2020-2021. Il donne un "
                   "repère pour votre région, pas une prédiction validée pour votre troupeau.")
        for t in troupeau:
            rep, obs = t["rep"], ind[t["esp"]]["mortalite"]
            st.markdown(
                f"<div style='border-left:8px solid {COULEUR[rep['niveau']]};padding:6px 12px;margin:6px 0'>"
                f"<b>{t['esp']}</b> ({rep['portee']}) : repère de mortalité <b>{pct(rep['estime'])}</b>, "
                f"niveau {rep['niveau'].lower()}<br>"
                f"Mortalité publiée par l'EAA {rep['annee']} : {pct(rep['observe_eaa'])} · "
                f"Mortalité de votre troupeau : {pct(obs)}</div>", unsafe_allow_html=True)
        st.caption(f"Niveaux : vert ≤ {pct(seuils[0])} (médiane 2020-2021), rouge > {pct(seuils[1])} "
                   "(3e quartile). Ce sont des seuils statistiques, pas des normes vétérinaires.")

    # ---------------------------------------------------------- 4. simulation
    with onglets[3]:
        st.caption("Comparaison de quatre décisions pour les 12 prochains mois. Les résultats dépendent des "
                   "hypothèses ci-dessous ; ce n'est pas un avis vétérinaire.")
        urgence = st.slider("Prix d'un animal fragile vendu rapidement (% du prix normal)", 50, 100, 85)
        cout_soin = st.number_input("Coût des soins par animal (FCFA)", 0, 100000, 1500, 100)
        effet = st.slider("Part des morts évitées par les soins (hypothèse, %)", 5, 60, 20)
        for t in troupeau:
            i, rep = ind[t["esp"]], t["rep"]
            N = max(i["effectif_final"], 0)
            if N == 0:
                continue
            st.subheader(f"{t['esp']} : {N} animaux")
            choix = st.radio("Risque utilisé", ["Repère IA régional", "Mortalité de mon troupeau", "Autre valeur"],
                             horizontal=True, key=f"r{t['esp']}")
            if choix == "Repère IA régional":
                risque = rep["estime"]
            elif choix == "Mortalité de mon troupeau":
                risque = i["mortalite"]
            else:
                risque = st.number_input("Risque (%)", 0.0, 100.0, round(rep["estime"], 1), 0.5, key=f"x{t['esp']}")
            options = comparer_decisions(N, t["prix"], risque / 100, t["prix"] * urgence / 100,
                                         cout_soin, effet / 100)
            base = options["Garder le troupeau sans action"]
            tableau = pd.DataFrame({"Valeur espérée": {k: fcfa(v) for k, v in options.items()},
                                    "Écart avec « garder »": {k: fcfa(v - base) for k, v in options.items()}})
            st.dataframe(tableau, use_container_width=True)
            meilleure = max(options, key=options.get)
            st.success(f"Avec un risque de {pct(risque)}, l'option la plus favorable est : "
                       f"**{meilleure.lower()}** ({fcfa(options[meilleure] - base)} de plus que garder).")
        st.caption("La décision finale appartient à l'éleveur. Pour toute question de santé animale, "
                   "consultez un vétérinaire ou l'agent d'élevage.")


if __name__ == "__main__":
    main()
