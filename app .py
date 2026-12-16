"""ElevIA Sénégal : l'éleveur saisit ses données, calcule sa rentabilité et reçoit une aide à la décision.

Application du mémoire de Master 2 MIAGE.
L'IA (gradient boosting appris sur l'EAA 2020-2021 de l'ANSD/DAPSA, testé sur 2022) estime le risque
de mortalité du troupeau ; l'application le traduit en FCFA et compare les décisions possibles.
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="ElevIA Sénégal", page_icon="🐐", layout="wide")

VARIABLES = ["Espece", "Region", "taille_moy", "tx_natalite",
             "tx_exploitation", "tx_transhumance", "tx_achat"]
CIBLE = "tx_mortalite"
ESPECES = ["Caprins", "Ovins", "Bovins"]
# Prix moyens par tête (FCFA) : Sow et al. (2021) pour les bovins, IPAR (2023) pour les petits ruminants
PRIX = {"Bovins": round(np.mean([159853, 199673, 196936])), "Caprins": 47500, "Ovins": 74500}
COULEUR_NIVEAU = {"Vert": "#2e7d32", "Orange": "#ef6c00", "Rouge": "#c62828"}


# ------------------------------------------------------------------ outils
def fcfa(x):
    return f"{x:,.0f}".replace(",", " ") + " FCFA"


def pct(x):
    return f"{x:.1f}".replace(".", ",") + " %"


def carte(titre, valeur, note="", couleur="#1f2d3d"):
    st.markdown(
        f"<div style='border:1px solid #e3e8ee;border-radius:12px;padding:12px 16px;margin-bottom:8px'>"
        f"<div style='color:#5b6b7c;font-size:.78rem;text-transform:uppercase'>{titre}</div>"
        f"<div style='font-size:1.5rem;font-weight:700;color:{couleur};margin-top:2px'>{valeur}</div>"
        f"<div style='color:#7b8a9a;font-size:.8rem'>{note}</div></div>",
        unsafe_allow_html=True)


@st.cache_data
def charger():
    df = pd.read_csv("data/panel.csv")
    df["Annee"] = df["Annee"].astype(int)
    return df


@st.cache_resource
def entrainer(df):
    """Apprentissage sur 2020-2021, évaluation sur 2022 (année jamais vue)."""
    def pipe(m):
        prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["Espece", "Region"])],
                                 remainder="passthrough")
        return Pipeline([("prep", prep), ("modele", m)])
    train, test = df[df["Annee"] <= 2021], df[df["Annee"] == 2022]
    X_train, y_train, X_test, y_test = train[VARIABLES], train[CIBLE], test[VARIABLES], test[CIBLE]
    gb = pipe(GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
                                        random_state=42)).fit(X_train, y_train)
    lr = pipe(LinearRegression()).fit(X_train, y_train)
    ref = np.full(len(y_test), y_train.mean())
    perf = pd.DataFrame([
        ["Référence (moyenne)", mean_absolute_error(y_test, ref), r2_score(y_test, ref)],
        ["Régression linéaire", mean_absolute_error(y_test, lr.predict(X_test)), r2_score(y_test, lr.predict(X_test))],
        ["Gradient boosting (retenu)", mean_absolute_error(y_test, gb.predict(X_test)), r2_score(y_test, gb.predict(X_test))],
    ], columns=["Modèle", "Erreur moyenne (points)", "R²"])
    return gb, perf, (float(y_train.median()), float(y_train.quantile(0.75)))


def niveau(r, seuils):
    return "Rouge" if r > seuils[1] else ("Orange" if r > seuils[0] else "Vert")


def profil(df, region, espece):
    """Profil d'un ménage éleveur moyen de la région (EAA), pour pré-remplir la saisie."""
    rows = df[(df["Region"] == region) & (df["Espece"] == espece)].sort_values("Annee")
    if len(rows) == 0:
        rows = df[df["Espece"] == espece].sort_values("Annee")
    r = rows.iloc[-1]
    n = max(1, int(round(r["taille_moy"])))
    f = min(n, int(round(n * r["femelles"] / r["effectif"])))
    return {"Espèce": espece, "Animaux": n, "Femelles": f,
            "Naissances": int(round(f * r["tx_natalite"] / 100)),
            "Ventes": int(round(n * r["tx_exploitation"] / 100)),
            "Achats": int(round(n * r["tx_achat"] / 100)),
            "Transhumance": min(n, int(round(n * r["tx_transhumance"] / 100))),
            "Prix normal (FCFA)": PRIX[espece]}


def options(N, P, r, prix_risque, cout_tete, effet):
    """Résultat de l'espèce (avant charges communes) selon 4 décisions, en FCFA.
    Le flux normal (ventes, achats, naissances) est identique dans les 4 cas : on compare l'effet
    de chaque décision sur les pertes par mortalité, les recettes et les dépenses."""
    k = min(N, max(1, int(np.ceil(r * N))))
    return {
        "Garder le troupeau sans changement": -r * N * P,
        "Investir dans la santé du troupeau": -r * N * P * (1 - effet) - cout_tete * N,
        f"Vendre maintenant {k} animal(aux) à risque": k * (prix_risque - P) - r * (N - k) * P,
        f"Vendre {k} animal(aux) à risque et investir sur le reste":
            k * (prix_risque - P) - r * (N - k) * P * (1 - effet) - cout_tete * (N - k),
    }


df = charger()
modele, perf, seuils = entrainer(df)

st.sidebar.title("ElevIA Sénégal")
st.sidebar.caption("Rentabilité et aide à la décision pour l'éleveur")
page = st.sidebar.radio("Navigation", ["🏠 Mon exploitation", "ℹ️ Comment ça marche"])
st.sidebar.markdown("---")
st.sidebar.caption("Mémoire de Master 2 MIAGE. Modèle appris sur l'EAA (ANSD/DAPSA).")

# ================================================================== MON EXPLOITATION
if page.endswith("Mon exploitation"):
    st.title("Mon exploitation")
    st.caption("Saisissez vos données : l'application calcule votre rentabilité, estime votre risque "
               "de mortalité avec l'IA et vous aide à choisir la meilleure décision.")

    # ---------------------------------------------------------- 1. Saisie
    st.header("1. Mon troupeau")
    region = st.selectbox("Ma région", sorted(df["Region"].unique()), index=6)
    st.caption("Une ligne par espèce. Les chiffres proposés sont ceux d'un éleveur moyen de votre "
               "région (EAA) : remplacez-les par les vôtres. Flux = sur les 12 prochains mois.")
    depart = pd.DataFrame([profil(df, region, e) for e in ["Caprins", "Ovins"]])
    troupeau = st.data_editor(
        depart, num_rows="dynamic", hide_index=True, use_container_width=True, key="t_" + region,
        column_config={
            "Espèce": st.column_config.SelectboxColumn("Espèce", options=ESPECES, required=True),
            "Animaux": st.column_config.NumberColumn("Animaux", min_value=1, step=1, required=True),
            "Femelles": st.column_config.NumberColumn("Dont femelles", min_value=0, step=1),
            "Naissances": st.column_config.NumberColumn("Naissances prévues", min_value=0, step=1),
            "Ventes": st.column_config.NumberColumn("Ventes prévues", min_value=0, step=1),
            "Achats": st.column_config.NumberColumn("Achats prévus", min_value=0, step=1),
            "Transhumance": st.column_config.NumberColumn("En transhumance", min_value=0, step=1),
            "Prix normal (FCFA)": st.column_config.NumberColumn("Prix normal (FCFA/tête)", min_value=0, step=500),
        })
    troupeau = troupeau.dropna(subset=["Espèce", "Animaux"]).copy()
    for c in ["Animaux", "Femelles", "Naissances", "Ventes", "Achats", "Transhumance", "Prix normal (FCFA)"]:
        troupeau[c] = pd.to_numeric(troupeau[c], errors="coerce").fillna(0)
    troupeau = troupeau[troupeau["Animaux"] > 0].groupby("Espèce", as_index=False).sum()
    if troupeau.empty:
        st.info("Ajoutez au moins une espèce pour lancer le calcul.")
        st.stop()
    if (troupeau["Femelles"] > troupeau["Animaux"]).any() or (troupeau["Transhumance"] > troupeau["Animaux"]).any():
        st.error("Le nombre de femelles ou d'animaux en transhumance dépasse le nombre d'animaux.")
        st.stop()

    st.header("2. Mes charges annuelles (FCFA)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ch_alim = st.number_input("Alimentation", 0, 100000000, 40000, 5000)
    with c2:
        ch_sante = st.number_input("Soins vétérinaires", 0, 100000000, 10000, 1000)
    with c3:
        ch_mo = st.number_input("Main d'œuvre (berger)", 0, 100000000, 0, 5000)
    with c4:
        ch_autres = st.number_input("Eau, transport, autres", 0, 100000000, 10000, 1000)
    charges = ch_alim + ch_sante + ch_mo + ch_autres

    # ---------------------------------------------------------- 2. Rentabilité
    t = troupeau.copy()
    t["Produit (FCFA)"] = (t["Ventes"] - t["Achats"] + t["Naissances"]) * t["Prix normal (FCFA)"]
    t["Valeur du troupeau (FCFA)"] = t["Animaux"] * t["Prix normal (FCFA)"]
    produit = t["Produit (FCFA)"].sum()
    marge = produit - charges
    tetes_produites = (t["Ventes"] - t["Achats"] + t["Naissances"]).sum()

    st.header("3. Ma rentabilité prévue")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        carte("Produit brut", fcfa(produit), "ventes − achats + naissances, au prix normal")
    with c2:
        carte("Charges", fcfa(charges), "total de vos charges annuelles")
    with c3:
        carte("Marge brute (sans risque)", fcfa(marge), "produit − charges",
              "#2e7d32" if marge >= 0 else "#c62828")
    with c4:
        carte("Taux de marge", pct(marge / produit * 100) if produit > 0 else "—",
              f"produit / charges = {produit / charges:.2f}".replace(".", ",") if charges > 0 else "")
    if tetes_produites > 0:
        st.caption(f"Coût de revient : {fcfa(charges / tetes_produites)} par animal produit "
                   f"({tetes_produites:.0f} animaux produits sur l'année).")

    # ---------------------------------------------------------- 3. Risque IA
    entree = pd.DataFrame({
        "Espece": t["Espèce"], "Region": region, "taille_moy": t["Animaux"],
        "tx_natalite": np.where(t["Femelles"] > 0, t["Naissances"] / t["Femelles"].replace(0, 1) * 100, 0.0),
        "tx_exploitation": t["Ventes"] / t["Animaux"] * 100,
        "tx_transhumance": t["Transhumance"] / t["Animaux"] * 100,
        "tx_achat": t["Achats"] / t["Animaux"] * 100})
    t["Risque (%)"] = np.clip(modele.predict(entree), 0, 100)
    t["Niveau"] = [niveau(r, seuils) for r in t["Risque (%)"]]
    t["Morts attendus"] = t["Risque (%)"] / 100 * t["Animaux"]
    t["Perte attendue (FCFA)"] = t["Morts attendus"] * t["Prix normal (FCFA)"]
    perte = t["Perte attendue (FCFA)"].sum()
    marge_realiste = marge - perte

    st.header("4. Mon risque, estimé par l'IA")
    cols = st.columns(len(t))
    for col, (_, r) in zip(cols, t.iterrows()):
        with col:
            carte(f"{r['Espèce']} : risque de mortalité", pct(r["Risque (%)"]),
                  f"niveau {r['Niveau'].lower()} · {r['Morts attendus']:.1f} morts attendus · "
                  f"{fcfa(r['Perte attendue (FCFA)'])}".replace(".", ","), COULEUR_NIVEAU[r["Niveau"]])
    c1, c2, c3 = st.columns(3)
    with c1:
        carte("Marge sans l'IA", fcfa(marge), "le risque de mortalité est ignoré")
    with c2:
        carte("Perte attendue", fcfa(perte), "risque × animaux × prix", "#c62828")
    with c3:
        carte("Marge réaliste", fcfa(marge_realiste), "ce que vous gagnerez vraiment si rien ne change",
              "#2e7d32" if marge_realiste >= 0 else "#c62828")
    st.subheader("Mon troupeau dans 12 mois (prévision)")
    t["Animaux dans 12 mois"] = (t["Animaux"] + t["Naissances"] + t["Achats"] - t["Ventes"]
                                 - t["Morts attendus"]).clip(lower=0)
    prev = t[["Espèce", "Animaux", "Naissances", "Achats", "Ventes", "Morts attendus", "Animaux dans 12 mois"]].copy()
    prev["Valeur dans 12 mois (FCFA)"] = t["Animaux dans 12 mois"] * t["Prix normal (FCFA)"]
    st.dataframe(prev.style.format({"Morts attendus": "{:.1f}", "Animaux dans 12 mois": "{:.1f}",
                                    "Valeur dans 12 mois (FCFA)": "{:,.0f}"}),
                 hide_index=True, use_container_width=True)
    hors = t[(t["Animaux"] < df["taille_moy"].min()) | (t["Animaux"] > df["taille_moy"].max())]
    if len(hors):
        st.warning(f"Le modèle a appris sur des troupeaux de {df['taille_moy'].min():.0f} à "
                   f"{df['taille_moy'].max():.0f} animaux : l'estimation est moins fiable pour "
                   f"{', '.join(hors['Espèce'])}.")

    # ---------------------------------------------------------- 4. Décision
    st.header("5. Ma décision")
    c1, c2, c3 = st.columns(3)
    with c1:
        decote = st.slider("Prix d'un animal à risque vendu maintenant (% du prix normal)", 50, 100, 85)
    with c2:
        cout_tete = st.number_input("Coût d'un investissement santé par animal (FCFA)", 0, 100000, 1500, 100)
    with c3:
        effet = st.slider("Part des morts évitées grâce à l'investissement (%)", 5, 60, 20)

    lignes, gain_total = [], 0.0
    for _, r in t.iterrows():
        res = options(int(r["Animaux"]), r["Prix normal (FCFA)"], r["Risque (%)"] / 100,
                      r["Prix normal (FCFA)"] * decote / 100, cout_tete, effet / 100)
        best = max(res, key=res.get)
        gain = res[best] - res["Garder le troupeau sans changement"]
        gain_total += gain
        for nom, v in res.items():
            lignes.append({"Espèce": r["Espèce"], "Décision": nom,
                           "Gain par rapport à « garder » (FCFA)": v - res["Garder le troupeau sans changement"],
                           "Conseillée": "✅" if nom == best else ""})
    comp = pd.DataFrame(lignes)
    st.dataframe(comp.style.format({"Gain par rapport à « garder » (FCFA)": "{:+,.0f}"}),
                 hide_index=True, use_container_width=True)
    conseil = comp[comp["Conseillée"] == "✅"]
    marge_finale = marge_realiste + gain_total

    c1, c2 = st.columns(2)
    with c1:
        carte("Marge après décision", fcfa(marge_finale),
              f"soit {fcfa(gain_total)} de plus que si rien ne change",
              "#2e7d32" if marge_finale >= 0 else "#c62828")
    with c2:
        carte("Taux de marge après décision", pct(marge_finale / produit * 100) if produit > 0 else "—",
              f"contre {pct(marge_realiste / produit * 100)} sans décision" if produit > 0 else "")

    phrases = [f"{d['Espèce']} : {d['Décision'].lower()}" for _, d in conseil.iterrows()]
    st.markdown(
        "<div style='border:2px solid #1b5e43;border-radius:12px;padding:14px 18px;margin:8px 0'>"
        "<b style='color:#1b5e43;font-size:1.2rem'>Décision conseillée</b><br>"
        + "<br>".join(phrases) + "</div>", unsafe_allow_html=True)

    risques = ", ".join(f"{r['Espèce'].lower()} {pct(r['Risque (%)'])}" for _, r in t.iterrows())
    message = (f"ElevIA - Exploitation à {region.title()}. Marge prévue sans tenir compte du risque : "
               f"{fcfa(marge)}. Risque de mortalité estimé par l'IA : {risques}, soit une perte "
               f"attendue de {fcfa(perte)} ; marge réaliste : {fcfa(marge_realiste)}. "
               f"DÉCISION CONSEILLÉE : {' ; '.join(phrases)}. Marge après décision : {fcfa(marge_finale)}. "
               f"Conseil indicatif : la décision finale vous appartient.")
    st.subheader("Mon message")
    st.caption("Icône de copie en haut à droite du cadre : à garder ou à envoyer par SMS ou WhatsApp.")
    try:
        st.code(message, language=None, wrap_lines=True)
    except TypeError:  # anciennes versions de Streamlit
        st.code(message, language=None)

    with st.expander("Comment les calculs sont faits"):
        st.markdown(f"""
- **Produit brut** = (ventes − achats + naissances) × prix normal. **Marge brute** = produit − charges.
- **Risque** : estimé par le modèle d'IA à partir de la région, de l'espèce, de la taille du troupeau et
  des taux de naissance, de vente, d'achat et de transhumance.
- **Perte attendue** = risque × nombre d'animaux × prix normal. **Marge réaliste** = marge brute − perte attendue.
- **Vendre maintenant** : les animaux les plus à risque (environ le nombre de morts attendus) sont vendus à
  {decote} % du prix normal ; ils ne risquent plus de mourir, mais on perd la décote.
- **Investir** : le coût est payé pour chaque animal gardé ; une part des morts ({effet} %) est évitée.
- La décision conseillée est celle qui donne la **meilleure marge**.
""")

# ================================================================== COMMENT ÇA MARCHE
else:
    st.title("Comment ça marche")
    st.markdown("""
**Le principe.** L'éleveur saisit son troupeau, ses prix et ses charges. L'application calcule sa
rentabilité ; l'intelligence artificielle estime son risque de mortalité ; l'application traduit ce
risque en FCFA et compare quatre décisions : garder, investir dans la santé du troupeau, vendre les
animaux à risque, ou vendre et investir. La décision conseillée est celle qui donne la meilleure marge.

**Le modèle d'IA.** Gradient boosting (scikit-learn), appris sur l'Enquête agricole annuelle de
l'ANSD/DAPSA (2020-2021, 14 régions, bovins, ovins et caprins) et testé sur 2022, une année qu'il
n'avait jamais vue.
""")
    st.subheader("Qualité du modèle sur 2022")
    st.dataframe(perf.style.format({"Erreur moyenne (points)": "{:.2f}", "R²": "{:.2f}"}),
                 hide_index=True, use_container_width=True)
    st.markdown(f"Niveaux de risque : vert jusqu'à {pct(seuils[0])}, orange jusqu'à {pct(seuils[1])}, "
                f"rouge au-dessus (médiane et 3e quartile des taux 2020-2021).")
    st.subheader("Limites")
    st.markdown("""
- Le modèle a appris sur des **moyennes régionales** de ménages éleveurs : pour une exploitation,
  le risque est un **ordre de grandeur**.
- Il **classe bien le risque** mais ne prévoit pas le niveau exact d'une année (climat, épidémies).
- La part des morts évitées par un investissement et la décote d'un animal vendu en urgence sont des
  **hypothèses** que l'éleveur peut modifier.
- Le conseil est **indicatif** : il ne tient pas compte de la croissance des animaux ni des besoins
  d'argent du ménage. **La décision finale appartient à l'éleveur.**

**Sources.** ANSD/DAPSA, EAA 2020-2022 (tableau T2.3). Prix : Sow et al. (2021) ; IPAR (2023).
""")
