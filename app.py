"""ElevIA Sénégal : outil d'aide à la décision sur le risque de mortalité des ruminants.

Application du mémoire de Master 2 MIAGE.
Données : ANSD/DAPSA, Enquête agricole annuelle 2020-2022 (tableau T2.3).
Modèle : gradient boosting appris sur 2020-2021 et testé sur 2022.
"""
import altair as alt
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
# Prix par tête (FCFA) : Sow et al. (2021) pour les bovins, IPAR (2023) pour les petits ruminants
PRIX = {"Bovins": round(np.mean([159853, 199673, 196936])), "Caprins": 47500, "Ovins": 74500}
COULEURS = {"Bovins": "#4472C4", "Caprins": "#ED7D31", "Ovins": "#A5A5A5"}
NIVEAUX = {"Vert": "#2e7d32", "Orange": "#ef6c00", "Rouge": "#c62828"}


def fcfa(x):
    return f"{x:,.0f}".replace(",", " ") + " FCFA"


def milliards(x):
    return f"{x / 1e9:.1f}".replace(".", ",") + " Mds FCFA"


@st.cache_data
def charger():
    df = pd.read_csv("data/panel.csv")
    df["Annee"] = df["Annee"].astype(int)
    return df


def creer_modele(m):
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["Espece", "Region"])],
        remainder="passthrough")
    return Pipeline([("prep", prep), ("modele", m)])


@st.cache_resource
def entrainer(df):
    train, test = df[df["Annee"] <= 2021], df[df["Annee"] == 2022]
    X_train, y_train = train[VARIABLES], train[CIBLE]
    X_test, y_test = test[VARIABLES], test[CIBLE]
    gb = creer_modele(GradientBoostingRegressor(
        n_estimators=200, max_depth=2, learning_rate=0.05, random_state=42)).fit(X_train, y_train)
    lr = creer_modele(LinearRegression()).fit(X_train, y_train)
    ref = np.full(len(y_test), y_train.mean())
    perf = pd.DataFrame([
        ["Référence (moyenne)", mean_absolute_error(y_test, ref), r2_score(y_test, ref)],
        ["Régression linéaire", mean_absolute_error(y_test, lr.predict(X_test)), r2_score(y_test, lr.predict(X_test))],
        ["Gradient boosting", mean_absolute_error(y_test, gb.predict(X_test)), r2_score(y_test, gb.predict(X_test))],
    ], columns=["Modèle", "Erreur moyenne (points)", "R²"])
    seuils = (float(y_train.median()), float(y_train.quantile(0.75)))
    return gb, perf, seuils


def niveau(taux, seuils):
    if taux > seuils[1]:
        return "Rouge"
    if taux > seuils[0]:
        return "Orange"
    return "Vert"


def taux_national(df):
    g = df.groupby(["Annee", "Espece"])[["morts", "effectif"]].sum().reset_index()
    g["Taux de mortalité (%)"] = g["morts"] / g["effectif"] * 100
    return g


def carte(titre, valeur, note=""):
    st.markdown(
        f"<div style='border:1px solid #e3e8ee;border-radius:12px;padding:14px 16px;'>"
        f"<div style='color:#5b6b7c;font-size:.8rem;text-transform:uppercase'>{titre}</div>"
        f"<div style='font-size:1.7rem;font-weight:700;margin-top:4px'>{valeur}</div>"
        f"<div style='color:#7b8a9a;font-size:.8rem'>{note}</div></div>",
        unsafe_allow_html=True)


def scenarios(N, P, r, ventes, achats, naissances, charges, prix_propose, cout_tete, effet):
    """Marge prévisionnelle sur 12 mois (FCFA) selon 4 décisions.
    Marge = ventes - achats + naissances (valorisées au prix P) - charges - pertes par mortalité.
    r : risque de mortalité estimé par l'IA (fraction)."""
    base = (ventes - achats + naissances) * P - charges
    k = max(1, int(np.ceil(r * N)))
    k = min(k, N)
    res = {
        "Garder le troupeau sans changement": base - r * N * P,
        "Investir dans la santé du troupeau": base - r * N * P * (1 - effet) - cout_tete * N,
        f"Vendre maintenant {k} animal(aux) à risque": base + k * (prix_propose - P) - r * (N - k) * P,
        f"Vendre {k} animal(aux) et investir sur le reste": base + k * (prix_propose - P)
            - r * (N - k) * P * (1 - effet) - cout_tete * (N - k),
    }
    sans_ia = base  # sans estimation du risque, l'éleveur prévoit sa marge sans pertes
    return res, k, sans_ia


def message_decision(espece, region, N, risque, niv, meilleure, marge_best, marge_rien, sans_ia):
    pct = f"{risque:.1f}".replace(".", ",")
    return (f"ElevIA - {espece}, {region}, {N} animaux. Risque de mortalité estimé par l'IA : {pct} % "
            f"(niveau {niv.upper()}). Sans tenir compte de ce risque, la marge prévue serait de "
            f"{fcfa(sans_ia)}. Avec le risque, elle tombe à {fcfa(marge_rien)} si on garde sans changement. "
            f"DÉCISION CONSEILLÉE : {meilleure.upper()}. Marge prévisionnelle : {fcfa(marge_best)}, "
            f"soit {fcfa(marge_best - marge_rien)} de plus que sans décision. "
            f"Conseil indicatif, calculé à partir de moyennes régionales.")


df = charger()
modele, perf, seuils = entrainer(df)

st.sidebar.title("ElevIA Sénégal")
st.sidebar.caption("Gestion intelligente et prédictive des élevages de ruminants")
page = st.sidebar.radio("Navigation", [
    "📊 Performance technico-économique", "💰 Décision économique", "🤖 Apport de l'IA", "ℹ️ À propos"])
st.sidebar.markdown("---")
st.sidebar.caption("Mémoire de Master 2 MIAGE. Données : ANSD/DAPSA, EAA 2020-2022.")

# ---------------------------------------------------------------- Tableau de bord
if page.endswith("Performance technico-économique"):
    st.title("Performance technico-économique")
    st.caption("Performance technique et coût de la mortalité des bovins, ovins et caprins.")
    annee = st.selectbox("Année", [2022, 2021, 2020], index=0)
    d = df[df["Annee"] == annee].copy()
    d["prix"] = d["Espece"].map(PRIX)
    cout = (d["morts"] * d["prix"]).sum()
    taux = d["morts"].sum() / d["effectif"].sum() * 100
    d["niveau"] = [niveau(t, seuils) for t in d[CIBLE]]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        carte("Mortalité", f"{taux:.1f} %".replace(".", ","), "toutes espèces publiées")
    with c2:
        carte("Animaux morts", f"{d['morts'].sum():,.0f}".replace(",", " "), "12 derniers mois")
    with c3:
        carte("Coût estimé", milliards(cout), "au prix d'un adulte (maximum)")
    with c4:
        carte("Cas à risque élevé", f"{(d['niveau'] == 'Rouge').sum()} / {len(d)}", "région × espèce")

    st.subheader("Performance économique des producteurs (EAA 2021)")
    eco = pd.DataFrame({"Type de producteur": ["Petits producteurs", "Moyens ou gros"],
                        "Produit (Mds FCFA)": [54.3, 157.9], "Coûts (Mds FCFA)": [41.1, 47.4],
                        "Marge (Mds FCFA)": [13.2, 110.5], "Taux de marge (%)": [24.3, 70.0]})
    c1, c2 = st.columns([3, 2])
    with c1:
        st.dataframe(eco.style.format({c: "{:.1f}" for c in eco.columns[1:]}), hide_index=True,
                     use_container_width=True)
    with c2:
        cout22 = (df[df["Annee"] == 2022]["morts"] * df[df["Annee"] == 2022]["Espece"].map(PRIX)).sum()
        carte("Coût mortalité 2022 / marge des petits producteurs 2021",
              f"× {cout22 / 13.2e9:.1f}".replace(".", ","),
              "la mortalité coûte plus de 5 fois leur marge annuelle")
    st.caption("Source : ANSD/DAPSA, EAA 2021, coûts et revenus de l'élevage ; calculs de l'auteure.")

    st.subheader("Taux de mortalité par espèce et par année")
    tn = taux_national(df)
    g1 = alt.Chart(tn).mark_bar().encode(
        x=alt.X("Annee:N", title=None),
        xOffset="Espece:N",
        y=alt.Y("Taux de mortalité (%):Q"),
        color=alt.Color("Espece:N", scale=alt.Scale(domain=list(COULEURS), range=list(COULEURS.values())),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Annee", "Espece", alt.Tooltip("Taux de mortalité (%):Q", format=".1f")])
    st.altair_chart(g1, use_container_width=True)

    col_g, col_d = st.columns(2)
    with col_g:
        st.subheader(f"Mortalité par région, {annee}")
        esp = st.selectbox("Espèce", ["Caprins", "Ovins", "Bovins"])
        dr = d[d["Espece"] == esp][["Region", CIBLE]].sort_values(CIBLE, ascending=False)
        g2 = alt.Chart(dr).mark_bar(color=COULEURS[esp]).encode(
            x=alt.X(f"{CIBLE}:Q", title="Taux de mortalité (%)"),
            y=alt.Y("Region:N", sort="-x", title=None),
            tooltip=["Region", alt.Tooltip(f"{CIBLE}:Q", format=".1f")])
        st.altair_chart(g2, use_container_width=True)
    with col_d:
        st.subheader(f"Coût de la mortalité par région, {annee}")
        d["cout_M"] = d["morts"] * d["prix"] / 1e6
        cr = d.groupby("Region", as_index=False)["cout_M"].sum()
        g3 = alt.Chart(cr).mark_bar(color="#5B7B9A").encode(
            x=alt.X("cout_M:Q", title="Millions FCFA"),
            y=alt.Y("Region:N", sort="-x", title=None),
            tooltip=["Region", alt.Tooltip("cout_M:Q", format=",.0f", title="Millions FCFA")])
        st.altair_chart(g3, use_container_width=True)
    st.caption("Source : ANSD/DAPSA, EAA (T2.3). Les régions et espèces dont les morts ne sont pas "
               "publiés n'apparaissent pas.")

# ---------------------------------------------------------------- Diagnostic
elif page.endswith("Décision économique"):
    st.title("Décision économique de l'exploitation")
    st.caption("L'IA estime le risque de mortalité du troupeau. L'application traduit ce risque en "
               "FCFA et compare les décisions possibles selon la marge prévisionnelle sur 12 mois.")
    st.subheader("1. L'exploitation")
    c1, c2, c3 = st.columns(3)
    with c1:
        region = st.selectbox("Région", sorted(df["Region"].unique()), index=6)
        espece = st.selectbox("Espèce", ["Caprins", "Ovins", "Bovins"])
        effectif = st.number_input("Nombre d'animaux de cette espèce", 1, 5000, 12)
    with c2:
        femelles = st.number_input("Dont femelles", 0, 5000, 8)
        nes = st.number_input("Naissances prévues sur 12 mois", 0, 5000, 4)
        transh = st.number_input("Animaux partis en transhumance", 0, 5000, 0)
    with c3:
        vendus = st.number_input("Ventes prévues sur 12 mois (têtes)", 0, 5000, 2)
        achetes = st.number_input("Achats prévus sur 12 mois (têtes)", 0, 5000, 0)
        charges = st.number_input("Charges annuelles de l'élevage (FCFA)", 0, 100000000, 60000, 5000,
                                  help="Aliment, soins, main d'œuvre, eau. Mettez vos propres chiffres.")
    st.subheader("2. Les prix")
    c1, c2, c3 = st.columns(3)
    with c1:
        prix = st.number_input("Prix normal d'un animal (FCFA)", 1000, 2000000, PRIX[espece], 500)
    with c2:
        prix_propose = st.number_input("Prix proposé aujourd'hui (FCFA)", 0, 2000000,
                                       int(round(PRIX[espece] * 0.9, -2)), 500)
    with c3:
        cout_tete = st.number_input("Coût d'un investissement santé par animal (FCFA)", 0, 100000, 1500, 100,
                                    help="Vaccination, déparasitage, complément alimentaire.")
    effet = st.slider("Part des morts évitées grâce à cet investissement (%)", 5, 60, 20) / 100

    if femelles > effectif or transh > effectif:
        st.error("Le nombre de femelles et d'animaux en transhumance ne peut pas dépasser l'effectif.")
        st.stop()

    entree = pd.DataFrame([{
        "Espece": espece, "Region": region, "taille_moy": effectif,
        "tx_natalite": nes / femelles * 100 if femelles > 0 else 0.0,
        "tx_exploitation": vendus / effectif * 100,
        "tx_transhumance": transh / effectif * 100,
        "tx_achat": achetes / effectif * 100}])
    risque = float(np.clip(modele.predict(entree)[0], 0, 100))
    niv = niveau(risque, seuils)
    res, k, sans_ia = scenarios(effectif, prix, risque / 100, vendus, achetes, nes, charges,
                                prix_propose, cout_tete, effet)
    meilleure = max(res, key=res.get)
    marge_rien = res["Garder le troupeau sans changement"]

    st.subheader("3. Ce que l'IA apporte")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        carte("Risque estimé par l'IA", f"{risque:.1f} %".replace(".", ","), f"niveau {niv.lower()}")
    with c2:
        carte("Perte attendue", fcfa(risque / 100 * effectif * prix), f"{risque / 100 * effectif:.1f} animaux".replace(".", ","))
    with c3:
        carte("Marge sans l'IA", fcfa(sans_ia), "risque ignoré : marge surestimée")
    with c4:
        carte("Marge réaliste", fcfa(marge_rien), "si on garde sans changement")
    if effectif < df["taille_moy"].min() or effectif > df["taille_moy"].max():
        st.warning(f"Le modèle a appris sur des troupeaux moyens de {df['taille_moy'].min():.0f} à "
                   f"{df['taille_moy'].max():.0f} animaux. Pour {effectif} animaux, l'estimation est moins fiable.")

    st.subheader("4. Comparaison des décisions")
    tab = pd.DataFrame({"Décision": list(res), "Marge prévisionnelle (FCFA)": list(res.values())})
    tab["Écart avec « garder sans changement » (FCFA)"] = tab["Marge prévisionnelle (FCFA)"] - marge_rien
    st.dataframe(tab.style.format({"Marge prévisionnelle (FCFA)": "{:,.0f}",
                                   "Écart avec « garder sans changement » (FCFA)": "{:+,.0f}"}),
                 hide_index=True, use_container_width=True)
    tab["Conseillée"] = np.where(tab["Décision"] == meilleure, "oui", "non")
    g = alt.Chart(tab).mark_bar().encode(
        x=alt.X("Marge prévisionnelle (FCFA):Q"),
        y=alt.Y("Décision:N", sort="-x", title=None),
        color=alt.Color("Conseillée:N", scale=alt.Scale(domain=["oui", "non"], range=["#1b5e43", "#b0bec5"]), legend=None),
        tooltip=["Décision", alt.Tooltip("Marge prévisionnelle (FCFA):Q", format=",.0f")])
    st.altair_chart(g, use_container_width=True)

    st.markdown(
        f"<div style='border:2px solid #1b5e43;border-radius:12px;padding:14px 18px;margin:8px 0'>"
        f"<b style='color:#1b5e43;font-size:1.25rem'>Décision conseillée : {meilleure}</b><br>"
        f"Marge prévisionnelle : <b>{fcfa(res[meilleure])}</b>, soit "
        f"<b>{fcfa(res[meilleure] - marge_rien)}</b> de plus que si on garde sans changement.</div>",
        unsafe_allow_html=True)
    st.subheader("Message pour l'éleveur")
    st.caption("Utilisez l'icône de copie en haut à droite du cadre pour l'envoyer par SMS ou WhatsApp.")
    st.code(message_decision(espece, region, effectif, risque, niv, meilleure, res[meilleure], marge_rien, sans_ia),
            language=None, wrap_lines=True)
    with st.expander("Comment la marge est calculée"):
        st.markdown(f"""
- **Marge prévisionnelle** = (ventes − achats + naissances) × prix − charges − pertes par mortalité.
- **Pertes par mortalité** = risque estimé par l'IA × nombre d'animaux × prix.
- **Vendre maintenant** : les {k} animaux les plus à risque sont vendus au prix proposé ; ils ne
  peuvent plus mourir, mais on perd l'écart entre prix normal et prix proposé.
- **Investir** : le coût est payé sur tous les animaux gardés, et une part des morts est évitée.
- Vendre est intéressant quand le prix proposé dépasse prix × (1 − risque) = {fcfa(prix * (1 - risque / 100))}.
""")

# ---------------------------------------------------------------- Apport de l'IA
elif page.endswith("Apport de l'IA"):
    st.title("Apport de l'IA à la prise de décision")
    st.caption("Deux questions : l'IA estime-t-elle bien le risque ? Et que rapporte-t-elle quand on "
               "l'utilise pour décider où investir ?")
    st.subheader("1. Qualité de l'estimation (test sur 2022, année jamais vue)")
    st.dataframe(perf.style.format({"Erreur moyenne (points)": "{:.2f}", "R²": "{:.2f}"}),
                 hide_index=True, use_container_width=True)
    st.caption("R² : part des écarts de mortalité expliquée (0 = pas mieux que la moyenne, 1 = parfait).")

    st.subheader("2. Valeur économique de l'IA : où investir avec un budget limité ?")
    test = df[df["Annee"] == 2022].copy()
    test["prediction"] = modele.predict(test[VARIABLES])
    test["prix"] = test["Espece"].map(PRIX)
    t21 = df[df["Annee"] == 2021].set_index(["Region", "Espece"])[CIBLE]
    moy = df[df["Annee"] <= 2021][CIBLE].mean()
    test["taux_prec"] = [t21.get((r, e), moy) for r, e in zip(test["Region"], test["Espece"])]
    c1, c2 = st.columns(2)
    with c1:
        k = st.slider("Nombre de cas (région × espèce) où l'on peut investir, sur 31", 3, 20, 8)
    with c2:
        effet = st.slider("Part des morts évitées par l'investissement (%)", 5, 50, 20) / 100

    def valeur(idx):
        s_ = test.loc[idx]
        return effet * s_["morts"].sum(), (effet * s_["morts"] * s_["prix"]).sum() / 1e9

    strat = {
        "Avec l'IA : risque prédit × valeur du troupeau": test["prediction"] * test["effectif"] * test["prix"],
        "Sans IA : taux de l'an dernier × valeur": test["taux_prec"] * test["effectif"] * test["prix"],
        "Sans IA : valeur du troupeau seule": test["effectif"] * test["prix"],
        "Idéal (si l'avenir était connu)": test["morts"] * test["prix"],
    }
    lignes = [[n, *valeur(s_.nlargest(k).index)] for n, s_ in strat.items()]
    rng = np.random.default_rng(1)
    tirages = np.array([valeur(rng.choice(test.index, k, replace=False)) for _ in range(2000)])
    lignes.append(["Sans IA : au hasard (moyenne de 2000 tirages)", *tirages.mean(axis=0)])
    res = pd.DataFrame(lignes, columns=["Stratégie", "Animaux sauvés", "Valeur sauvée (Mds FCFA)"])
    st.dataframe(res.style.format({"Animaux sauvés": "{:,.0f}", "Valeur sauvée (Mds FCFA)": "{:.2f}"}),
                 hide_index=True, use_container_width=True)
    res["IA"] = np.where(res.index == 0, "oui", "non")
    g = alt.Chart(res).mark_bar().encode(
        x=alt.X("Valeur sauvée (Mds FCFA):Q"), y=alt.Y("Stratégie:N", sort="-x", title=None),
        color=alt.Color("IA:N", scale=alt.Scale(domain=["oui", "non"], range=["#1b5e43", "#b0bec5"]), legend=None),
        tooltip=["Stratégie", alt.Tooltip("Valeur sauvée (Mds FCFA):Q", format=".2f")])
    st.altair_chart(g, use_container_width=True)
    ia_v, hasard_v, ideal_v = res.iloc[0, 2], res.iloc[4, 2], res.iloc[3, 2]
    st.info(f"Avec l'IA, la valeur sauvée atteint {ia_v:.2f} Mds FCFA contre {hasard_v:.2f} au hasard "
            f"(× {ia_v / hasard_v:.1f}), soit {ia_v / ideal_v * 100:.0f} % du résultat idéal. Sur ces données "
            "régionales, une règle fondée sur la mortalité de l'année précédente fait presque aussi bien : "
            "l'avantage propre de l'IA dépendra de données plus fines (exploitation, climat, santé animale).")

    st.subheader("3. Ce que l'IA change dans la décision de l'éleveur")
    st.markdown("""
| Sans IA | Avec l'IA |
|---|---|
| La marge est prévue sans tenir compte des pertes : elle est surestimée. | Le risque est chiffré en FCFA : la marge prévue est réaliste. |
| On vend ou on garde par habitude. | On compare le prix proposé à la valeur espérée d'un animal gardé. |
| L'investissement santé est fait partout, ou nulle part. | On investit en priorité là où le risque × la valeur est le plus élevé. |
""")

# ---------------------------------------------------------------- À propos
else:
    st.title("À propos")
    st.markdown("""
**Objectif.** Montrer comment l'intelligence artificielle contribue à la performance
technico-économique des exploitations d'élevage : l'IA estime le risque de mortalité, l'application
le traduit en FCFA et compare les décisions possibles (garder, vendre, investir) selon la marge.

**Données.** ANSD/DAPSA, Enquête agricole annuelle 2020-2022, tableau T2.3 « Flux et effectifs
des animaux » : 98 observations (année × région × espèce) pour les bovins, ovins et caprins.
Prix par tête : Sow et al. (2021) pour les bovins, IPAR (2023) pour les ovins et caprins.

**Modèle.** Gradient boosting (scikit-learn). Variables : espèce, région, taille du troupeau,
taux de natalité, d'exploitation, de transhumance et d'achat. Le modèle apprend sur 2020-2021
et il est évalué sur 2022, une année qu'il n'a jamais vue.

**Règle d'alerte.** Vert jusqu'à la médiane des taux 2020-2021, orange jusqu'au 3e quartile,
rouge au-dessus.
""")
    st.subheader("Performance sur 2022")
    st.dataframe(perf.style.format({"Erreur moyenne (points)": "{:.2f}", "R²": "{:.2f}"}),
                 hide_index=True, use_container_width=True)
    st.markdown(f"Seuils d'alerte : orange au-dessus de **{seuils[0]:.2f} %**, rouge au-dessus de **{seuils[1]:.2f} %**.")
    st.subheader("Limites")
    st.markdown("""
- Le modèle apprend sur des **moyennes régionales** de ménages éleveurs ; appliqué à une exploitation,
  il donne un ordre de grandeur.
- Il **classe bien le risque** mais ne prévoit pas le niveau exact d'une année : les variations
  liées au climat ou aux épidémies ne sont pas dans les données.
- Les coûts sont calculés au prix d'un animal adulte : ce sont des **maximums**.
- La décision conseillée compare des marges prévisionnelles ; elle ne tient pas compte de la croissance
  des animaux ni des besoins de trésorerie du ménage. C'est un **conseil indicatif**.
- L'effet d'un investissement santé (part des morts évitées) est une **hypothèse** à ajuster.
""")
