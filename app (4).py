"""ElevIA Sénégal : aide à la décision pour UNE exploitation d'élevage, sur une seule page.

L'éleveur indique ses animaux et leur prix. Pour chaque espèce, l'application :
  1. donne le risque de mortalité de sa région, estimé par un modèle d'IA (gradient boosting)
     appris sur l'EAA 2020-2021 (ANSD/DAPSA) au niveau région × espèce ; c'est un repère régional,
     pas une prédiction validée pour son troupeau ;
  2. chiffre la perte possible en FCFA ;
  3. compare deux décisions (garder tout le troupeau, ou vendre plus tôt les animaux les plus fragiles) et
     conseille celle qui protège le mieux la valeur du troupeau.
Elle calcule aussi la rentabilité de l'année à partir des ventes et des coûts saisis : produit,
charges, marge brute, taux de marge, rapport produit/charges, seuil de rentabilité.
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
EXEMPLE = {"Bovins": (0, 0), "Ovins": (6, 1), "Caprins": (5, 1)}   # (animaux, ventes prévues)
COUTS = {"Aliment du bétail": 30000, "Soins et médicaments": 10000, "Berger, main-d'œuvre": 15000,
         "Autres (eau, transport…)": 5000}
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


def comparer_decisions(N, P, risque, prix_urgence):
    """Valeur espérée (FCFA) de chaque décision pour les 12 prochains mois, sur un troupeau de N
    animaux de prix P. Référence : la valeur du troupeau sans aucune perte. Hypothèses : le risque
    de mortalité et le prix obtenu pour une vente rapide. Les soins ne sont pas simulés : les
    données utilisées ne disent rien des maladies ni de l'effet des traitements."""
    k = min(N, max(1, int(np.ceil(risque * N))))   # animaux jugés les plus fragiles par l'éleveur
    return {
        "Garder le troupeau sans action": -risque * N * P,
        f"Vendre maintenant {k} animal(aux) parmi les plus fragiles": k * (prix_urgence - P) - risque * (N - k) * P,
    }


# ------------------------------------------------------------------ interface
@st.cache_data
def charger():
    return pd.read_csv("data/panel.csv")


@st.cache_resource
def modele_en_cache(_df):
    return entrainer_modele(_df)





def conseil(N, P, risque, urgence):
    """Options comparées et meilleure option pour un troupeau de N animaux de prix P."""
    options = comparer_decisions(N, P, risque / 100, P * urgence / 100)
    base = options["Garder le troupeau sans action"]
    meilleure = max(options, key=options.get)
    return options, meilleure, options[meilleure] - base, -base


def rentabilite(troupeau, autres_recettes, charges):
    """Indicateurs de rentabilité de l'année (trésorerie), à partir des chiffres saisis."""
    vendus = sum(t["ventes"] for t in troupeau)
    produit = sum(t["ventes"] * t["prix"] for t in troupeau) + autres_recettes
    marge = produit - charges
    prix_moyen = (produit - autres_recettes) / vendus if vendus else None
    return dict(produit=produit, charges=charges, marge=marge,
                taux=marge / produit * 100 if produit else None,
                ratio=produit / charges if charges else None,
                cout_revient=charges / vendus if vendus else None,
                seuil=int(np.ceil(max(charges - autres_recettes, 0) / prix_moyen)) if prix_moyen else None)


STYLE = """<style>
#MainMenu, footer {visibility: hidden;}
h1 {color: #1F4E79; margin-bottom: 0;}
h2, h3 {color: #1F4E79;}
div[data-testid="stMetric"] {background: #F7F9FC; border: 1px solid #E3E9F2; border-radius: 6px; padding: 10px 12px;}
.etape {background: #1F4E79; color: white; border-radius: 4px; padding: 6px 12px; margin: 22px 0 8px 0;
        font-weight: 600; font-size: 1.05rem;}
</style>"""


def etape(texte):
    st.markdown(f"<div class='etape'>{texte}</div>", unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="ElevIA Sénégal", layout="centered")
    st.markdown(STYLE, unsafe_allow_html=True)
    df = charger()
    modele, seuils = modele_en_cache(df)

    st.title("ElevIA Sénégal")
    st.caption("Aide à la décision pour les exploitations d'élevage")
    st.write("Remplissez les étapes 1 et 2 : les résultats et le conseil s'affichent en dessous.")

    # ---------------------------------------------------------- 1. troupeau
    etape("Étape 1 · Mon troupeau")
    regions = sorted(df["Region"].unique())
    region = st.selectbox("Ma région", regions, index=regions.index("KOLDA"), format_func=str.title)
    troupeau = []
    for esp in ESPECES:
        n0, v0 = EXEMPLE[esp]
        c1, c2, c3, c4 = st.columns([1.1, 1.6, 1.6, 2])
        c1.markdown(f"<div style='padding-top:2.1rem'><b>{esp}</b></div>", unsafe_allow_html=True)
        n = c2.number_input("Animaux", 0, 5000, n0, key=f"n{esp}")
        ventes = c3.number_input("À vendre", 0, 5000, v0, key=f"v{esp}")
        prix = c4.number_input("Prix d'un animal (FCFA)", 0, 2000000, PRIX[esp], 500, key=f"p{esp}")
        if ventes > n:
            st.error(f"{esp} : vous ne pouvez pas vendre plus d'animaux que vous n'en avez.")
        if n > 0:
            troupeau.append(dict(esp=esp, n=n, ventes=min(ventes, n), prix=prix,
                                 rep=repere_regional(df, modele, seuils, region, esp)))

    # ---------------------------------------------------------- 2. coûts
    etape("Étape 2 · Mes dépenses de l'année (FCFA)")
    cols = st.columns(4)
    charges = sum(cols[k].number_input(poste, 0, 10**9, v, 1000, key=f"c{k}")
                  for k, (poste, v) in enumerate(COUTS.items()))

    with st.expander("Plus de détails (facultatif)"):
        autres = st.number_input("Autres recettes de l'élevage : lait, peaux, fumier (FCFA)", 0, 10**9, 0, 1000)
        perso = st.checkbox("Utiliser mes pertes de l'an dernier plutôt que le risque de ma région")
        for t in troupeau:
            t["morts"] = st.number_input(f"{t['esp']} morts l'an dernier", 0, 5000, 0, key=f"m{t['esp']}")
        urgence = st.slider("Prix d'un animal fragile vendu rapidement (% du prix normal)", 50, 100, 85)

    if not troupeau:
        st.info("Indiquez au moins une espèce avec des animaux.")
        st.stop()

    # ---------------------------------------------------------- 3. rentabilité
    etape("Résultat 1 · Ma rentabilité")
    r = rentabilite(troupeau, autres, charges)
    c1, c2, c3 = st.columns(3)
    c1.metric("Ventes", fcfa(r["produit"]))
    c2.metric("Dépenses", fcfa(r["charges"]))
    c3.metric("Marge", fcfa(r["marge"]), pct(r["taux"]) + " des ventes" if r["taux"] is not None else None,
              delta_color="off")
    phrases = []
    if r["ratio"]:
        phrases.append(f"1 FCFA dépensé rapporte **{r['ratio']:.2f} FCFA**".replace(".", ","))
    if r["seuil"] is not None:
        phrases.append(f"il faut vendre au moins **{r['seuil']} animal(aux)** pour couvrir vos dépenses")
    if phrases:
        texte = " ; ".join(phrases)
        st.write(texte[0].upper() + texte[1:] + ".")
    if r["marge"] < 0:
        st.warning("Vos dépenses dépassent vos ventes cette année.")

    # ---------------------------------------------------------- 4. décision
    etape("Résultat 2 · Ma décision")
    perte_tot, gain_tot = 0.0, 0.0
    for t in troupeau:
        rep = t["rep"]
        if perso and t.get("morts", 0) > 0:
            risque, source = min(t["morts"] / t["n"] * 100, 100), "pertes de mon troupeau"
        else:
            risque, source = rep["estime"], "risque de ma région, estimé par l'IA"
        options, meilleure, gain, perte = conseil(t["n"], t["prix"], risque, urgence)
        perte_tot += perte
        gain_tot += gain
        couleur = COULEUR[niveau(risque, seuils)]
        action = ("Garder tout le troupeau : une vente rapide rapporterait moins que ce que le risque fait perdre."
                  if meilleure.startswith("Garder")
                  else f"{meilleure}. Vous protégez {fcfa(gain)} de plus qu'en gardant tout le troupeau.")
        st.markdown(
            f"<div style='border-left:10px solid {couleur};background:#F7F9FC;padding:10px 14px;"
            f"margin:10px 0;border-radius:4px'><b style='font-size:1.1rem'>{t['esp']} ({t['n']} animaux)</b><br>"
            f"Risque de pertes : <b>{pct(risque)}</b> ({source}), niveau "
            f"<b style='color:{couleur}'>{niveau(risque, seuils).lower()}</b> · perte possible sans action : "
            f"<b>{fcfa(perte)}</b><br><span style='color:#1F4E79'><b>Décision conseillée :</b> {action}</span></div>",
            unsafe_allow_html=True)
        with st.expander(f"Voir le calcul ({t['esp']})"):
            base = options["Garder le troupeau sans action"]
            st.dataframe(pd.DataFrame({"Perte espérée": {k: fcfa(-v) for k, v in options.items()},
                                       "Gain par rapport à « garder »": {k: fcfa(v - base) for k, v in options.items()}}),
                         use_container_width=True)
            st.caption(f"Vendre un animal fragile est intéressant si son prix de vente dépasse "
                       f"{fcfa(t['prix'] * (1 - risque / 100))}, c'est-à-dire si le risque dépasse la "
                       f"décote acceptée ({100 - urgence} %).")

    # ---------------------------------------------------------- 5. bilan
    etape("Résultat 3 · Mon bilan")
    c1, c2 = st.columns(2)
    c1.metric("Résultat si je ne fais rien", fcfa(r["marge"] - perte_tot))
    c2.metric("Résultat avec la décision conseillée", fcfa(r["marge"] - perte_tot + gain_tot),
              fcfa(gain_tot), delta_color="normal")
    st.caption("Résultat = marge − valeur des animaux qui pourraient mourir dans l'année.")
    message = (f"ElevIA - {region.title()} : marge {fcfa(r['marge'])} ; pertes possibles {fcfa(perte_tot)} ; "
               f"gain des décisions conseillées {fcfa(gain_tot)}.")
    st.code(message, language=None)
    st.caption("Le risque de la région est un repère calculé sur l'Enquête agricole annuelle (ANSD/DAPSA), "
               "pas une prédiction exacte pour votre troupeau. Le conseil est indicatif : la décision vous "
               "appartient. Pour la santé des animaux, consultez un vétérinaire ou l'agent d'élevage.")


if __name__ == "__main__":
    main()
