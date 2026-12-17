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
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 1.2rem; max-width: 860px;}
.bandeau {background: linear-gradient(135deg, #1F4E79 0%, #2E75B6 100%); color: white;
          border-radius: 12px; padding: 22px 26px; margin-bottom: 18px;}
.bandeau h1 {color: white; font-size: 1.9rem; margin: 0; padding: 0;}
.bandeau p {color: #DCE8F5; margin: 4px 0 0 0; font-size: 1rem;}
.etape {display: flex; align-items: center; gap: 10px; margin: 26px 0 10px 0;}
.etape .num {background: #1F4E79; color: white; border-radius: 50%; width: 30px; height: 30px;
             display: flex; align-items: center; justify-content: center; font-weight: 700;}
.etape .txt {color: #1F4E79; font-weight: 700; font-size: 1.15rem;}
.kpis {display: flex; gap: 12px; flex-wrap: wrap; margin: 6px 0 10px 0;}
.kpi {flex: 1; min-width: 160px; background: white; border: 1px solid #E1E8F0; border-radius: 10px;
      padding: 14px 16px; box-shadow: 0 1px 3px rgba(31,78,121,.08);}
.kpi .lib {color: #5B6B7F; font-size: .85rem;}
.kpi .val {color: #1F4E79; font-size: 1.45rem; font-weight: 700; margin-top: 2px;}
.kpi .sub {color: #5B6B7F; font-size: .8rem;}
.kpi.neg .val {color: #C62828;}
.carte {background: white; border: 1px solid #E1E8F0; border-radius: 10px; padding: 14px 18px;
        margin: 10px 0; box-shadow: 0 1px 3px rgba(31,78,121,.08);}
.carte .tete {display: flex; justify-content: space-between; align-items: center;}
.carte .esp {font-size: 1.15rem; font-weight: 700; color: #1E2A38;}
.badge {color: white; border-radius: 20px; padding: 3px 12px; font-size: .8rem; font-weight: 600;}
.carte .ligne {color: #3A4A5C; margin-top: 6px;}
.conseil {background: #EAF2FB; border-left: 5px solid #1F4E79; border-radius: 6px; padding: 8px 12px;
          margin-top: 10px; color: #1F4E79;}
.note {color: #6B7A8C; font-size: .82rem; margin-top: 18px;}
</style>"""


NOMS = {"KEDOUGOU": "Kédougou", "SEDHIOU": "Sédhiou", "THIES": "Thiès", "SAINT-LOUIS": "Saint-Louis"}


def nom(region):
    return NOMS.get(region, region.title())


def etape(num, texte):
    st.markdown(f"<div class='etape'><div class='num'>{num}</div><div class='txt'>{texte}</div></div>",
                unsafe_allow_html=True)


def kpis(items):
    """Cartes de chiffres clés : liste de (libellé, valeur, sous-titre, négatif)."""
    html = "".join(f"<div class='kpi{' neg' if neg else ''}'><div class='lib'>{lib}</div>"
                   f"<div class='val'>{val}</div><div class='sub'>{sub}</div></div>"
                   for lib, val, sub, neg in items)
    st.markdown(f"<div class='kpis'>{html}</div>", unsafe_allow_html=True)


def graphique(fabrique, secours):
    """Affiche un graphique Altair ; en cas de problème, un graphique Streamlit simple."""
    try:
        import altair as alt
        st.altair_chart(fabrique(alt), use_container_width=True)
    except Exception:
        secours()


@st.cache_resource
def risques_toutes_regions(_df, _modele, seuils):
    """Risque estimé par le modèle pour chaque région et chaque espèce (profil EAA de la région)."""
    lignes = []
    for reg in sorted(_df["Region"].unique()):
        for esp in ESPECES:
            rep = repere_regional(_df, _modele, seuils, reg, esp)
            lignes.append(dict(Région=nom(reg), Espèce=esp, Risque=round(rep["estime"], 1), cle=reg))
    return pd.DataFrame(lignes)


def main():
    st.set_page_config(page_title="ElevIA Sénégal", layout="centered")
    st.markdown(STYLE, unsafe_allow_html=True)
    df = charger()
    modele, seuils = modele_en_cache(df)
    toutes = risques_toutes_regions(df, modele, seuils)

    st.markdown("<div class='bandeau'><h1>ElevIA Sénégal</h1>"
                "<p>Rentabilité, risque de pertes et décision pour votre élevage</p></div>",
                unsafe_allow_html=True)

    # ---------------------------------------------------------- 1. troupeau
    etape(1, "Mon troupeau")
    with st.container(border=True):
        regions = sorted(df["Region"].unique())
        region = st.selectbox("Ma région", regions, index=regions.index("KOLDA"), format_func=nom)
        troupeau = []
        for esp in ESPECES:
            n0, v0 = EXEMPLE[esp]
            c1, c2, c3, c4 = st.columns([1.1, 1.5, 1.5, 2])
            c1.markdown(f"<div style='padding-top:2.1rem;font-weight:600'>{esp}</div>", unsafe_allow_html=True)
            n = c2.number_input("Animaux", 0, 5000, n0, key=f"n{esp}")
            ventes = c3.number_input("À vendre", 0, 5000, v0, key=f"v{esp}")
            prix = c4.number_input("Prix d'un animal (FCFA)", 0, 2000000, PRIX[esp], 500, key=f"p{esp}")
            if ventes > n:
                st.error(f"{esp} : vous ne pouvez pas vendre plus d'animaux que vous n'en avez.")
            if n > 0:
                troupeau.append(dict(esp=esp, n=n, ventes=min(ventes, n), prix=prix,
                                     rep=repere_regional(df, modele, seuils, region, esp)))
        perso = st.toggle("J'utilise mes pertes de l'an dernier")
        if perso:
            cols = st.columns(max(len(troupeau), 1))
            for c, t in zip(cols, troupeau):
                t["morts"] = c.number_input(f"{t['esp']} morts l'an dernier", 0, 5000, 0, key=f"m{t['esp']}")

    # ---------------------------------------------------------- 2. dépenses
    etape(2, "Mes dépenses de l'année (FCFA)")
    with st.container(border=True):
        cols = st.columns(4)
        postes = {poste: cols[k].number_input(poste, 0, 10**9, v, 1000, key=f"c{k}")
                  for k, (poste, v) in enumerate(COUTS.items())}
        autres = st.number_input("Autres recettes : lait, peaux, fumier (FCFA)", 0, 10**9, 0, 1000)
    charges = sum(postes.values())

    if not troupeau:
        st.info("Indiquez au moins une espèce avec des animaux.")
        st.stop()

    # ---------------------------------------------------------- 3. rentabilité
    etape(3, "Ma rentabilité")
    r = rentabilite(troupeau, autres, charges)
    kpis([("Ventes", fcfa(r["produit"]), "ce que l'élevage rapporte", False),
          ("Dépenses", fcfa(r["charges"]), "aliment, soins, berger, autres", False),
          ("Marge", fcfa(r["marge"]), (pct(r["taux"]) + " des ventes") if r["taux"] is not None else "",
           r["marge"] < 0)])
    kpis([("1 FCFA dépensé rapporte", f"{r['ratio']:.2f} FCFA".replace(".", ",") if r["ratio"] else "–", "", False),
          ("Animaux à vendre pour couvrir les dépenses", str(r["seuil"]) if r["seuil"] is not None else "–", "", False),
          ("Coût par animal vendu", fcfa(r["cout_revient"]) if r["cout_revient"] else "–", "", False)])
    dep = pd.DataFrame({"Poste": list(postes), "Montant": list(postes.values())})
    dep = dep[dep["Montant"] > 0]
    if len(dep):
        graphique(lambda alt: alt.Chart(dep, title="Où va mon argent ?").mark_arc(innerRadius=60, cornerRadius=3).encode(
                      theta=alt.Theta("Montant:Q"),
                      color=alt.Color("Poste:N", scale=alt.Scale(range=["#1F4E79", "#2E75B6", "#7FB2E5", "#C9D6E3"]),
                                      legend=alt.Legend(title=None, orient="right")),
                      tooltip=[alt.Tooltip("Poste:N"), alt.Tooltip("Montant:Q", format=",.0f", title="FCFA")]
                  ).properties(height=260),
                  lambda: st.bar_chart(dep.set_index("Poste")["Montant"], horizontal=True, color="#1F4E79"))

    # ---------------------------------------------------------- 4. risque et décision
    etape(4, "Mon risque et ma décision")
    urgence = st.slider("Prix que j'accepte pour vendre vite un animal fragile (% du prix normal)", 50, 100, 85)
    perte_tot, gain_tot = 0.0, 0.0
    for t in troupeau:
        rep = t["rep"]
        if perso and t.get("morts", 0) > 0:
            risque, source = min(t["morts"] / t["n"] * 100, 100), "mes pertes de l'an dernier"
        else:
            risque, source = rep["estime"], "risque de ma région estimé par l'IA"
        options, meilleure, gain, perte = conseil(t["n"], t["prix"], risque, urgence)
        perte_tot += perte
        gain_tot += gain
        niv = niveau(risque, seuils)
        action = ("Garder tout le troupeau." if meilleure.startswith("Garder")
                  else f"{meilleure} : <b>+ {fcfa(gain)}</b> par rapport à tout garder.")
        st.markdown(
            f"<div class='carte'><div class='tete'><span class='esp'>{t['esp']} · {t['n']} animaux</span>"
            f"<span class='badge' style='background:{COULEUR[niv]}'>Risque {niv.lower()}</span></div>"
            f"<div class='ligne'>Risque de pertes : <b>{pct(risque)}</b> ({source})</div>"
            f"<div class='ligne'>Perte possible si rien ne change : <b>{fcfa(perte)}</b></div>"
            f"<div class='conseil'><b>Décision conseillée :</b> {action}</div></div>",
            unsafe_allow_html=True)

    st.markdown("**Le risque dans les autres régions**")
    esp_vue = st.radio("Espèce", [t["esp"] for t in troupeau], horizontal=True, label_visibility="collapsed")
    vue = toutes[toutes["Espèce"] == esp_vue].copy()
    vue["Statut"] = np.where(vue["cle"] == region, "Ma région", "Autres régions")
    graphique(lambda alt: alt.Chart(vue).mark_bar(cornerRadiusEnd=4).encode(
                  x=alt.X("Risque:Q", title="Risque de pertes estimé (%)"),
                  y=alt.Y("Région:N", sort="-x", title=None),
                  color=alt.Color("Statut:N", scale=alt.Scale(domain=["Ma région", "Autres régions"],
                                                              range=["#1F4E79", "#BFD0E2"]), legend=None),
                  tooltip=[alt.Tooltip("Région:N"), alt.Tooltip("Risque:Q", format=".1f", title="Risque (%)")]
              ).properties(height=360),
              lambda: st.bar_chart(vue.set_index("Région")["Risque"], horizontal=True, color="#1F4E79"))

    # ---------------------------------------------------------- 5. bilan
    etape(5, "Mon bilan")
    sans, avec = r["marge"] - perte_tot, r["marge"] - perte_tot + gain_tot
    kpis([("Marge de l'année", fcfa(r["marge"]), "ventes − dépenses", r["marge"] < 0),
          ("Si je ne fais rien", fcfa(sans), "marge − pertes possibles", sans < 0),
          ("Avec la décision conseillée", fcfa(avec), f"+ {fcfa(gain_tot)}", avec < 0)])
    bil = pd.DataFrame({"Situation": ["Marge de l'année", "Si je ne fais rien", "Avec la décision"],
                        "FCFA": [r["marge"], sans, avec]})
    graphique(lambda alt: alt.Chart(bil).mark_bar(cornerRadius=4, size=60).encode(
                  x=alt.X("Situation:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                  y=alt.Y("FCFA:Q", title="FCFA"),
                  color=alt.condition(alt.datum.FCFA < 0, alt.value("#C62828"), alt.value("#1F4E79")),
                  tooltip=[alt.Tooltip("Situation:N"), alt.Tooltip("FCFA:Q", format=",.0f")]
              ).properties(height=280),
              lambda: st.bar_chart(bil.set_index("Situation")["FCFA"], color="#1F4E79"))


if __name__ == "__main__":
    main()
