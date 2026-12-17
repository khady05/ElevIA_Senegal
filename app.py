"""ElevIA Sénégal : plateforme de gestion et d'aide à la décision pour UNE exploitation d'élevage.

Huit modules, accessibles par le menu de gauche :
  1. Tableau de bord        5. Gestion économique
  2. Mon exploitation       6. Intelligence artificielle
  3. Mon cheptel            7. Décision et simulation
  4. Analyse technique      8. Rapport
Les données saisies (cheptel, mouvements, dépenses) alimentent automatiquement les indicateurs, l'analyse
économique et les simulations. L'IA (gradient boosting appris sur l'EAA 2020-2021, ANSD/DAPSA) fournit le
risque de mortalité de la région et de l'espèce : c'est un repère statistique régional, pas une
prédiction validée pour le troupeau de l'éleveur. Les données sont gardées pendant la session et peuvent
être sauvegardées dans un fichier, puis rechargées.
"""
import datetime as dt
import json

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

VARIABLES = ["Espece", "Region", "taille_moy", "tx_natalite", "tx_exploitation", "tx_transhumance", "tx_achat"]
ESPECES = ["Bovins", "Ovins", "Caprins"]
PRIX = {"Bovins": 185487, "Ovins": 74500, "Caprins": 47500}   # Sow et al. (2021) ; IPAR (2023)
COULEUR = {"Vert": "#2e7d32", "Orange": "#ef6c00", "Rouge": "#c62828"}
EVENEMENTS = ["Naissance", "Mort", "Achat", "Vente", "Abattage", "Départ en transhumance"]
POSTES = ["Aliment du bétail", "Soins et médicaments", "Berger, main-d'œuvre", "Eau", "Transport, marché",
          "Autres dépenses", "Autre recette (lait, peaux, fumier)"]
PAGES = ["🏠 Tableau de bord", "🧾 Mon exploitation", "🐑 Mon cheptel", "📊 Analyse technique",
         "💰 Gestion économique", "🤖 Intelligence artificielle", "✅ Décision et simulation", "📄 Rapport"]


# ================================================================== calculs (sans interface)
def fcfa(x):
    return f"{x:,.0f}".replace(",", " ") + " FCFA"


def pct(x):
    return "–" if x is None else f"{x:.1f} %".replace(".", ",")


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
    """Risque de mortalité de la région : le modèle reçoit le profil moyen de la région dans l'EAA
    (dernière année publiée), jamais les chiffres de l'éleveur."""
    r = df[(df["Region"] == region) & (df["Espece"] == espece)].sort_values("Annee")
    if len(r):
        ref, portee = r.iloc[-1], "région"
    else:   # aucune donnée publiée pour cette région et cette espèce : profil national
        e = df[df["Espece"] == espece]
        e = e[e["Annee"] == e["Annee"].max()]
        ref = e[VARIABLES[2:]].mean()
        ref["Espece"], ref["Region"], ref["Annee"] = espece, "AUTRE", e["Annee"].iloc[0]
        ref["tx_mortalite"] = e["morts"].sum() / e["effectif"].sum() * 100
        portee = "profil national (pas de donnée publiée pour la région)"
    estime = float(np.clip(modele.predict(ref[VARIABLES].to_frame().T)[0], 0, 100))
    return dict(estime=estime, niveau=niveau(estime, seuils), observe_eaa=float(ref["tx_mortalite"]),
                annee=int(ref["Annee"]), portee=portee)


def bilan_cheptel(troupeau, evenements):
    """Mouvements et indicateurs techniques par espèce, à partir du registre de l'éleveur."""
    res = {}
    for esp, t in troupeau.items():
        if t["n"] <= 0:
            continue
        ev = evenements[evenements["Espèce"] == esp]
        nb = {e: float(ev.loc[ev["Événement"] == e, "Nombre"].sum()) for e in EVENEMENTS}
        # montant d'une vente ou d'un achat : celui saisi, sinon nombre × prix de l'animal
        m = ev["Montant (FCFA)"].where(ev["Montant (FCFA)"] > 0, ev["Nombre"] * t["prix"])
        montants = {e: float(m[ev["Événement"] == e].sum()) for e in EVENEMENTS}
        n0 = t["n"]
        actuel = n0 + nb["Naissance"] + nb["Achat"] - nb["Mort"] - nb["Vente"] - nb["Abattage"]
        res[esp] = dict(
            n0=n0, actuel=int(actuel), prix=t["prix"], nb=nb, montants=montants,
            mortalite=nb["Mort"] / n0 * 100,
            natalite=nb["Naissance"] / t["femelles"] * 100 if t["femelles"] else None,
            exploitation=(nb["Vente"] + nb["Abattage"]) / n0 * 100,
            transhumance=nb["Départ en transhumance"] / n0 * 100,
            valeur_morts=nb["Mort"] * t["prix"],
            variation_valeur=(actuel - n0) * t["prix"])
    return res


def bilan_economique(cheptel, finances):
    """Produit, charges, marge et ratios de l'année (trésorerie)."""
    ventes = sum(c["montants"]["Vente"] for c in cheptel.values())
    achats = sum(c["montants"]["Achat"] for c in cheptel.values())
    vendus = sum(c["nb"]["Vente"] for c in cheptel.values())
    est_recette = finances["Poste"].str.startswith("Autre recette")
    autres = float(finances.loc[est_recette, "Montant (FCFA)"].sum())
    charges = float(finances.loc[~est_recette, "Montant (FCFA)"].sum())
    produit = ventes + autres
    marge = produit - charges
    prix_moyen = ventes / vendus if vendus else None
    return dict(ventes=ventes, autres=autres, produit=produit, charges=charges, marge=marge, achats=achats,
                taux=marge / produit * 100 if produit else None,
                ratio=produit / charges if charges else None,
                cout_revient=charges / vendus if vendus else None,
                seuil=int(np.ceil(max(charges - autres, 0) / prix_moyen)) if prix_moyen else None,
                valeur_morts=sum(c["valeur_morts"] for c in cheptel.values()),
                variation_valeur=sum(c["variation_valeur"] for c in cheptel.values()))


def comparer_decisions(N, P, risque, prix_urgence, cout_soin, effet):
    """Valeur espérée (FCFA) de chaque décision sur 12 mois pour N animaux de prix P. Référence : la
    valeur du troupeau sans perte. Hypothèses : risque, effet des soins, prix d'une vente rapide."""
    k = min(N, max(1, int(np.ceil(risque * N))))   # animaux jugés fragiles par l'éleveur
    return {
        "Garder le troupeau sans action": -risque * N * P,
        "Soigner tout le troupeau": -risque * N * P * (1 - effet) - cout_soin * N,
        f"Vendre {k} animal(aux) fragile(s)": k * (prix_urgence - P) - risque * (N - k) * P,
        f"Vendre {k} animal(aux) fragile(s) et soigner le reste":
            k * (prix_urgence - P) - risque * (N - k) * P * (1 - effet) - cout_soin * (N - k),
    }


def conseil(N, P, risque, urgence, cout_soin, effet):
    """Options comparées, meilleure option, gain par rapport à « garder », perte possible sans action."""
    options = comparer_decisions(N, P, risque / 100, P * urgence / 100, cout_soin, effet / 100)
    base = options["Garder le troupeau sans action"]
    meilleure = max(options, key=options.get)
    return options, meilleure, options[meilleure] - base, -base


def appliquer_modifs(cle_table, cle_widget):
    """Reporte dans la table gardée en session les modifications faites dans un tableau modifiable."""
    ch = st.session_state[cle_widget]
    d = st.session_state[cle_table].copy()
    for i, valeurs in ch["edited_rows"].items():
        for col, v in valeurs.items():
            d.iloc[int(i), d.columns.get_loc(col)] = v
    d = d.drop(d.index[ch["deleted_rows"]])
    if ch["added_rows"]:
        d = pd.concat([d, pd.DataFrame(ch["added_rows"])], ignore_index=True)
    st.session_state[cle_table] = normaliser(d)


def normaliser(d):
    d = d.reset_index(drop=True)
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce").dt.date.fillna(dt.date.today())
    for col in d.columns:
        if col in ("Nombre", "Montant (FCFA)"):
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0)
    return d


def donnees_exemple():
    """Exploitation fictive au profil moyen d'un ménage éleveur de Kolda (EAA 2022), celle du mémoire."""
    j = dt.date(2026, 1, 15)
    ev = pd.DataFrame([
        [j, "Ovins", "Naissance", 2, 0], [j, "Ovins", "Mort", 1, 0], [j, "Ovins", "Vente", 1, 74500],
        [j, "Caprins", "Naissance", 2, 0], [j, "Caprins", "Mort", 2, 0], [j, "Caprins", "Vente", 1, 47500]],
        columns=["Date", "Espèce", "Événement", "Nombre", "Montant (FCFA)"])
    fi = pd.DataFrame([[j, p, m] for p, m in [("Aliment du bétail", 30000), ("Soins et médicaments", 10000),
                                              ("Berger, main-d'œuvre", 15000), ("Eau", 3000),
                                              ("Transport, marché", 2000)]],
                      columns=["Date", "Poste", "Montant (FCFA)"])
    return dict(
        profil=dict(nom="Exploitation de démonstration", eleveur="", region="KOLDA",
                    systeme="Agropastoral", annee="2026"),
        troupeau={"Bovins": dict(n=0, femelles=0, prix=PRIX["Bovins"]),
                  "Ovins": dict(n=6, femelles=4, prix=PRIX["Ovins"]),
                  "Caprins": dict(n=5, femelles=4, prix=PRIX["Caprins"])},
        evenements=normaliser(ev), finances=normaliser(fi))


def vers_json(etat):
    return json.dumps(dict(profil=etat["profil"], troupeau=etat["troupeau"],
                           evenements=etat["evenements"].astype({"Date": str}).to_dict("records"),
                           finances=etat["finances"].astype({"Date": str}).to_dict("records")),
                      ensure_ascii=False, indent=1)


def depuis_json(texte):
    x = json.loads(texte)
    return dict(profil=x["profil"], troupeau=x["troupeau"],
                evenements=normaliser(pd.DataFrame(x["evenements"],
                                                   columns=["Date", "Espèce", "Événement", "Nombre", "Montant (FCFA)"])),
                finances=normaliser(pd.DataFrame(x["finances"], columns=["Date", "Poste", "Montant (FCFA)"])))


# ================================================================== interface
@st.cache_data
def charger():
    return pd.read_csv("data/panel.csv")


@st.cache_resource
def modele_en_cache(_df):
    return entrainer_modele(_df)


def carte(titre, texte, couleur):
    st.markdown(f"<div style='border-left:10px solid {couleur};background:#f5f8fc;padding:10px 14px;"
                f"margin:8px 0;border-radius:4px'><b>{titre}</b><br>{texte}</div>", unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="ElevIA Sénégal", page_icon="🐐", layout="wide")
    df = charger()
    modele, seuils = modele_en_cache(df)
    s = st.session_state
    if "profil" not in s:
        for k, v in donnees_exemple().items():
            s[k] = v

    # ---------------------------------------------------------- menu et sauvegarde
    st.sidebar.title("🐐 ElevIA Sénégal")
    st.sidebar.caption("Gestion et aide à la décision pour votre exploitation d'élevage")
    page = st.sidebar.radio("Menu", PAGES, label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption(f"**{s.profil['nom']}** · {s.profil['region'].title()}")
    st.sidebar.download_button("💾 Sauvegarder mes données", vers_json(s), "elevia_exploitation.json",
                               "application/json")
    fichier = st.sidebar.file_uploader("Recharger une sauvegarde", type="json")
    if fichier is not None and st.sidebar.button("Charger ce fichier"):
        for k, v in depuis_json(fichier.getvalue().decode("utf-8")).items():
            s[k] = v
        st.rerun()
    if st.sidebar.button("Revenir à l'exemple"):
        for k, v in donnees_exemple().items():
            s[k] = v
        st.rerun()

    region = s.profil["region"]
    cheptel = bilan_cheptel(s.troupeau, s.evenements)
    eco = bilan_economique(cheptel, s.finances)
    reperes = {e: repere_regional(df, modele, seuils, region, e) for e in cheptel}

    # ---------------------------------------------------------- 1. tableau de bord
    if page == PAGES[0]:
        st.title("Tableau de bord")
        st.caption(f"{s.profil['nom']} · région de {region.title()} · année {s.profil['annee']}")
        if not cheptel:
            st.info("Commencez par indiquer vos animaux dans « Mon exploitation ».")
            return
        c = st.columns(4)
        c[0].metric("Animaux aujourd'hui", f"{sum(x['actuel'] for x in cheptel.values())}",
                    f"{sum(x['actuel'] - x['n0'] for x in cheptel.values()):+d} depuis le début")
        c[1].metric("Morts dans l'année", f"{sum(x['nb']['Mort'] for x in cheptel.values()):.0f}")
        c[2].metric("Naissances", f"{sum(x['nb']['Naissance'] for x in cheptel.values()):.0f}")
        c[3].metric("Ventes", f"{sum(x['nb']['Vente'] for x in cheptel.values()):.0f}")
        c = st.columns(4)
        c[0].metric("Recettes", fcfa(eco["produit"]))
        c[1].metric("Charges", fcfa(eco["charges"]))
        c[2].metric("Marge brute", fcfa(eco["marge"]))
        c[3].metric("Valeur des animaux morts", fcfa(eco["valeur_morts"]))
        st.subheader("Alertes")
        for e, x in cheptel.items():
            rep = reperes[e]
            carte(f"{e} : risque {rep['niveau'].lower()} dans la région",
                  f"Risque de mortalité de la région (IA) : {pct(rep['estime'])} · mortalité de votre troupeau "
                  f"cette année : {pct(x['mortalite'])}", COULEUR[rep["niveau"]])
        if eco["marge"] < 0:
            carte("Marge négative", "Vos charges dépassent vos recettes cette année.", COULEUR["Rouge"])
        st.caption("Pour savoir quoi faire, ouvrez « Décision et simulation ».")

    # ---------------------------------------------------------- 2. exploitation
    elif page == PAGES[1]:
        st.title("Mon exploitation")
        p = s.profil
        c1, c2 = st.columns(2)
        p["nom"] = c1.text_input("Nom de l'exploitation", p["nom"])
        p["eleveur"] = c2.text_input("Nom de l'éleveur ou de l'éleveuse", p["eleveur"])
        regions = sorted(df["Region"].unique())
        p["region"] = c1.selectbox("Région", regions, index=regions.index(p["region"]))
        systemes = ["Pastoral", "Agropastoral", "Intensif (embouche, lait)"]
        p["systeme"] = c2.selectbox("Système d'élevage", systemes, index=systemes.index(p["systeme"]))
        p["annee"] = c1.text_input("Année suivie", p["annee"])
        st.subheader("Mon troupeau au début de l'année")
        for e in ESPECES:
            t = s.troupeau[e]
            c = st.columns([1, 2, 2, 2])
            c[0].markdown(f"<div style='padding-top:2.1rem'><b>{e}</b></div>", unsafe_allow_html=True)
            t["n"] = c[1].number_input("Animaux", 0, 10000, int(t["n"]), key=f"n{e}")
            t["femelles"] = c[2].number_input("dont femelles", 0, 10000, int(t["femelles"]), key=f"f{e}")
            t["prix"] = c[3].number_input("Prix d'un animal (FCFA)", 0, 3000000, int(t["prix"]), 500, key=f"p{e}")
            if t["femelles"] > t["n"]:
                st.error(f"{e} : le nombre de femelles dépasse le nombre d'animaux.")
        st.caption("Prix proposés : moyennes relevées sur les marchés (Sow et al., 2021 ; IPAR, 2023). "
                   "Remplacez-les par vos prix.")

    # ---------------------------------------------------------- 3. cheptel
    elif page == PAGES[2]:
        st.title("Mon cheptel : registre des mouvements")
        st.caption("Ajoutez une ligne par événement (bouton + en bas du tableau). Pour une vente ou un achat, "
                   "indiquez le montant total. Pour supprimer une ligne, cochez-la puis utilisez la corbeille.")
        st.data_editor(
            s.evenements, key="ed_ev", num_rows="dynamic", use_container_width=True, hide_index=True,
            on_change=appliquer_modifs, args=("evenements", "ed_ev"),
            column_config={
                "Date": st.column_config.DateColumn(format="DD/MM/YYYY", required=True),
                "Espèce": st.column_config.SelectboxColumn(options=ESPECES, required=True),
                "Événement": st.column_config.SelectboxColumn(options=EVENEMENTS, required=True),
                "Nombre": st.column_config.NumberColumn(min_value=0, step=1, required=True),
                "Montant (FCFA)": st.column_config.NumberColumn(min_value=0, step=500, format="%d")})
        st.subheader("Effectifs")
        if cheptel:
            st.dataframe(pd.DataFrame({e: {"Début d'année": x["n0"], "Naissances": x["nb"]["Naissance"],
                                           "Achats": x["nb"]["Achat"], "Morts": x["nb"]["Mort"],
                                           "Ventes": x["nb"]["Vente"], "Abattages": x["nb"]["Abattage"],
                                           "Aujourd'hui": x["actuel"]} for e, x in cheptel.items()}).astype(int),
                         use_container_width=True)
            for e, x in cheptel.items():
                if x["actuel"] < 0:
                    st.error(f"{e} : les sorties dépassent les animaux disponibles. Vérifiez le registre.")

    # ---------------------------------------------------------- 4. analyse technique
    elif page == PAGES[3]:
        st.title("Analyse technique")
        if not cheptel:
            st.info("Indiquez vos animaux dans « Mon exploitation ».")
            return
        st.dataframe(pd.DataFrame({e: {"Taux de mortalité": pct(x["mortalite"]),
                                       "Taux de natalité": pct(x["natalite"]),
                                       "Taux d'exploitation (ventes + abattages)": pct(x["exploitation"]),
                                       "Taux de transhumance": pct(x["transhumance"]),
                                       "Risque de mortalité de la région (IA)": pct(reperes[e]["estime"])}
                                   for e, x in cheptel.items()}), use_container_width=True)
        st.caption("Taux calculés sur l'effectif du début d'année ; natalité calculée sur les femelles.")
        ev = s.evenements.copy()
        if len(ev):
            ev["Mois"] = pd.to_datetime(ev["Date"]).dt.strftime("%Y-%m")
            st.subheader("Mouvements par mois")
            st.bar_chart(ev.pivot_table(index="Mois", columns="Événement", values="Nombre", aggfunc="sum"))
        st.subheader("Mortalité : mon troupeau et ma région")
        st.bar_chart(pd.DataFrame({"Mon troupeau": {e: x["mortalite"] for e, x in cheptel.items()},
                                   "Région (IA)": {e: reperes[e]["estime"] for e in cheptel}}))

    # ---------------------------------------------------------- 5. économie
    elif page == PAGES[4]:
        st.title("Gestion économique")
        st.caption("Enregistrez vos dépenses et vos autres recettes. Les ventes d'animaux viennent du registre.")
        st.data_editor(
            s.finances, key="ed_fi", num_rows="dynamic", use_container_width=True, hide_index=True,
            on_change=appliquer_modifs, args=("finances", "ed_fi"),
            column_config={
                "Date": st.column_config.DateColumn(format="DD/MM/YYYY", required=True),
                "Poste": st.column_config.SelectboxColumn(options=POSTES, required=True),
                "Montant (FCFA)": st.column_config.NumberColumn(min_value=0, step=500, format="%d", required=True)})
        c = st.columns(3)
        c[0].metric("Produit (ventes + autres recettes)", fcfa(eco["produit"]))
        c[1].metric("Charges", fcfa(eco["charges"]))
        c[2].metric("Marge brute", fcfa(eco["marge"]))
        c = st.columns(3)
        c[0].metric("Taux de marge", pct(eco["taux"]))
        c[1].metric("1 FCFA dépensé rapporte", f"{eco['ratio']:.2f} FCFA".replace(".", ",") if eco["ratio"] else "–")
        c[2].metric("Coût par animal vendu", fcfa(eco["cout_revient"]) if eco["cout_revient"] else "–")
        if eco["seuil"] is not None:
            st.write(f"**Seuil de rentabilité** : il faut vendre au moins **{eco['seuil']} animal(aux)** au prix "
                     "moyen de vos ventes pour couvrir vos charges.")
        c = st.columns(3)
        c[0].metric("Achats d'animaux (investissement)", fcfa(eco["achats"]))
        c[1].metric("Valeur des animaux morts", fcfa(eco["valeur_morts"]))
        c[2].metric("Variation de la valeur du troupeau", fcfa(eco["variation_valeur"]))
        st.caption("Marge brute = ventes et autres recettes − charges. Les naissances et les morts ne sont pas "
                   "des recettes ni des dépenses : elles changent la valeur du troupeau, comptée à part.")
        ch = s.finances[~s.finances["Poste"].str.startswith("Autre recette")]
        if len(ch):
            st.subheader("Charges par poste")
            st.bar_chart(ch.groupby("Poste")["Montant (FCFA)"].sum())

    # ---------------------------------------------------------- 6. IA
    elif page == PAGES[5]:
        st.title("Intelligence artificielle : le risque de ma région")
        for e, x in cheptel.items():
            rep = reperes[e]
            carte(f"{e} ({rep['portee']})",
                  f"Risque de mortalité estimé par l'IA : <b>{pct(rep['estime'])}</b> · niveau "
                  f"<b>{rep['niveau'].lower()}</b><br>Mortalité publiée par l'EAA {rep['annee']} pour la région : "
                  f"{pct(rep['observe_eaa'])} · mortalité de votre troupeau : {pct(x['mortalite'])}",
                  COULEUR[rep["niveau"]])
        st.subheader("Comment fonctionne le modèle ?")
        st.markdown(
            "- **Données** : Enquête agricole annuelle de l'ANSD et de la DAPSA, 2020 à 2022, 98 observations "
            "région × espèce × année.\n"
            "- **Modèle** : gradient boosting (scikit-learn), appris sur 2020-2021 à partir de l'espèce, de la "
            "région, de la taille moyenne des troupeaux et des taux de natalité, d'exploitation, de "
            "transhumance et d'achat.\n"
            "- **Qualité** : testé sur 2022, il se trompe en moyenne de 3,9 points et explique 64 % des écarts "
            "de mortalité, contre 52 % pour une régression linéaire.\n"
            f"- **Niveaux** : vert jusqu'à {pct(seuils[0])}, orange jusqu'à {pct(seuils[1])}, rouge au-delà "
            "(seuils statistiques, pas des normes vétérinaires).")
        st.warning("Le modèle a appris sur des moyennes régionales : il donne le risque de votre région, pas une "
                   "prédiction exacte pour votre troupeau. Si vos pertes s'en écartent, vous pouvez utiliser les "
                   "vôtres dans « Décision et simulation ».")

    # ---------------------------------------------------------- 7. décision
    elif page == PAGES[6]:
        st.title("Décision et simulation")
        choix = st.radio("Risque utilisé", ["Risque de ma région (IA)", "Mortalité de mon troupeau cette année"],
                         horizontal=True)
        with st.expander("Hypothèses du calcul (modifiables)"):
            urgence = st.slider("Prix d'un animal fragile vendu rapidement (% du prix normal)", 50, 100, 85)
            cout_soin = st.number_input("Coût des soins par animal : vaccin, déparasitage (FCFA)", 0, 100000, 1500, 100)
            effet = st.slider("Part des morts évitées grâce aux soins (%)", 5, 60, 20)
        perte_tot, gain_tot, morts_tot = 0.0, 0.0, 0.0
        for e, x in cheptel.items():
            N = max(x["actuel"], 0)
            if N == 0:
                continue
            risque = reperes[e]["estime"] if choix.startswith("Risque") else x["mortalite"]
            options, meilleure, gain, perte = conseil(N, x["prix"], risque, urgence, cout_soin, effet)
            perte_tot, gain_tot, morts_tot = perte_tot + perte, gain_tot + gain, morts_tot + risque / 100 * N
            texte = ("**Garder le troupeau sans rien changer** : aucune action ne rapporte plus qu'elle ne coûte."
                     if meilleure.startswith("Garder")
                     else f"**{meilleure}** : vous protégez **{fcfa(gain)}** de plus qu'en ne faisant rien.")
            carte(f"{e} : {N} animaux, risque {pct(risque)}",
                  f"Perte possible sans action : <b>{fcfa(perte)}</b>", COULEUR[niveau(risque, seuils)])
            st.markdown("👉 " + texte)
            with st.expander(f"Pourquoi ce conseil ? ({e})"):
                base = options["Garder le troupeau sans action"]
                st.dataframe(pd.DataFrame({"Perte espérée": {k: fcfa(-v) for k, v in options.items()},
                                           "Gain par rapport à « garder »": {k: fcfa(v - base) for k, v in options.items()}}),
                             use_container_width=True)
                st.caption(f"Vendre un animal fragile est intéressant au-dessus de {fcfa(x['prix'] * (1 - risque / 100))}"
                           f" ; soigner est rentable si le risque dépasse {pct(cout_soin / (x['prix'] * effet / 100) * 100)}.")
        st.subheader("Bilan")
        c = st.columns(3)
        c[0].metric("Marge brute de l'année", fcfa(eco["marge"]))
        c[1].metric("Pertes possibles sans action", fcfa(perte_tot))
        c[2].metric("Gain des décisions conseillées", fcfa(gain_tot))
        c = st.columns(2)
        c[0].metric("Résultat si je ne fais rien", fcfa(eco["marge"] - perte_tot))
        c[1].metric("Résultat avec les décisions conseillées", fcfa(eco["marge"] - perte_tot + gain_tot))
        st.caption("Résultat = marge brute − valeur des animaux qui pourraient mourir (perte de patrimoine, pas "
                   "une dépense).")
        st.subheader("Et si la mortalité baissait ?")
        st.dataframe(pd.DataFrame([{"Baisse de la mortalité": f"{b} %",
                                    "Animaux sauvés": f"{morts_tot * b / 100:.1f}".replace(".", ","),
                                    "Valeur des pertes évitées": fcfa(perte_tot * b / 100)} for b in (10, 20, 30)]),
                     hide_index=True, use_container_width=True)
        st.caption("Le conseil est indicatif : la décision appartient à l'éleveur. Pour la santé des animaux, "
                   "consultez un vétérinaire ou l'agent d'élevage.")

    # ---------------------------------------------------------- 8. rapport
    else:
        st.title("Rapport de l'exploitation")
        lignes = [f"# Rapport ElevIA Sénégal : {s.profil['nom']}",
                  f"Éleveur : {s.profil['eleveur'] or '–'} · Région : {region.title()} · Système : "
                  f"{s.profil['systeme']} · Année : {s.profil['annee']}", "", "## Performance technique"]
        for e, x in cheptel.items():
            lignes.append(f"- {e} : {x['n0']} animaux en début d'année, {x['actuel']} aujourd'hui ; mortalité "
                          f"{pct(x['mortalite'])} (région, IA : {pct(reperes[e]['estime'])}) ; natalité "
                          f"{pct(x['natalite'])} ; exploitation {pct(x['exploitation'])}.")
        lignes += ["", "## Performance économique",
                   f"- Produit : {fcfa(eco['produit'])} ; charges : {fcfa(eco['charges'])} ; marge brute : "
                   f"{fcfa(eco['marge'])} ; taux de marge : {pct(eco['taux'])}.",
                   f"- Valeur des animaux morts : {fcfa(eco['valeur_morts'])} ; variation de la valeur du troupeau : "
                   f"{fcfa(eco['variation_valeur'])}.", "", "## Décisions conseillées (risque de la région)"]
        for e, x in cheptel.items():
            if x["actuel"] > 0:
                _, meilleure, gain, perte = conseil(x["actuel"], x["prix"], reperes[e]["estime"], 85, 1500, 20)
                lignes.append(f"- {e} : {meilleure.lower()} ; perte possible sans action {fcfa(perte)} ; gain "
                              f"{fcfa(gain)}.")
        lignes += ["", "Le risque de la région est un repère calculé par l'IA sur l'EAA (ANSD/DAPSA), pas une "
                   "prédiction exacte pour le troupeau. Conseil indicatif."]
        rapport = "\n".join(lignes)
        st.markdown(rapport)
        c1, c2 = st.columns(2)
        c1.download_button("📄 Télécharger le rapport", rapport, "rapport_elevia.md", "text/markdown")
        c2.download_button("📋 Télécharger le registre (CSV)", s.evenements.to_csv(index=False).encode("utf-8"),
                           "registre_cheptel.csv", "text/csv")


if __name__ == "__main__":
    main()
