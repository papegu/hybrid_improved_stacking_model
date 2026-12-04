
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

items = [
("COMMENTAIRE MAJEUR 1 — Taille et cohérence de l’échantillon (Section 3.1)",
"Préciser la différence entre les 294 observations zone-année (14 régions × 21 années) et les 4 116 enregistrements mentionnés dans le manuscrit. Décrire la structure réelle des données, l’origine des lignes supplémentaires et toute opération éventuelle d’expansion, d’interpolation ou d’augmentation. Harmoniser les effectifs dans le texte, les tableaux et les figures.",
"Réponse proposée : Nous remercions le reviewer d’avoir relevé cette incohérence. Nous allons clarifier la structure du jeu de données en distinguant explicitement les 294 unités statistiques région-année de la représentation tabulaire comportant plusieurs variables explicatives. Nous vérifierons l’origine exacte du nombre 4 116 dans le pipeline de préparation et préciserons s’il correspond à des valeurs de variables, à des lignes après transformation ou à un autre niveau d’agrégation. Les effectifs seront harmonisés dans toutes les sections, tableaux et figures. Aucune augmentation artificielle ne sera revendiquée sans preuve issue du pipeline."),

("COMMENTAIRE MAJEUR 2 — Correction des fuites de données (Sections 6, 7.2 et Annexe A)",
"Documenter précisément le traitement des variables dérivées de la cible (yield_kg_ha, yield_t_ha, anomaly, anomaly_pct et yield_ma3), ainsi que les anomalies, moyennes mobiles, références régionales et variables retardées. Démontrer que chaque prédicteur est calculé uniquement à partir d’informations disponibles avant la date de prévision.",
"Réponse proposée : Nous sommes d’accord sur l’importance de cette vérification. Nous détaillerons le protocole anti-fuite, en indiquant pour chaque variable sa formule, sa fenêtre temporelle et sa disponibilité au moment de la prévision. Les variables contemporaines dérivées du rendement cible seront exclues des entrées au temps de prédiction. Les variables historiques retardées ne seront conservées que si leur calcul utilise exclusivement des années antérieures. Nous ajouterons un tableau de traçabilité des variables et décrirons les contrôles effectués sur les données d’entraînement, de validation et de test."),

("COMMENTAIRE MAJEUR 3 — Pertinence des architectures temporelles avec T = 4 (Section 4)",
"Justifier l’utilisation de TimesNet, FEDformerLite et TimeMixer avec une séquence de quatre années. Comparer ces modèles à des méthodes plus simples (régression autorégressive, Ridge, Random Forest et XGBoost), en utilisant les mêmes échantillons d’entraînement et de validation.",
"Réponse proposée : Nous reconnaissons que T = 4 limite la quantité d’information temporelle disponible et ne permet pas de tirer pleinement parti de certaines architectures conçues pour des séquences plus longues. Nous reformulerons leur rôle comme une comparaison exploratoire de modèles temporels sous contrainte de données. Nous présenterons les comparaisons avec les méthodes classiques sur des partitions identiques et préciserons les limites d’interprétation liées à la courte fenêtre temporelle. Les conclusions seront ajustées en fonction des performances corrigées effectivement obtenues."),

("COMMENTAIRE MAJEUR 4 — Jeu de données indien synthétique et validation externe (Section 7.12)",
"Ne plus présenter les données indiennes synthétiques comme une validation externe empirique ou une validation inter-pays. Les désigner comme une simulation contrôlée et documenter les équations, paramètres, distributions, procédures de randomisation et statistiques. Indiquer clairement qu’une validation empirique sur des données indiennes réelles reste nécessaire.",
"Réponse proposée : Nous acceptons cette remarque. Nous remplacerons les expressions « external validation » et « cross-country validation » par « controlled synthetic simulation » ou « synthetic scenario experiment », selon le contexte. Nous préciserons que les observations indiennes sont générées artificiellement et ne constituent pas des mesures agricoles indépendantes. La méthode de génération sera documentée avec ses équations, paramètres, distributions et graines aléatoires, dans la mesure où ces éléments sont disponibles dans le code expérimental. Nous ajouterons explicitement qu’une validation sur des données indiennes observées constitue une perspective de recherche et non un résultat établi par cette expérience."),

("COMMENTAIRE MAJEUR 5 — Description des données sénégalaises (Section 3)",
"Compléter la description des sources ERA5-Land, MODIS et ISRIC SoilGrids : résolution spatiale, agrégation temporelle, extraction, contrôle qualité, valeurs manquantes et correspondance géographique avec les 14 régions. Décrire également la saison du mil et les fenêtres temporelles utilisées pour les précipitations, températures et indices de végétation.",
"Réponse proposée : Nous allons enrichir la Section 3 par un tableau décrivant chaque source, sa résolution native, ses variables, sa couverture temporelle et son traitement. Nous expliquerons la procédure d’extraction et d’agrégation des pixels à l’échelle des régions administratives, ainsi que les contrôles qualité et le traitement des valeurs manquantes. Les fenêtres temporelles et les périodes correspondant au cycle cultural du mil seront précisées. Les détails qui ne peuvent pas être vérifiés à partir des métadonnées ou du code seront signalés comme limites plutôt que supposés."),

("COMMENTAIRE MAJEUR 6 — Incohérences entre les résultats des modèles (Sections 7.3–7.6 et 7.12)",
"Réconcilier les résultats de l’étude d’ablation (R² individuels de 0,545 à 0,687 contre 0,351 pour l’ensemble) et les résultats du méta-apprenant (Ridge R² = 0,518 contre MLP R² = 0,504). Distinguer les configurations, jeux de données, partitions et procédures d’entraînement. Vérifier la reproductibilité de toutes les métriques.",
"Réponse proposée : Nous remercions le reviewer pour cette observation. Nous allons auditer les scripts, fichiers de résultats et configurations afin d’associer chaque métrique à son jeu de données, sa partition, son prétraitement et son modèle exact. Nous distinguerons clairement les expériences d’ablation, les résultats principaux et les simulations synthétiques. Les tableaux et le texte seront corrigés pour éviter toute comparaison entre configurations non équivalentes. Nous réviserons également les conclusions afin qu’elles reflètent les résultats vérifiés, y compris lorsque les modèles classiques obtiennent de meilleures performances."),

("COMMENTAIRE MAJEUR 7 — Validation et généralisation spatiale (Sections 6 et 7.10)",
"Discuter plus rigoureusement les R² négatifs observés sur certains plis spatiaux et les difficultés de transfert vers des régions non vues. Si les données et le protocole le permettent, compléter l’évaluation par une validation spatialement indépendante ou leave-one-region-out.",
"Réponse proposée : Nous intégrerons une discussion spécifique sur les résultats négatifs des plis spatiaux. Ceux-ci indiquent que les performances obtenues en validation temporelle ne garantissent pas une généralisation fiable vers des régions absentes de l’apprentissage. Nous préciserons les limites de transférabilité géographique et éviterons de présenter le modèle comme opérationnel dans toute région sans validation indépendante. Une validation leave-one-region-out sera ajoutée uniquement si elle peut être exécutée de manière cohérente avec les données disponibles ; sinon, elle sera identifiée comme une analyse complémentaire nécessaire."),

("COMMENTAIRE MAJEUR 8 — Justification des tests statistiques (Sections 7.7 et 7.12.4)",
"Justifier les hypothèses du test t apparié compte tenu de la structure spatiale et temporelle des observations. Interpréter prudemment p = 0,037 pour l’expérience synthétique. Envisager des intervalles de confiance bootstrap avec rééchantillonnage par région ou État.",
"Réponse proposée : Nous allons préciser l’unité statistique utilisée pour les tests, la construction des paires et les hypothèses nécessaires à l’interprétation du test t apparié. Nous reconnaîtrons que la dépendance spatiale et temporelle peut limiter l’indépendance des erreurs. La valeur p = 0,037 issue de la simulation synthétique sera interprétée avec prudence et ne sera pas présentée comme une preuve de supériorité générale. Lorsque les prédictions par région permettent un rééchantillonnage pertinent, nous ajouterons des intervalles de confiance bootstrap au niveau régional ; à défaut, cette limite sera explicitement mentionnée."),

("COMMENTAIRE MAJEUR 9 — Importance des variables et interprétation SHAP (Section 7.9)",
"Expliquer le calcul des valeurs SHAP à partir du tenseur temporel et le traitement des variables corrélées. Distinguer les variables de rendement historiques des variables contemporaines dérivées de la cible et confirmer que l’analyse utilise uniquement des caractéristiques sans fuite.",
"Réponse proposée : Nous détaillerons la représentation fournie à l’outil SHAP, l’unité d’analyse et la manière dont les dimensions temporelles et les variables sont traitées. Nous préciserons que l’interprétation est réalisée sur les caractéristiques retenues après l’audit anti-fuite. Les variables mathématiquement liées ou fortement corrélées seront discutées comme un facteur pouvant répartir ou rendre instables les contributions SHAP individuelles. Nous éviterons d’interpréter ces contributions comme des effets causaux indépendants."),

("COMMENTAIRE MAJEUR 10 — Pertinence opérationnelle pour l’agriculture de précision",
"Expliquer à quel moment de la saison les prévisions peuvent être produites, quelles variables sont disponibles à cette date et comment les résultats peuvent guider les décisions. Ajouter un exemple concret d’utilisation pour la planification agricole, la sécurité alimentaire ou le conseil agricole.",
"Réponse proposée : Nous renforcerons la discussion sur le calendrier opérationnel de prévision. Nous préciserons les variables effectivement disponibles à chaque date de prévision et distinguerons les données observées en cours de saison des informations qui ne sont disponibles qu’après récolte. Nous ajouterons un scénario illustratif montrant comment une prévision régionale, accompagnée de son incertitude, pourrait contribuer au ciblage des dispositifs de conseil, à l’anticipation des besoins alimentaires ou à la planification des interventions. Cet exemple sera présenté comme une illustration d’usage et non comme une intervention déjà évaluée sur le terrain."),

("COMMENTAIRE MAJEUR 11 — Place de la provenance blockchain (Sections 2.1 et Annexe B)",
"Justifier l’intérêt pratique de la couche de provenance inspirée de la blockchain et en démontrer les bénéfices, ou réduire substantiellement cette partie pour recentrer l’article sur la prévision des rendements.",
"Réponse proposée : Nous convenons que la provenance des données ne doit pas détourner l’attention de la contribution principale. Nous allons réduire la place accordée à cette couche et la présenter comme un mécanisme complémentaire de traçabilité et d’intégrité, distinct du modèle prédictif. Les fonctions de hachage SHA-256 et de signature HMAC seront décrites brièvement. Nous éviterons toute affirmation de gain opérationnel ou de performance qui ne serait pas étayée par une évaluation quantitative."),

("COMMENTAIRE MAJEUR 12 — Complexité, reproductibilité et efficacité computationnelle",
"Fournir les caractéristiques matérielles, les ressources de calcul, le nombre de paramètres, les temps d’entraînement par modèle et la mémoire utilisée. Vérifier l’accès au code source et aux données originales dans un dépôt pérenne.",
"Réponse proposée : Nous compléterons la section de reproductibilité avec l’environnement logiciel et matériel réellement utilisé, les ressources disponibles, ainsi que les temps d’exécution mesurés séparément pour les principales étapes et architectures. Les nombres de paramètres et les besoins mémoire seront ajoutés lorsqu’ils auront été extraits des modèles et des journaux d’exécution. Nous vérifierons également les liens du dépôt, la disponibilité des scripts, les instructions d’exécution et les données partageables. Nous ne conserverons l’estimation de 2–3 minutes que si elle est confirmée par une mesure reproductible et clairement contextualisée."),

("COMMENTAIRE MINEUR 1 — Résumé : données sénégalaises et données indiennes synthétiques",
"Réviser le résumé afin de distinguer les observations réelles du Sénégal des données indiennes synthétiques et supprimer la qualification de validation externe pour ces dernières.",
"Réponse proposée : Le résumé sera reformulé pour identifier explicitement le jeu sénégalais comme source des observations empiriques et l’expérience indienne comme simulation synthétique contrôlée. Toute formulation laissant entendre une validation externe empirique sera supprimée."),

("COMMENTAIRE MINEUR 2 — Introduction trop détaillée",
"Raccourcir l’introduction et mieux cibler le manque scientifique, les hypothèses et les objectifs spécifiques de l’étude.",
"Réponse proposée : Nous allons condenser les développements généraux et réorganiser l’introduction autour du contexte de prévision du rendement du mil au Sénégal, des limites des travaux existants, de la question scientifique, des hypothèses et des contributions vérifiables de l’étude."),

("COMMENTAIRE MINEUR 3 — Justification des architectures temporelles",
"Ajouter des références et expliquer plus clairement pourquoi TimesNet, FEDformerLite et TimeMixer sont étudiés dans le contexte de séries agricoles annuelles.",
"Réponse proposée : Nous renforcerons les références associées aux trois architectures et expliquerons leur intérêt potentiel pour la modélisation des dépendances temporelles. Nous préciserons toutefois que la longueur T = 4 constitue une contrainte importante et que l’expérience doit être interprétée comme une comparaison exploratoire, non comme une démonstration de leur pleine capacité."),

("COMMENTAIRE MINEUR 4 — Description mathématique de FEDformerLite",
"Fournir une description mathématique complète de FEDformerLite et préciser ses différences par rapport au FEDformer original.",
"Réponse proposée : Nous ajouterons une description des opérations effectivement implémentées dans notre variante, notamment la transformation de Fourier réelle, la sélection des modes fréquentiels, les projections apprises et la reconstruction temporelle. Nous distinguerons explicitement cette implémentation simplifiée de l’architecture FEDformer originale et éviterons de lui attribuer des composants qui ne figurent pas dans le code utilisé."),

("COMMENTAIRE MINEUR 5 — Noms, unités et définitions des variables",
"Standardiser les noms, unités et définitions des variables, en particulier yield_kg_ha et yield_t_ha.",
"Réponse proposée : Nous ajouterons ou réviserons un tableau de dictionnaire des variables indiquant le nom exact, la définition, l’unité, la période de disponibilité et le rôle dans le modèle. Les conversions entre kg/ha et t/ha seront vérifiées et appliquées de manière cohérente dans le texte, les tableaux, les figures et le code."),

("COMMENTAIRE MINEUR 6 — Cohérence des tableaux 1 à 5",
"Vérifier les valeurs numériques, les unités et les effectifs des tableaux 1 à 5. Expliquer les différences de coefficients de corrélation pour certaines variables entre les tableaux 3 et 5.",
"Réponse proposée : Nous effectuerons une vérification croisée des tableaux à partir des sorties expérimentales. Les effectifs, unités, arrondis et définitions des variables seront harmonisés. Nous préciserons si les corrélations diffèrent en raison de sous-échantillons, de périodes, de traitements ou de méthodes de calcul distincts ; si aucune différence méthodologique ne les justifie, les valeurs seront corrigées."),

("COMMENTAIRE MINEUR 7 — Contribution de la classification good_year",
"Clarifier la fonction de la classification good_year dans les architectures de base et son apport réel à la performance finale de régression.",
"Réponse proposée : Nous décrirons le rôle exact de la tête de classification good_year, la cible utilisée pour son apprentissage et la manière dont sa sortie intervient — ou non — dans la prédiction du rendement. Si elle ne contribue pas directement au résultat final de régression, nous le dirons explicitement et ajusterons la présentation afin de ne pas exagérer son rôle."),

("COMMENTAIRE MINEUR 8 — Nombre et redondance des figures",
"Réduire ou regrouper les figures exploratoires qui présentent des informations similaires.",
"Réponse proposée : Nous allons réexaminer l’ensemble des figures, regrouper les visualisations redondantes et déplacer les analyses secondaires vers les annexes lorsque cela améliore la lisibilité. Les figures conservées seront reliées à un résultat ou à une question scientifique précise."),

("COMMENTAIRE MINEUR 9 — Comparaison avec les travaux récents",
"Élargir la discussion par une comparaison équilibrée avec les travaux récents sur la prévision du rendement du mil, la télédétection agricole et l’apprentissage automatique en zones semi-arides.",
"Réponse proposée : Nous enrichirons la discussion avec des études récentes et directement comparables. La comparaison portera sur les données, les échelles spatiales et temporelles, les variables, les protocoles de validation et les métriques. Nous éviterons les comparaisons directes lorsque les protocoles ou les jeux de données ne sont pas équivalents."),

("COMMENTAIRE MINEUR 10 — Conclusions sur la supériorité du stacking",
"Éviter les affirmations générales de supériorité du stacking hybride si les résultats sénégalais corrigés montrent de meilleures performances pour XGBoost.",
"Réponse proposée : Nous réviserons la conclusion pour refléter fidèlement les performances après correction des fuites de données. Si XGBoost obtient les meilleurs résultats sur l’évaluation sénégalaise considérée, nous le reconnaîtrons explicitement. La contribution du stacking sera présentée de manière nuancée, en fonction des configurations et des résultats qui sont effectivement soutenus par les expériences."),

("COMMENTAIRE MINEUR 11 — Qualité de la langue anglaise et des équations",
"Procéder à une révision linguistique et vérifier la mise en forme des expressions mathématiques, indices, exposants et équations.",
"Réponse proposée : Nous effectuerons une révision complète de l’anglais scientifique et une vérification technique des équations, symboles, indices, exposants et renvois. Les notations seront uniformisées entre le corps du texte, les tableaux et les annexes."),

("COMMENTAIRE MINEUR 12 — Références bibliographiques",
"Vérifier l’exhaustivité, la cohérence du format et la pertinence des références, en s’assurant que chaque citation soutient effectivement l’affirmation associée.",
"Réponse proposée : Nous vérifierons chaque référence dans la bibliographie et dans le texte : exactitude des auteurs, titre, année, revue, volume, pages et DOI lorsqu’il existe. Les références non pertinentes ou insuffisamment liées aux affirmations seront remplacées ou supprimées, et le style bibliographique sera uniformisé.")
]


# =====================================================
# CRÉATION DU DOCUMENT WORD
# =====================================================

doc = Document()

# Configuration de la page en paysage
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width

sec.top_margin = Inches(0.55)
sec.bottom_margin = Inches(0.55)
sec.left_margin = Inches(0.55)
sec.right_margin = Inches(0.55)

# Style général
styles = doc.styles
styles["Normal"].font.name = "Arial"
styles["Normal"].font.size = Pt(8.5)
styles["Normal"].paragraph_format.space_after = Pt(3)

# =====================================================
# TITRE
# =====================================================

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

r = title.add_run("TABLEAU DE RÉPONSES AUX ÉVALUATEURS")
r.bold = True
r.font.name = "Arial"
r.font.size = Pt(16)
r.font.color.rgb = RGBColor(31, 78, 121)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

rr = p.add_run(
    "Manuscrit : An Applied Deep Temporal Ensemble System for Millet Yield Forecasting in the AgriFood Value Chain"
)
rr.italic = True
rr.font.size = Pt(9)

p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(8)

rr = p.add_run(
    "Document de travail — les réponses ci-dessous sont des propositions à adapter "
    "après intégration et vérification effective des modifications dans le manuscrit et les résultats."
)
rr.bold = True
rr.font.size = Pt(8.5)

# =====================================================
# CRÉATION DU TABLEAU À DEUX COLONNES
# =====================================================

table = doc.add_table(rows=1, cols=2)
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.autofit = False

table.columns[0].width = Inches(4.35)
table.columns[1].width = Inches(6.15)

# En-têtes
hdr = table.rows[0].cells

hdr[0].width = Inches(4.35)
hdr[1].width = Inches(6.15)

for cell, texte in zip(
    hdr,
    [
        "RÉVISIONS DEMANDÉES PAR LE REVIEWER",
        "RÉPONSES PROPOSÉES DES AUTEURS"
    ]
):
    cell.text = texte
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    for para in cell.paragraphs:
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER

        for run in para.runs:
            run.bold = True
            run.font.name = "Arial"
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(255, 255, 255)

    tcPr = cell._tc.get_or_add_tcPr()

    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "1F4E79")
    tcPr.append(shd)


# =====================================================
# AJOUT DES 24 COMMENTAIRES ET RÉPONSES
# CORRECTION : CHAQUE ÉLÉMENT CONTIENT 3 VALEURS
# =====================================================

for titre_commentaire, revision, reponse in items:

    cells = table.add_row().cells

    cells[0].width = Inches(4.35)
    cells[1].width = Inches(6.15)

    # Colonne 1 : titre du commentaire et révision demandée
    cells[0].text = titre_commentaire + "\n\n" + revision

    # Colonne 2 : réponse proposée
    cells[1].text = reponse

    for idx, cell in enumerate(cells):

        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP

        for para in cell.paragraphs:

            para.paragraph_format.space_after = Pt(4)
            para.paragraph_format.line_spacing = 1.0

            for run in para.runs:

                run.font.name = "Arial"
                run.font.size = Pt(8)

                if idx == 0 and run.text.startswith("COMMENTAIRE"):
                    run.bold = True
                    run.font.color.rgb = RGBColor(31, 78, 121)

        # Couleur de fond de la première colonne
        tcPr = cell._tc.get_or_add_tcPr()

        if idx == 0:

            shd = OxmlElement("w:shd")
            shd.set(qn("w:fill"), "EAF1F8")
            tcPr.append(shd)


# =====================================================
# RÉPÉTER L'EN-TÊTE SUR CHAQUE PAGE
# =====================================================

trPr = table.rows[0]._tr.get_or_add_trPr()

tblHeader = OxmlElement("w:tblHeader")
tblHeader.set(qn("w:val"), "true")

trPr.append(tblHeader)


# =====================================================
# BORDURES DU TABLEAU
# =====================================================

tbl = table._tbl
tblPr = tbl.tblPr

borders = OxmlElement("w:tblBorders")

for edge in (
    "top",
    "left",
    "bottom",
    "right",
    "insideH",
    "insideV"
):

    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), "4")
    el.set(qn("w:color"), "B7C9D6")

    borders.append(el)

tblPr.append(borders)


# =====================================================
# PIED DE PAGE AVEC NUMÉRO DE PAGE
# =====================================================

for section in doc.sections:

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run = footer.add_run(
        "Réponses aux évaluateurs — Document de travail | Page "
    )

    run.font.name = "Arial"
    run.font.size = Pt(8)

    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")

    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"

    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")

    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)


# =====================================================
# ENREGISTREMENT DU FICHIER WORD
# =====================================================

out = "Tableau_revisions_reponses_reviewer.docx"

doc.save(out)

print("Document Word créé avec succès :", out)
print("Nombre de commentaires traités :", len(items))
