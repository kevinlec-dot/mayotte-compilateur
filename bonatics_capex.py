# Bonatics CAPEX - Module IA de Calculs d'Investissements
# Complementaire a IDEPHI Mayotte pour l'analyse financiere CAPEX
# Calculs, estimations ML et conseils automatises

import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

logger = logging.getLogger(__name__)


# === ENUMERATIONS ===

class CapexCategorie(Enum):
    """Categories d'investissements CAPEX."""
    EQUIPEMENT = "equipement"
    INFRASTRUCTURE = "infrastructure"
    LOGICIEL = "logiciel"
    FORMATION = "formation"
    RECHERCHE_DEVELOPPEMENT = "recherche_developpement"
    VEHICULE = "vehicule"
    AMENAGEMENT = "amenagement"


class ConseilPriorite(Enum):
    """Niveaux de priorite des conseils."""
    CRITIQUE = 4
    IMPORTANT = 3
    SUGGESTION = 2
    INFORMATION = 1


# === MODELES DE DONNEES ===

@dataclass
class CapexItem:
    """Represente un poste d'investissement CAPEX."""
    id: str
    nom: str
    categorie: CapexCategorie
    montant: float
    duree_amortissement_annees: int
    date_acquisition: datetime
    description: str
    fournisseur: str = ""
    subventionne: bool = False
    taux_subvention: float = 0.0

    def montant_net(self) -> float:
        """Montant apres deduction des subventions."""
        if self.subventionne:
            return self.montant * (1 - self.taux_subvention)
        return self.montant

    def amortissement_annuel(self) -> float:
        """Amortissement lineaire annuel."""
        if self.duree_amortissement_annees > 0:
            return self.montant / self.duree_amortissement_annees
        return 0.0


@dataclass
class CapexPlan:
    """Plan CAPEX global d'un projet."""
    project_id: str
    items: List[CapexItem]
    taux_actualisation: float = 0.05
    revenus_annuels_prevus: float = 0.0
    couts_exploitation_annuels: float = 0.0
    duree_analyse_annees: int = 5


# === MOTEUR DE CALCULS FINANCIERS ===

class BonaticsCapexEngine:
    """Moteur de calculs financiers CAPEX."""

    def calculer_capex_total(self, plan: CapexPlan) -> Dict:
        """Calcule le CAPEX total avec ventilation par categorie."""
        par_categorie: Dict[str, float] = {}
        total = 0.0
        total_net = 0.0

        for item in plan.items:
            cat = item.categorie.value
            par_categorie[cat] = par_categorie.get(cat, 0.0) + item.montant
            total += item.montant
            total_net += item.montant_net()

        return {
            'total': total,
            'total_net': total_net,
            'par_categorie': par_categorie,
            'nombre_items': len(plan.items)
        }

    def calculer_amortissements(self, plan: CapexPlan) -> List[Dict]:
        """Calcule l'amortissement de chaque poste CAPEX."""
        amortissements = []
        for item in plan.items:
            amortissements.append({
                'nom': item.nom,
                'montant': item.montant,
                'duree': item.duree_amortissement_annees,
                'amortissement_annuel': item.amortissement_annuel(),
                'categorie': item.categorie.value
            })
        return amortissements

    def calculer_tableau_amortissement_annuel(self, plan: CapexPlan) -> Dict[int, float]:
        """Tableau d'amortissement total par annee."""
        tableau: Dict[int, float] = {}
        for annee in range(1, plan.duree_analyse_annees + 1):
            total_annee = 0.0
            for item in plan.items:
                if annee <= item.duree_amortissement_annees:
                    total_annee += item.amortissement_annuel()
            tableau[annee] = total_annee
        return tableau

    def calculer_opex_estime(self, plan: CapexPlan) -> Dict:
        """Estime l'OPEX a partir des postes CAPEX."""
        montant_equip = sum(
            i.montant for i in plan.items
            if i.categorie in (CapexCategorie.EQUIPEMENT, CapexCategorie.INFRASTRUCTURE)
        )
        montant_logiciel = sum(
            i.montant for i in plan.items if i.categorie == CapexCategorie.LOGICIEL
        )
        montant_formation = sum(
            i.montant for i in plan.items if i.categorie == CapexCategorie.FORMATION
        )

        maintenance = montant_equip * 0.05
        licences = montant_logiciel * 0.20
        formation_continue = montant_formation * 0.10

        return {
            'maintenance': maintenance,
            'licences': licences,
            'formation_continue': formation_continue,
            'total_opex_annuel': maintenance + licences + formation_continue
        }

    def calculer_flux_tresorerie(self, plan: CapexPlan) -> List[Dict]:
        """Genere le tableau des flux de tresorerie."""
        capex_total = sum(item.montant_net() for item in plan.items)
        amort_annuel = self.calculer_tableau_amortissement_annuel(plan)
        flux = []
        cumule = 0.0

        for annee in range(0, plan.duree_analyse_annees + 1):
            if annee == 0:
                investissement = -capex_total
                revenus = 0.0
                couts = 0.0
                amort = 0.0
            else:
                investissement = 0.0
                revenus = plan.revenus_annuels_prevus
                couts = plan.couts_exploitation_annuels
                amort = amort_annuel.get(annee, 0.0)

            flux_net = investissement + revenus - couts
            cumule += flux_net

            flux.append({
                'annee': annee,
                'investissement': investissement,
                'revenus': revenus,
                'couts_exploitation': couts,
                'amortissement': amort,
                'flux_net': flux_net,
                'flux_cumule': cumule
            })

        return flux

    def calculer_van(self, plan: CapexPlan) -> float:
        """Calcule la Valeur Actuelle Nette (VAN/NPV)."""
        flux = self.calculer_flux_tresorerie(plan)
        van = 0.0
        for f in flux:
            van += f['flux_net'] / ((1 + plan.taux_actualisation) ** f['annee'])
        return van

    def _van_avec_taux(self, plan: CapexPlan, taux: float) -> float:
        """VAN calculee avec un taux specifique (pour le calcul du TRI)."""
        flux = self.calculer_flux_tresorerie(plan)
        van = 0.0
        for f in flux:
            diviseur = (1 + taux) ** f['annee']
            if diviseur != 0:
                van += f['flux_net'] / diviseur
        return van

    def calculer_tri(self, plan: CapexPlan) -> float:
        """Calcule le Taux de Rendement Interne (TRI/IRR) par dichotomie."""
        low = -0.5
        high = 2.0

        for _ in range(200):
            mid = (low + high) / 2
            van_mid = self._van_avec_taux(plan, mid)

            if abs(van_mid) < 0.01:
                return mid
            if van_mid > 0:
                low = mid
            else:
                high = mid

        return (low + high) / 2

    def calculer_roi(self, plan: CapexPlan) -> float:
        """Calcule le Retour sur Investissement (ROI) en pourcentage."""
        capex_total = sum(item.montant_net() for item in plan.items)
        if capex_total == 0:
            return 0.0

        total_revenus = plan.revenus_annuels_prevus * plan.duree_analyse_annees
        total_couts = plan.couts_exploitation_annuels * plan.duree_analyse_annees

        return ((total_revenus - total_couts - capex_total) / capex_total) * 100

    def calculer_delai_recuperation(self, plan: CapexPlan) -> float:
        """Calcule le delai de recuperation (payback) en annees."""
        flux = self.calculer_flux_tresorerie(plan)

        for i, f in enumerate(flux):
            if f['flux_cumule'] >= 0 and i > 0:
                # Interpolation lineaire entre l'annee precedente et celle-ci
                prev = flux[i - 1]
                if f['flux_net'] != 0:
                    fraction = -prev['flux_cumule'] / f['flux_net']
                    return (i - 1) + fraction
                return float(i)

        return float(plan.duree_analyse_annees)

    def calculer_ratio_capex_opex(self, plan: CapexPlan) -> float:
        """Calcule le ratio CAPEX / OPEX."""
        capex_total = sum(item.montant_net() for item in plan.items)
        opex = self.calculer_opex_estime(plan)
        if opex['total_opex_annuel'] == 0:
            return 0.0
        return capex_total / opex['total_opex_annuel']

    def generer_synthese_financiere(self, plan: CapexPlan) -> Dict:
        """Genere une synthese financiere complete."""
        return {
            'capex': self.calculer_capex_total(plan),
            'opex_estime': self.calculer_opex_estime(plan),
            'van': self.calculer_van(plan),
            'tri': self.calculer_tri(plan),
            'roi': self.calculer_roi(plan),
            'delai_recuperation': self.calculer_delai_recuperation(plan),
            'ratio_capex_opex': self.calculer_ratio_capex_opex(plan),
            'flux_tresorerie': self.calculer_flux_tresorerie(plan),
            'amortissements': self.calculer_amortissements(plan)
        }


# === ESTIMATEUR IA (MACHINE LEARNING) ===

class BonaticsEstimateur:
    """Estimateur IA base sur le Machine Learning pour les projections CAPEX."""

    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=80, random_state=42)
        self.is_trained = False
        self.secteurs_map = {
            'energies_renouvelables': 0,
            'construction_durable': 1,
            'numerique': 2,
            'formation': 3,
            'urbanisme': 4
        }
        self._donnees_reference = self._charger_donnees_reference()
        self.entrainer_modele()

    def _charger_donnees_reference(self) -> pd.DataFrame:
        """Charge les donnees de reference typiques France 2030 / Mayotte."""
        data = {
            'secteur': [0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4],
            'budget_total': [
                150000, 120000, 200000,
                180000, 100000, 160000,
                80000, 130000,
                60000, 90000,
                170000, 140000
            ],
            'duree_mois': [
                18, 12, 24,
                24, 12, 18,
                12, 18,
                6, 12,
                24, 18
            ],
            'taille_equipe': [
                5, 3, 7,
                8, 4, 6,
                3, 5,
                2, 4,
                6, 5
            ],
            'ratio_capex': [
                0.70, 0.65, 0.75,
                0.80, 0.72, 0.78,
                0.45, 0.50,
                0.40, 0.42,
                0.68, 0.62
            ]
        }
        return pd.DataFrame(data)

    def entrainer_modele(self):
        """Entraine le modele sur les donnees de reference."""
        df = self._donnees_reference
        X = df[['secteur', 'budget_total', 'duree_mois', 'taille_equipe']]
        y = df['ratio_capex']

        self.model.fit(X, y)
        self.is_trained = True
        logger.info("Modele Bonatics Estimateur entraine avec succes")

    def estimer_budget_capex(self, budget_total: float, secteur: str,
                             duree_mois: int, taille_equipe: int) -> Dict:
        """Estime le budget CAPEX optimal pour un projet."""
        secteur_code = self.secteurs_map.get(secteur, 0)

        X_pred = pd.DataFrame([{
            'secteur': secteur_code,
            'budget_total': budget_total,
            'duree_mois': duree_mois,
            'taille_equipe': taille_equipe
        }])

        ratio = self.model.predict(X_pred)[0]
        ratio = np.clip(ratio, 0.3, 0.9)

        capex_estime = budget_total * ratio

        # Intervalle de confiance base sur les predictions individuelles des arbres
        predictions = [tree.predict(X_pred.values)[0] for tree in self.model.estimators_]
        std = np.std(predictions)
        low = max(0.3, ratio - 1.96 * std)
        high = min(0.9, ratio + 1.96 * std)

        if std < 0.05:
            fiabilite = "haute"
        elif std < 0.10:
            fiabilite = "moyenne"
        else:
            fiabilite = "faible"

        return {
            'capex_estime': capex_estime,
            'ratio_capex': ratio,
            'intervalle_confiance': (budget_total * low, budget_total * high),
            'fiabilite': fiabilite
        }

    def estimer_risque_depassement(self, plan: CapexPlan) -> Dict:
        """Estime le risque de depassement budgetaire."""
        capex_total = sum(item.montant for item in plan.items)
        facteurs = []
        score_risque = 0.0

        # Facteur 1 : Nombre d'items (complexite)
        if len(plan.items) > 8:
            score_risque += 15
            facteurs.append("Nombre eleve de postes d'investissement (complexite)")

        # Facteur 2 : Concentration sur une categorie
        categories = {}
        for item in plan.items:
            cat = item.categorie.value
            categories[cat] = categories.get(cat, 0) + item.montant
        if categories:
            max_ratio = max(categories.values()) / capex_total
            if max_ratio > 0.6:
                score_risque += 20
                facteurs.append("Forte concentration sur une seule categorie")

        # Facteur 3 : Duree d'amortissement courte
        durees = [item.duree_amortissement_annees for item in plan.items]
        if durees and np.mean(durees) < 3:
            score_risque += 10
            facteurs.append("Durees d'amortissement courtes (renouvellement frequent)")

        # Facteur 4 : Faible taux de subvention
        items_sub = [item for item in plan.items if item.subventionne]
        if len(items_sub) < len(plan.items) * 0.3:
            score_risque += 15
            facteurs.append("Peu d'investissements subventionnes")

        # Facteur 5 : Montant total eleve
        if capex_total > 150000:
            score_risque += 10
            facteurs.append("Montant CAPEX total eleve pour un projet Mayotte")

        score_risque = min(score_risque, 100)

        if score_risque >= 60:
            niveau = "eleve"
        elif score_risque >= 30:
            niveau = "modere"
        else:
            niveau = "faible"

        return {
            'probabilite_depassement': score_risque,
            'niveau_risque': niveau,
            'facteurs_risque': facteurs
        }


# === SYSTEME DE CONSEILS IA ===

class BonaticsConseiller:
    """Systeme de conseils IA pour l'optimisation CAPEX."""

    def __init__(self, engine: BonaticsCapexEngine):
        self.engine = engine

    def analyser_structure_capex(self, plan: CapexPlan) -> List[Dict]:
        """Analyse la structure des investissements CAPEX."""
        conseils = []
        capex = self.engine.calculer_capex_total(plan)
        total = capex['total']

        if total == 0:
            return [{'type': 'structure', 'priorite': ConseilPriorite.CRITIQUE,
                      'message': "Aucun investissement CAPEX enregistre",
                      'action_recommandee': "Definir les postes d'investissement"}]

        # Verification de la concentration
        for cat, montant in capex['par_categorie'].items():
            ratio = montant / total
            if ratio > 0.60:
                conseils.append({
                    'type': 'structure',
                    'priorite': ConseilPriorite.IMPORTANT,
                    'message': f"Concentration elevee sur '{cat}' ({ratio:.0%} du CAPEX total)",
                    'action_recommandee': "Diversifier les investissements pour reduire le risque"
                })

        # Verification R&D
        montant_rd = capex['par_categorie'].get(CapexCategorie.RECHERCHE_DEVELOPPEMENT.value, 0)
        if total > 0 and montant_rd / total < 0.10:
            conseils.append({
                'type': 'structure',
                'priorite': ConseilPriorite.SUGGESTION,
                'message': f"Part R&D faible ({montant_rd / total:.0%}), en dessous du seuil recommande de 10%",
                'action_recommandee': "Augmenter l'investissement en R&D pour favoriser l'innovation"
            })

        # Verification Formation
        montant_form = capex['par_categorie'].get(CapexCategorie.FORMATION.value, 0)
        if total > 0 and montant_form / total < 0.05:
            conseils.append({
                'type': 'structure',
                'priorite': ConseilPriorite.IMPORTANT,
                'message': f"Budget formation insuffisant ({montant_form / total:.0%}), critique pour Mayotte",
                'action_recommandee': "Renforcer le budget formation pour le developpement des competences locales"
            })

        # Verification subventions
        items_sub = [i for i in plan.items if i.subventionne]
        montant_sub = sum(i.montant * i.taux_subvention for i in items_sub)
        if total > 0 and montant_sub / total < 0.30:
            conseils.append({
                'type': 'structure',
                'priorite': ConseilPriorite.INFORMATION,
                'message': f"Taux de subvention global faible ({montant_sub / total:.0%})",
                'action_recommandee': "Explorer les dispositifs France 2030 et aides regionales Mayotte"
            })

        return conseils

    def analyser_rentabilite(self, plan: CapexPlan) -> List[Dict]:
        """Analyse la rentabilite du plan CAPEX."""
        conseils = []

        van = self.engine.calculer_van(plan)
        tri = self.engine.calculer_tri(plan)
        roi = self.engine.calculer_roi(plan)
        payback = self.engine.calculer_delai_recuperation(plan)

        if van < 0:
            conseils.append({
                'type': 'rentabilite',
                'priorite': ConseilPriorite.CRITIQUE,
                'message': f"VAN negative ({van:,.0f} EUR) : projet non rentable en l'etat",
                'action_recommandee': "Revoir les hypotheses de revenus ou reduire les couts"
            })

        if tri < plan.taux_actualisation:
            conseils.append({
                'type': 'rentabilite',
                'priorite': ConseilPriorite.IMPORTANT,
                'message': f"TRI ({tri:.1%}) inferieur au taux d'actualisation ({plan.taux_actualisation:.1%})",
                'action_recommandee': "Le rendement ne couvre pas le cout du capital"
            })

        if payback > plan.duree_analyse_annees / 2:
            conseils.append({
                'type': 'rentabilite',
                'priorite': ConseilPriorite.SUGGESTION,
                'message': f"Delai de recuperation long ({payback:.1f} ans)",
                'action_recommandee': "Envisager des sources de revenus complementaires"
            })

        if roi > 50:
            conseils.append({
                'type': 'rentabilite',
                'priorite': ConseilPriorite.INFORMATION,
                'message': f"ROI excellent ({roi:.1f}%)",
                'action_recommandee': "Projet tres attractif, envisager un passage a l'echelle"
            })

        return conseils

    def generer_conseils_complets(self, plan: CapexPlan) -> Dict:
        """Genere l'ensemble des conseils avec score de sante financiere."""
        conseils_structure = self.analyser_structure_capex(plan)
        conseils_rentabilite = self.analyser_rentabilite(plan)
        tous_conseils = conseils_structure + conseils_rentabilite

        # Calcul du score de sante financiere (0-100)
        score = 0
        van = self.engine.calculer_van(plan)
        tri = self.engine.calculer_tri(plan)
        roi = self.engine.calculer_roi(plan)
        payback = self.engine.calculer_delai_recuperation(plan)

        if van > 0:
            score += 30
        if tri > plan.taux_actualisation:
            score += 20
        if roi > 20:
            score += 20
        if payback < 3:
            score += 15

        # Diversification : aucune categorie > 60%
        capex = self.engine.calculer_capex_total(plan)
        total = capex['total']
        if total > 0:
            max_ratio = max(capex['par_categorie'].values()) / total
            if max_ratio <= 0.60:
                score += 15

        if score >= 80:
            resume = "Sante financiere excellente - projet bien structure et rentable"
        elif score >= 60:
            resume = "Sante financiere correcte - quelques optimisations possibles"
        elif score >= 40:
            resume = "Sante financiere fragile - ajustements recommandes"
        else:
            resume = "Sante financiere preoccupante - revision du plan necessaire"

        return {
            'conseils': tous_conseils,
            'score_sante_financiere': score,
            'resume': resume
        }

    def generer_rapport_capex(self, plan: CapexPlan) -> str:
        """Genere un rapport CAPEX complet en markdown."""
        synthese = self.engine.generer_synthese_financiere(plan)
        conseils = self.generer_conseils_complets(plan)
        capex = synthese['capex']
        opex = synthese['opex_estime']

        rapport = "# Rapport CAPEX Bonatics - Analyse IA\n\n"

        # Score de sante
        score = conseils['score_sante_financiere']
        rapport += f"## Score de Sante Financiere : {score}/100\n"
        rapport += f"_{conseils['resume']}_\n\n"

        # Synthese CAPEX
        rapport += "## Synthese des Investissements CAPEX\n\n"
        rapport += f"| Indicateur | Valeur |\n|---|---|\n"
        rapport += f"| CAPEX Total | {capex['total']:,.2f} EUR |\n"
        rapport += f"| CAPEX Net (apres subventions) | {capex['total_net']:,.2f} EUR |\n"
        rapport += f"| Nombre de postes | {capex['nombre_items']} |\n\n"

        # Ventilation par categorie
        rapport += "### Ventilation par Categorie\n\n"
        rapport += "| Categorie | Montant (EUR) | Part (%) |\n|---|---|---|\n"
        for cat, montant in sorted(capex['par_categorie'].items()):
            pct = (montant / capex['total'] * 100) if capex['total'] > 0 else 0
            rapport += f"| {cat} | {montant:,.2f} | {pct:.1f}% |\n"
        rapport += "\n"

        # OPEX estime
        rapport += "## OPEX Annuel Estime\n\n"
        rapport += f"- Maintenance : {opex['maintenance']:,.2f} EUR\n"
        rapport += f"- Licences : {opex['licences']:,.2f} EUR\n"
        rapport += f"- Formation continue : {opex['formation_continue']:,.2f} EUR\n"
        rapport += f"- **Total OPEX annuel : {opex['total_opex_annuel']:,.2f} EUR**\n\n"

        # Indicateurs financiers
        rapport += "## Indicateurs Financiers\n\n"
        rapport += f"| Indicateur | Valeur |\n|---|---|\n"
        rapport += f"| VAN (Valeur Actuelle Nette) | {synthese['van']:,.2f} EUR |\n"
        rapport += f"| TRI (Taux de Rendement Interne) | {synthese['tri']:.1%} |\n"
        rapport += f"| ROI (Retour sur Investissement) | {synthese['roi']:.1f}% |\n"
        rapport += f"| Delai de Recuperation | {synthese['delai_recuperation']:.1f} ans |\n"
        rapport += f"| Ratio CAPEX/OPEX | {synthese['ratio_capex_opex']:.1f}x |\n\n"

        # Flux de tresorerie
        rapport += "## Flux de Tresorerie Previsionnels\n\n"
        rapport += "| Annee | Investissement | Revenus | Couts | Flux Net | Cumule |\n"
        rapport += "|---|---|---|---|---|---|\n"
        for f in synthese['flux_tresorerie']:
            rapport += (
                f"| {f['annee']} | {f['investissement']:,.0f} | {f['revenus']:,.0f} | "
                f"{f['couts_exploitation']:,.0f} | {f['flux_net']:,.0f} | {f['flux_cumule']:,.0f} |\n"
            )
        rapport += "\n"

        # Amortissements
        rapport += "## Tableau des Amortissements\n\n"
        rapport += "| Poste | Montant | Duree | Amort./an | Categorie |\n"
        rapport += "|---|---|---|---|---|\n"
        for a in synthese['amortissements']:
            rapport += (
                f"| {a['nom']} | {a['montant']:,.0f} EUR | {a['duree']} ans | "
                f"{a['amortissement_annuel']:,.0f} EUR | {a['categorie']} |\n"
            )
        rapport += "\n"

        # Conseils IA
        rapport += "## Conseils IA Bonatics\n\n"
        priorite_icones = {
            ConseilPriorite.CRITIQUE: "CRITIQUE",
            ConseilPriorite.IMPORTANT: "IMPORTANT",
            ConseilPriorite.SUGGESTION: "SUGGESTION",
            ConseilPriorite.INFORMATION: "INFO"
        }

        for conseil in conseils['conseils']:
            prio = conseil['priorite']
            icone = priorite_icones.get(prio, "INFO")
            rapport += f"**[{icone}]** {conseil['message']}\n"
            rapport += f"  -> _Action : {conseil['action_recommandee']}_\n\n"

        if not conseils['conseils']:
            rapport += "_Aucune alerte - le plan CAPEX est bien equilibre._\n\n"

        return rapport
