import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import asyncio

from bonatics_capex import (
    BonaticsCapexEngine, BonaticsEstimateur, BonaticsConseiller,
    CapexPlan, CapexItem, CapexCategorie, ConseilPriorite
)

st.set_page_config(
    page_title="IDEPHI Mayotte - Agent IA",
    page_icon="🌴",
    layout="wide"
)

st.title("🌴 IDEPHI Mayotte - Agent IA de Gestion de Projets")
st.subtitle("Application inspirée de France 2030 pour Mayotte")

# Sidebar pour navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choisir une page",
                           ["Accueil", "Créer un Projet", "Analyser un Projet", "Analyse CAPEX Bonatics", "Rapports"])

if page == "Accueil":
    st.header("Bienvenue dans IDEPHI Mayotte ! 🚀")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Objectifs")
        st.write("""
        - Gestion intelligente de projets 50k-200k€
        - Prédiction IA des retards de projet
        - Optimisation automatique des plannings
        - Conformité France 2030 Mayotte
        """)
        
    with col2:
        st.subheader("🌟 Fonctionnalités")
        st.write("""
        - Agent IA avec machine learning
        - Notifications automatiques
        - Rapports intelligents
        - Interface web intuitive
        """)
    
    st.success("✅ Application déployée avec succès sur Streamlit Cloud !")

elif page == "Créer un Projet":
    st.header("📝 Créer un Nouveau Projet")
    
    with st.form("project_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            name = st.text_input("Nom du projet", placeholder="Ex: Énergie Solaire Mayotte")
            budget = st.number_input("Budget (€)", min_value=50000, max_value=200000, value=100000)
            manager = st.text_input("Gestionnaire", placeholder="Votre nom")
            
        with col2:
            duration = st.number_input("Durée (jours)", min_value=30, max_value=365, value=90)
            sector = st.selectbox("Secteur", 
                                ["Énergies Renouvelables", "Construction Durable", 
                                 "Numérique", "Urbanisme", "Formation"])
            
        submitted = st.form_submit_button("🚀 Créer le Projet")
        
        if submitted and name and manager:
            st.success(f"✅ Projet '{name}' créé avec succès !")
            st.info(f"💰 Budget: {budget:,}€ | 👤 Gestionnaire: {manager} | ⏱️ Durée: {duration} jours")
            
            # Simulation des données du projet
            st.subheader("📊 Aperçu du Projet")
            
            progress_data = pd.DataFrame({
                'Tâche': ['Étude de faisabilité', 'Développement', 'Tests', 'Déploiement'],
                'Progression': [100, 60, 20, 0],
                'Assigné à': ['Expert', 'Développeur', 'Testeur', 'Équipe']
            })
            
            st.dataframe(progress_data, use_container_width=True)
            st.bar_chart(progress_data.set_index('Tâche')['Progression'])

elif page == "Analyser un Projet":
    st.header("🔍 Analyse de Projet avec IA")
    
    # Simulation de l'analyse IA
    project_id = st.text_input("ID du Projet", placeholder="Ex: mayotte-solaire-2025")
    
    if st.button("🤖 Analyser avec IA"):
        if project_id:
            with st.spinner("Analyse en cours..."):
                import time
                time.sleep(2)  # Simulation
                
            st.success("✅ Analyse terminée !")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Risque de Retard", "Faible", "-10%")
            with col2:
                st.metric("Progression", "65%", "+5%")
            with col3:
                st.metric("Budget Utilisé", "45%", "+2%")
            
            st.subheader("🎯 Recommandations IA")
            st.info("• Projet sur la bonne voie")
            st.info("• Surveiller la tâche 'Tests' (échéance proche)")
            st.info("• Optimiser l'allocation des ressources")
            
            # Graphique de prédiction
            dates = pd.date_range(start='2025-01-01', periods=10, freq='W')
            predictions = [65, 68, 72, 75, 78, 82, 85, 88, 92, 95]
            
            chart_data = pd.DataFrame({
                'Date': dates,
                'Progression Prédite (%)': predictions
            })
            
            st.line_chart(chart_data.set_index('Date'))

elif page == "Analyse CAPEX Bonatics":
    st.header("💰 Analyse CAPEX - IA Bonatics")
    st.write("Simulez et analysez vos investissements CAPEX avec l'intelligence artificielle Bonatics.")

    # Formulaire de saisie des investissements
    st.subheader("📋 Saisie des Investissements")

    with st.form("capex_form"):
        col1, col2 = st.columns(2)

        with col1:
            budget_total = st.number_input("Budget total du projet (EUR)", min_value=50000, max_value=200000, value=150000)
            revenus_annuels = st.number_input("Revenus annuels prevus (EUR)", min_value=0, max_value=500000, value=60000)
            couts_exploitation = st.number_input("Couts d'exploitation annuels (EUR)", min_value=0, max_value=200000, value=22000)

        with col2:
            secteur = st.selectbox("Secteur", ["energies_renouvelables", "construction_durable", "numerique", "formation", "urbanisme"])
            duree_mois = st.number_input("Duree du projet (mois)", min_value=6, max_value=36, value=18)
            taille_equipe = st.number_input("Taille de l'equipe", min_value=1, max_value=20, value=5)

        st.markdown("---")
        st.markdown("**Postes d'investissement CAPEX**")

        capex_data = {
            'Equipement': st.number_input("Equipement (EUR)", min_value=0, value=45000),
            'Infrastructure': st.number_input("Infrastructure / Amenagement (EUR)", min_value=0, value=15000),
            'Logiciel': st.number_input("Logiciel (EUR)", min_value=0, value=8000),
            'Formation': st.number_input("Formation (EUR)", min_value=0, value=12000),
            'R&D': st.number_input("Recherche & Developpement (EUR)", min_value=0, value=20000),
        }
        taux_sub = st.slider("Taux de subvention moyen (%)", 0, 50, 25) / 100

        submitted_capex = st.form_submit_button("Analyser avec Bonatics IA")

    if submitted_capex:
        # Construction des items CAPEX
        cat_map = {
            'Equipement': (CapexCategorie.EQUIPEMENT, 8),
            'Infrastructure': (CapexCategorie.AMENAGEMENT, 10),
            'Logiciel': (CapexCategorie.LOGICIEL, 3),
            'Formation': (CapexCategorie.FORMATION, 2),
            'R&D': (CapexCategorie.RECHERCHE_DEVELOPPEMENT, 5),
        }
        items = []
        for nom, montant in capex_data.items():
            if montant > 0:
                cat, duree = cat_map[nom]
                items.append(CapexItem(
                    id=f"capex-{nom.lower()}", nom=nom, categorie=cat,
                    montant=float(montant), duree_amortissement_annees=duree,
                    date_acquisition=datetime.now(), description=nom,
                    subventionne=taux_sub > 0, taux_subvention=taux_sub
                ))

        if not items:
            st.warning("Veuillez saisir au moins un poste d'investissement.")
        else:
            plan = CapexPlan(
                project_id="streamlit-analyse",
                items=items,
                revenus_annuels_prevus=float(revenus_annuels),
                couts_exploitation_annuels=float(couts_exploitation),
                duree_analyse_annees=max(duree_mois // 12, 3)
            )

            engine = BonaticsCapexEngine()
            conseiller = BonaticsConseiller(engine)
            estimateur = BonaticsEstimateur()

            synthese = engine.generer_synthese_financiere(plan)
            conseils = conseiller.generer_conseils_complets(plan)
            estimation = estimateur.estimer_budget_capex(budget_total, secteur, duree_mois, taille_equipe)
            risque = estimateur.estimer_risque_depassement(plan)

            # Score de sante
            score = conseils['score_sante_financiere']
            if score >= 80:
                st.success(f"Score de Sante Financiere : {score}/100 - {conseils['resume']}")
            elif score >= 50:
                st.warning(f"Score de Sante Financiere : {score}/100 - {conseils['resume']}")
            else:
                st.error(f"Score de Sante Financiere : {score}/100 - {conseils['resume']}")

            # Metriques principales
            st.subheader("📊 Indicateurs Financiers")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("VAN", f"{synthese['van']:,.0f} EUR")
            with col2:
                st.metric("TRI", f"{synthese['tri']:.1%}")
            with col3:
                st.metric("ROI", f"{synthese['roi']:.1f}%")
            with col4:
                st.metric("Payback", f"{synthese['delai_recuperation']:.1f} ans")

            # Ventilation CAPEX
            st.subheader("📈 Ventilation CAPEX par Categorie")
            capex_info = synthese['capex']
            df_cat = pd.DataFrame([
                {'Categorie': cat, 'Montant': m}
                for cat, m in capex_info['par_categorie'].items()
            ])
            if not df_cat.empty:
                st.bar_chart(df_cat.set_index('Categorie')['Montant'])
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("CAPEX Total", f"{capex_info['total']:,.0f} EUR")
                with col2:
                    st.metric("CAPEX Net (apres subventions)", f"{capex_info['total_net']:,.0f} EUR")

            # Flux de tresorerie
            st.subheader("💹 Flux de Tresorerie Previsionnels")
            df_flux = pd.DataFrame(synthese['flux_tresorerie'])
            st.dataframe(df_flux.style.format({
                'investissement': '{:,.0f}', 'revenus': '{:,.0f}',
                'couts_exploitation': '{:,.0f}', 'flux_net': '{:,.0f}', 'flux_cumule': '{:,.0f}'
            }), use_container_width=True)
            st.line_chart(df_flux.set_index('annee')[['flux_net', 'flux_cumule']])

            # Estimation IA
            st.subheader("🤖 Estimation IA Bonatics")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("CAPEX Optimal Estime", f"{estimation['capex_estime']:,.0f} EUR")
            with col2:
                st.metric("Ratio CAPEX Recommande", f"{estimation['ratio_capex']:.0%}")
            with col3:
                st.metric("Risque Depassement", f"{risque['probabilite_depassement']:.0f}%")

            # Conseils IA
            st.subheader("💡 Conseils IA Bonatics")
            for conseil in conseils['conseils']:
                prio = conseil['priorite']
                msg = f"**{conseil['message']}**\n\n_Action : {conseil['action_recommandee']}_"
                if prio == ConseilPriorite.CRITIQUE:
                    st.error(msg)
                elif prio == ConseilPriorite.IMPORTANT:
                    st.warning(msg)
                elif prio == ConseilPriorite.SUGGESTION:
                    st.info(msg)
                else:
                    st.success(msg)

            if not conseils['conseils']:
                st.success("Aucune alerte - le plan CAPEX est bien equilibre.")

elif page == "Rapports":
    st.header("📈 Rapports et Métriques")
    
    # Métriques globales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Projets Actifs", "12", "+3")
    with col2:
        st.metric("Taux de Réussite", "87%", "+5%")
    with col3:
        st.metric("Budget Total", "1.2M€", "+200k€")
    with col4:
        st.metric("Équipes", "45", "+8")
    
    # Graphiques
    st.subheader("📊 Répartition par Secteur")
    
    sectors_data = pd.DataFrame({
        'Secteur': ['Énergies Renouvelables', 'Construction', 'Numérique', 'Formation'],
        'Nombre de Projets': [5, 3, 2, 2],
        'Budget (k€)': [600, 350, 180, 70]
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.bar_chart(sectors_data.set_index('Secteur')['Nombre de Projets'])
    
    with col2:
        st.bar_chart(sectors_data.set_index('Secteur')['Budget (k€)'])

# Footer
st.markdown("---")
st.markdown("🌴 **IDEPHI Mayotte x Bonatics** - Agent IA pour projets France 2030 | Fait avec ❤️ à Mayotte")
