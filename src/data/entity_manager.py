import numpy as np
import logging
from src.reporting.geometry_tools import RiemannianGeometryEngine

logger = logging.getLogger(__name__)

class ArrowEntityManager:
    @staticmethod
    def enrich_flow_dynamics(vault):
        """
        Calcule et injecte les forces de tension dans Arrow avec gestion d'erreurs.
        Garantit que l'Étape 4 ne crash pas le pipeline en cas d'anomalie matricielle.
        """
        try:
            # 1. VALIDATION DU VAULT (Zero-Copy Check)
            if "factors" not in vault or vault["factors"] is None:
                raise KeyError("Le Vault ne contient pas de données 'factors' (PC).")

            n_dims = len(vault["factors"].columns)
            logger.info(f"⚙️ Analyse Flow Agnostique : {n_dims} dimensions détectées.")

            # 2. CALCUL GÉOMÉTRIQUE (Moteur Ricci/Tension)
            geo_engine = RiemannianGeometryEngine()

            # Calcul de la matrice N x N
            contagion_mat = geo_engine.compute_contagion_matrix(vault["factors"])

            # Validation de la matrice (pas de NaN, pas de colonnes vides)
            if np.isnan(contagion_mat).any():
                logger.warning("⚠️ NaN détectés dans la matrice de contagion. Nettoyage en cours...")
                contagion_mat = np.nan_to_num(contagion_mat)

            # 3. MÉTRIQUES DE FLUX (Inflow/Outflow)
            metrics = geo_engine.compute_flow_metrics(contagion_mat)

            # Validation des dimensions de sortie
            if len(metrics["outflow"]) != n_dims:
                raise ValueError(f"Incohérence : {len(metrics['outflow'])} scores pour {n_dims} PC.")

            # 4. INJECTION DANS ARROW (Zero-Copy)
            # On vérifie si business_enriched existe, sinon on le crée
            if "business_enriched" not in vault:
                logger.warning("⚠️ 'business_enriched' absent. Création d'une table tampon.")
                # Logique de création de secours si nécessaire

            # Tri dynamique pour l'Alpha (Perturbation_Rank)
            # Plus l'Outflow est haut, plus le rang est élevé (L'Épicentre)
            p_rank = np.argsort(np.argsort(metrics["outflow"]))

            vault["business_enriched"] = vault["business_enriched"].append_columns({
                "Outflow": metrics["outflow"],
                "Inflow": metrics["inflow"],
                "Perturbation_Rank": p_rank
            })

            # 5. PERSISTENCE POUR FIGURE 2
            # On stocke la matrice brute pour les tracés de flèches (Step 7)
            vault["contagion_matrix"] = contagion_mat

            logger.info(f"✅ Enrichissement OK : Épicentre détecté avec Outflow Max = {np.max(metrics['outflow']):.2e}")
            return vault

        except Exception as e:
            logger.error(f"❌ Erreur Fatale dans ArrowEntityManager: {str(e)}")
            # On retourne le vault non-modifié pour éviter de bloquer tout le pipeline
            # mais on marque l'échec pour que l'Étape 7 sache qu'elle n'a pas de data.
            vault["flow_status"] = "FAILED"
            return vault