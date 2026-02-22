import pandas as pd
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class ProjectContext:
    """
    Gestionnaire de chemins auditable.
    Résout dynamiquement les accès aux silos de données par projet.
    """
    def __init__(self, project_root: str, universe_id: str):
        self.root = Path(project_root)
        self.universe = universe_id

        # Définition des dossiers selon la structure Markdown validée
        self.raw_dir = self.root / "data" / "raw" / universe_id
        self.interim_dir = self.root / "data" / "interim" / universe_id
        self.processed_dir = self.root / "data" / "processed" / universe_id

        # Dossiers transverses
        self.reference_dir = self.root / "data" / "reference"
        self.config_dir = self.root / "config"

        # Sécurité : Création automatique des répertoires du projet
        for folder in [self.raw_dir, self.interim_dir, self.processed_dir]:
            folder.mkdir(parents=True, exist_ok=True)

    def get_path(self, category: str, filename: str) -> Path:
        """Centralise la résolution des chemins pour éviter le hardcoding."""
        paths = {
            "raw": self.raw_dir,
            "interim": self.interim_dir,
            "processed": self.processed_dir,
            "reference": self.reference_dir,
            "config": self.config_dir
        }
        target_dir = paths.get(category)
        if not target_dir:
            raise ValueError(f"Unknown path category: {category}")
        return target_dir / filename

class StaticDataManager:
    """
    Helper pour la gestion des données de référence et de configuration.
    Injecte le contexte du projet sans deviner les chemins.
    """
    @staticmethod
    def load_context(ctx: ProjectContext):
        """
        Charge l'ensemble du contexte statique en utilisant le ProjectContext.
        """
        try:
            # 1. Labels (Configuration Visuelle)
            labels_path = ctx.get_path("config", "reporting/labels.json")
            with open(labels_path, 'r', encoding='utf-8') as f:
                labels = json.load(f)

            # 2. Mappings (Reference Data - Déplacé dans data/reference/)
            sector_map = pd.read_csv(ctx.get_path("reference", "sector_map.csv"))
            country_map = pd.read_csv(ctx.get_path("reference", "asset_country_map.csv"))

            # 3. Universe Configuration
            universe_path = ctx.get_path("config", f"universes/{ctx.universe}.json")
            with open(universe_path, 'r', encoding='utf-8') as f:
                universe_params = json.load(f)

            logger.info(f"✅ Audit Trail Initialized for universe: {ctx.universe}")

            return {
                "labels": labels,
                "mappings": {
                    "sectors": sector_map,
                    "countries": country_map
                },
                "universe_params": universe_params,
                "schema_dir": ctx.get_path("config", "schema")
            }

        except FileNotFoundError as e:
            logger.error(f"❌ Audit Error: Missing critical file during initialization: {e}")
            raise