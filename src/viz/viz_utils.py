import shutil
import os
from pathlib import Path
from datetime import datetime

class FigureArchiver:
    @staticmethod
    def save_and_archive(fig, report_dir, base_name):
        """
        Force la suppression de l'existant pour garantir un rafraîchissement
        total du timestamp et des données.
        """
        try:
            if report_dir is None:
                raise ValueError("report_dir is None. Check StrategicReporter implementation.")

            report_path = Path(report_dir)
            report_path.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            latest_path = report_path / f"{base_name}.png"
            archive_path = report_path / f"{base_name}_{timestamp}.png"

            # --- LE CACHE-BUSTER ---
            # Si le fichier 'Latest' existe déjà, on le tue physiquement.
            # Cela force l'OS à mettre à jour les métadonnées (mtime/ctime).
            if latest_path.exists():
                latest_path.unlink()

            # Sauvegarde physique du nouveau rendu
            fig.savefig(str(latest_path), dpi=300, bbox_inches='tight')

            # On vérifie que le fichier a bien été créé avant de copier
            if latest_path.exists():
                shutil.copy2(str(latest_path), str(archive_path))

                # Log de précision pour vérifier l'heure réelle sur le disque
                actual_time = datetime.fromtimestamp(latest_path.stat().st_mtime).strftime('%H:%M:%S')
                print(f"✅ [STABLE] {base_name}.png refreshed at {actual_time}")
                print(f"📦 [ARCHIVE] {archive_path.name} created.")
                return True
            else:
                raise FileNotFoundError(f"Failed to write {latest_path} to disk.")

        except Exception as e:
            print(f"❌ [CRITICAL ERROR] Archive System failed: {e}")
            return False