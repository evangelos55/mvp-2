import os
import sys
import logging
from pathlib import Path

# --- Configuration du Logging de Production ---
log_file = Path(__file__).parent.absolute() / "orchestrator_audit.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(log_file, mode='a', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ],
    force=True  # Crucial pour capturer les logs des sous-moteurs (PCA, Riemann)
)
logger = logging.getLogger("Orchestrator")

class CliOrchestrator:
    def __init__(self):
        # Configuration pour l'univers à 100+ dimensions
        self.universe_id = "euro_alternative_100"
        self.project_root = Path(__file__).resolve().parent.parent

    def display_menu(self):
        os.system('cls' if os.name == 'nt' else 'clear')
        print("="*50)
        print(f"🏛️  OMAV-MVP2 | CLI ORCHESTRATOR")
        print(f"Current Universe: {self.universe_id}")
        print("="*50)
        print("1. [PHASE 1] Data Harvesting (Internet -> Interim)")
        print("2. [PHASE 2] Geometry & PCA Analysis (Interim -> Processed)")
        print("3. [PHASE 3] Strategic Reporting (Current Python Engine)")
        print("-" * 50)
        print("q. Quit")

    def run_phase_1(self):
        logger.info(f"🚀 Launching Phase 1 for {self.universe_id}")
        from src.data_factory.data_eu_extractor import harvest_century_manifold
        try:
            harvest_century_manifold(universe_id=self.universe_id)
            print(f"\n✅ Phase 1 Successful. Data stored in interim/{self.universe_id}")
        except Exception as e:
            logger.error(f"💥 Phase 1 Failed: {e}")

    def run_phase_2(self):
        logger.info(f"🚀 Launching Phase 2 for {self.universe_id}")
        from src.analysis.phase2_orchestrator import Phase2Orchestrator

        p2_worker = Phase2Orchestrator(self.universe_id)
        if p2_worker.execute_full_pipeline():
            print(f"\n✅ Phase 2 Completed. Scalers, Loadings & Atlas generated.")
        else:
            print(f"\n❌ Phase 2 Failed. See orchestrator_audit.log for details.")

    def run_phase_3(self):
        """Appel du module de reporting existant pour le MVP-2"""
        logger.info(f"🚀 Launching Phase 3 Strategic Reporting for {self.universe_id}")

        # Import dynamique du reporter
        try:
            from src.reporting.strategic_reporter import StrategicReporter

            reporter = StrategicReporter(universe_id=self.universe_id)

            print(f"\n📊 Processing 14-Step Reporting Pipeline...")

            if reporter.run_full_report():
                print(f"\n✅ Phase 3 Successful. Reports generated in reports/{self.universe_id}")
            else:
                print(f"\n❌ Phase 3 Failed. Check logs for details.")

        except Exception as e:
            logger.error(f"💥 Error during Phase 3 initialization: {e}", exc_info=True)

    def run(self):
        while True:
            self.display_menu()
            choice = input("\nSelect an option: ").lower()

            if choice == '1':
                self.run_phase_1()
                input("\nPress Enter to return to menu...")
            elif choice == '2':
                self.run_phase_2()
                input("\nPress Enter to return to menu...")
            elif choice == '3':
                self.run_phase_3()
                input("\nPress Enter to return to menu...")
            elif choice == 'q':
                print("Exiting...")
                break
            else:
                print("Invalid choice.")

if __name__ == "__main__":
    app = CliOrchestrator()
    app.run()