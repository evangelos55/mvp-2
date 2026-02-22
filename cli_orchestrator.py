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
        print("3. [PHASE 3] Strategic Reporting (NOT READY)")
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
        # Import du nouveau wrapper de production
        from src.analysis.phase2_orchestrator import Phase2Orchestrator

        p2_worker = Phase2Orchestrator(self.universe_id)
        if p2_worker.execute_full_pipeline():
            print(f"\n✅ Phase 2 Completed. Scalers, Loadings & Atlas generated.")
        else:
            print(f"\n❌ Phase 2 Failed. See orchestrator_audit.log for details.")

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
            elif choice == 'q':
                print("Exiting...")
                break
            else:
                print("Invalid choice.")

if __name__ == "__main__":
    app = CliOrchestrator()
    app.run()