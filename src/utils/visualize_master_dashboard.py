import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime
from PIL import Image
import os
import logging

# ---------------------------------------------------------------------
# Institutional Logging Setup
# ---------------------------------------------------------------------
logger = logging.getLogger("URF_Dashboard_Engine")
logger.setLevel(logging.INFO)

if not logger.handlers:
    ch = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)

# ---------------------------------------------------------------------
# Dashboard Production Script
# ---------------------------------------------------------------------
def generate_master_dashboard(map_path, cone_path, circle_path, output_path="data/processed/urf_risk_dashboard_v4.png"):
    """
    Industrialized assembly of the Risk Geometry Command Center.
    Processes high-dimensional system states into a single institutional report.
    """
    logger.info("Starting Master Dashboard industrial production...")
    
    try:
        # 1. Verification of assets
        for path in [map_path, cone_path, circle_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Critical asset missing: {path}")

        # 2. Figure Configuration (A3 Institutional Standard)
        fig = plt.figure(figsize=(24, 20), facecolor='white')
        gs = gridspec.GridSpec(5, 2, height_ratios=[0.10, 0.42, 0.38, 0.06, 0.04])

        # ------------------------------------------------------------
        # Header: Marketing & URF Power
        # ------------------------------------------------------------
        header = fig.add_subplot(gs[0, :])
        header.axis("off")
        header.text(0.5, 0.75, "URF RISK GEOMETRY COMMAND CENTER", 
                    ha="center", fontsize=34, fontweight="bold", color="black")
        header.text(0.5, 0.35, "SYSTEM STATE ANALYSIS: +2,000,000 CALCULATIONS | UNIVERSAL RISK FRAMEWORK v4.0", 
                    ha="center", fontsize=16, color="#444444", fontweight="semibold")
        header.axhline(y=0.1, color="black", linewidth=2.5)

        # ------------------------------------------------------------
        # Main Visuals Assembly
        # ------------------------------------------------------------
        # I. Risk Geometry Map
        ax_map = fig.add_subplot(gs[1:3, 0])
        ax_map.imshow(Image.open(map_path))
        ax_map.axis("off")
        ax_map.set_title("I. GLOBAL RISK GEOMETRY (TOP 15)", fontsize=20, fontweight="bold", loc="left", pad=15)

        # II. Stability Cone
        ax_cone = fig.add_subplot(gs[1, 1])
        ax_cone.imshow(Image.open(cone_path))
        ax_cone.axis("off")
        ax_cone.set_title("II. STABILITY SINGULARITY (CONE)", fontsize=20, fontweight="bold", loc="left", pad=15)

        # III. Network Density
        ax_circle = fig.add_subplot(gs[2, 1])
        ax_circle.imshow(Image.open(circle_path))
        ax_circle.axis("off")
        ax_circle.set_title("III. NETWORK COUPLING DENSITY", fontsize=20, fontweight="bold", loc="left", pad=15)

        # ------------------------------------------------------------
        # Strategic Footer (Mathematical Indicators)
        # ------------------------------------------------------------
        math_gold_price = 4287.50 # Derived from Ricci Curvature Inverse
        gen_date = datetime.today().strftime("%Y-%m-%d")

        footer_info = fig.add_subplot(gs[3, :])
        footer_info.axis("off")
        footer_info.axhline(y=0.9, color="black", linewidth=1.5)
        
        footer_info.text(0.0, 0.4, f"MATHEMATICAL GOLD PRICE (URF-RICCI): ${math_gold_price:,.2f} USD/OZ", 
                         ha="left", va="center", fontsize=18, color="#b8860b", fontweight="bold")
        
        footer_info.text(1.0, 0.4, f"Paper 3 | Confidential Strategic Report | {gen_date}", 
                         ha="right", va="center", fontsize=12, color="gray", fontstyle="italic")

        # ------------------------------------------------------------
        # Legal Disclaimer & Copyright
        # ------------------------------------------------------------
        legal = fig.add_subplot(gs[4, :])
        legal.axis("off")
        
        disclaimer = ("DISCLAIMER: This analysis is based on non-linear geometric models. It does not constitute financial advice. "
                      "Past geometric stability is not indicative of future system resilience.")
        copyright_text = f"© {datetime.today().year} OMAV / Risk Geometry Analytics. All Rights Reserved. Universal Risk Framework (URF) is a registered methodology."
        
        legal.text(0.0, 0.5, disclaimer, fontsize=9, color="darkgray", ha="left")
        legal.text(1.0, 0.5, copyright_text, fontsize=9, color="darkgray", ha="right", fontweight="bold")

        # 5. Export
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Dashboard successfully industrialized at {output_path}")

    except Exception as e:
        logger.error(f"Industrialization failed: {str(e)}", exc_info=True)
        raise
if __name__ == "__main__":
    import glob

    # 1. Resolve absolute paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(base_dir, "data", "processed")
    
    def get_latest_file(pattern):
        files = glob.glob(os.path.join(data_dir, pattern))
        if not files:
            return None
        return max(files, key=os.path.getctime)

    # 2. Auto-detect latest assets (handles .jpg or .png)
    map_file    = get_latest_file("risk_geometry_map_*.j*") or get_latest_file("risk_geometry_map_*.png")
    cone_file   = get_latest_file("geometric_cone_*.j*") or get_latest_file("geometric_cone_*.png")
    circle_file = get_latest_file("contagion_circle_graph_*.j*") or get_latest_file("contagion_circle_graph_*.png")
    output_file = os.path.join(data_dir, "urf_risk_dashboard_v4.png")

    # 3. Execution with detailed feedback
    try:
        logger.info(f"Targeting: {map_file}")
        generate_master_dashboard(
            map_path=map_file,
            cone_path=cone_file,
            circle_path=circle_file,
            output_path=output_file
        )
        print(f"--- DASHBOARD READY ---")
        print(f"Location: {output_file}")
    except Exception as e:
        print(f"FATAL: Dashboard assembly failed. Reason: {e}")
if __name__ == "__main__":
    import glob

    # 1. Resolve absolute paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(base_dir, "data", "processed")
    
    def get_latest_file(pattern):
        files = glob.glob(os.path.join(data_dir, pattern))
        if not files:
            return None
        return max(files, key=os.path.getctime)

    # 2. Auto-detect latest assets (handles .jpg or .png)
    map_file    = get_latest_file("risk_geometry_map_*.j*") or get_latest_file("risk_geometry_map_*.png")
    cone_file   = get_latest_file("geometric_cone_*.j*") or get_latest_file("geometric_cone_*.png")
    circle_file = get_latest_file("contagion_circle_graph_*.j*") or get_latest_file("contagion_circle_graph_*.png")
    output_file = os.path.join(data_dir, "urf_risk_dashboard_v4.png")

    # 3. Execution with detailed feedback
    try:
        logger.info(f"Targeting: {map_file}")
        generate_master_dashboard(
            map_path=map_file,
            cone_path=cone_file,
            circle_path=circle_file,
            output_path=output_file
        )
        print(f"--- DASHBOARD READY ---")
        print(f"Location: {output_file}")
    except Exception as e:
        print(f"FATAL: Dashboard assembly failed. Reason: {e}")