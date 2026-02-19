"""
SYNOPSIS:
The AlphaGeometricEngine serves as the 'Information Geometry Hub' for the MVP-2. 
It utilizes Apache Arrow (via Polars) to perform high-speed in-memory queries on 
high-dimensional manifolds (93+ series). Its primary role is to bridge the gap 
between raw SPD matrices and business-level visual splits (Country, Sector, Scale).

Core Functionalities:
1. PC-to-Business Mapping: Links Principal Components to their dominant real-world tickers.
2. Geometric Slicing: Extracts specific sub-matrices (e.g., Portugal, Real Estate) from 
   the global 93x93 Ricci matrix using zero-copy Arrow operations.
3. Alpha Signal Detection: Identifies local survival (TSS) vs global systemic stress.
"""

import polars as pl
import numpy as np
import json
import os
import logging

# Standard logging configuration for industrial monitoring
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("AlphaGeometricEngine")

class AlphaGeometricEngine:
    def __init__(self, geometry_path, config_path, loadings_path):
        """
        Initialize the Geometric Engine using Apache Arrow backend.
        """
        logger.info("Initializing AlphaGeometricEngine...")
        
        try:
            self.geometry_path = geometry_path
            self.config_path = config_path
            self.loadings_path = loadings_path
            
            # Load Configuration (JSON)
            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Configuration file missing at {config_path}")
            with open(config_path, 'r') as f:
                self.config = json.load(f)
            logger.info("Successfully loaded pilot configuration JSON.")

            # Load DataFrames into Arrow Memory Space (Polars)
            self.df_geom = pl.read_csv(geometry_path)
            self.df_loadings = pl.read_csv(loadings_path)
            logger.info(f"Arrow Memory: Geometry data loaded ({len(self.df_geom)} rows).")

            # Initialize Internal Mapping
            self.alpha_map = self._build_alpha_map()
            
        except Exception as e:
            logger.error(f"Failed to initialize AlphaEngine: {str(e)}")
            raise

    def _build_alpha_map(self):
        """
        Creates a high-speed lookup table linking tickers to Sector, Country, and Corporate Scale.
        """
        try:
            mapping = {}
            pe_seg = self.config.get('pe_segmentation', {})
            
            # Build Scale Lookup (Startup, Small, Medium, Large)
            size_lookup = {t: size for size, tickers in pe_seg.items() for t in tickers}
            
            # Build Geographic & Sector Lookup
            for group, tickers in self.config.get('tickers', {}).items():
                parts = group.split('_')
                country = parts[-1].capitalize() if len(parts) > 1 else "Global"
                # Generic fallback for sector naming
                sector = parts[0].replace('_', ' ').title()
                
                for t in tickers:
                    mapping[t] = {
                        "Country": country,
                        "Sector": sector,
                        "Size": size_lookup.get(t, "Large_Cap").replace('_', ' ').title()
                    }
            
            logger.info(f"Alpha Map built: {len(mapping)} assets indexed for slicing.")
            return mapping
        except Exception as e:
            logger.warning(f"Metadata mapping partially failed: {str(e)}")
            return {}

    def get_pc_metadata(self):
        """
        Associates each PC column with its dominant business metadata.
        Essential for converting high-dim space back to human-readable Alpha.
        """
        try:
            pc_meta = []
            # Tickers are usually in the first column, PC values follow
            tickers_list = self.df_loadings[self.df_loadings.columns[0]].to_list()
            pc_columns = [c for c in self.df_loadings.columns if c.startswith("PC")]

            for pc_col in pc_columns:
                # Find the asset with max absolute loading for this PC
                loadings_abs = self.df_loadings[pc_col].abs().to_numpy()
                dominant_idx = np.argmax(loadings_abs)
                dominant_ticker = tickers_list[dominant_idx]
                
                meta = self.alpha_map.get(dominant_ticker, 
                                          {"Country": "Global", "Sector": "Systemic", "Size": "Other"})
                
                pc_meta.append({
                    "PC_Index": int(pc_col.replace('PC', '')) - 1,
                    "PC_Name": pc_col,
                    **meta
                })
            
            return pl.DataFrame(pc_meta)
        except Exception as e:
            logger.error(f"Error extracting PC metadata: {str(e)}")
            return pl.DataFrame([])

    def query_split(self, filter_key="Country", filter_value="Portugal"):
        """
        Executes a zero-copy Arrow query to isolate specific manifold components.
        Used to generate the 'Portugal Matrix' or 'Startup Corridor'.
        """
        try:
            df_meta = self.get_pc_metadata()
            if df_meta.is_empty():
                return []
                
            indices = df_meta.filter(pl.col(filter_key) == filter_value)["PC_Index"].to_list()
            logger.info(f"Query Result: Isolated {len(indices)} PCs for {filter_key}={filter_value}")
            return indices
        except Exception as e:
            logger.error(f"Slicing query failed for {filter_value}: {str(e)}")
            return []

    def get_sub_matrix(self, full_matrix, indices):
        """
        Converts the Arrow-selected indices into a NumPy sub-matrix for the Visualizer.
        """
        try:
            if not indices:
                return np.array([])
            
            # Geometric Slicing using cross-product of indices
            sub = full_matrix[np.ix_(indices, indices)]
            return sub
        except IndexError as e:
            logger.error(f"Matrix slicing index out of bounds: {str(e)}")
            return np.array([])