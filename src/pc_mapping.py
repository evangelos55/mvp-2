# pc_mapping.py

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def infer_sector_for_pc(loadings: pd.Series,
                        sector_map: dict,
                        top_k: int = 5) -> str:
    """
    Infer the dominant sector for a given principal component (PC),
    based on the absolute value of its loadings.

    Parameters
    ----------
    loadings : pd.Series
        Loadings of one PC (index = asset identifiers, values = loadings).
    sector_map : dict
        Mapping from asset identifier -> sector name.
    top_k : int
        Number of top absolute loadings to consider.

    Returns
    -------
    str
        Dominant sector label (or "Unknown" if inference fails).
    """
    try:
        if loadings is None or loadings.empty:
            logger.warning("infer_sector_for_pc received empty loadings.")
            return "Unknown"

        abs_load = loadings.abs()
        top_assets = abs_load.nlargest(top_k).index

        sectors = [sector_map.get(a, "Unknown") for a in top_assets]
        sectors_series = pd.Series(sectors)

        if sectors_series.empty:
            logger.warning("No sectors found for PC in infer_sector_for_pc.")
            return "Unknown"

        dominant = sectors_series.mode().iloc[0]
        return dominant

    except Exception as e:
        logger.error(f"Sector inference failed: {e}", exc_info=True)
        return "Unknown"


def infer_continent_for_pc(loadings: pd.Series,
                           continent_map: dict,
                           top_k: int = 5) -> str:
    """
    Infer the dominant continent for a given principal component (PC),
    based on the absolute value of its loadings.

    Parameters
    ----------
    loadings : pd.Series
        Loadings of one PC (index = asset identifiers, values = loadings).
    continent_map : dict
        Mapping from asset identifier -> continent name.
    top_k : int
        Number of top absolute loadings to consider.

    Returns
    -------
    str
        Dominant continent label (or "Unknown" if inference fails).
    """
    try:
        if loadings is None or loadings.empty:
            logger.warning("infer_continent_for_pc received empty loadings.")
            return "Unknown"

        abs_load = loadings.abs()
        top_assets = abs_load.nlargest(top_k).index

        continents = [continent_map.get(a, "Unknown") for a in top_assets]
        continents_series = pd.Series(continents)

        if continents_series.empty:
            logger.warning("No continents found for PC in infer_continent_for_pc.")
            return "Unknown"

        dominant = continents_series.mode().iloc[0]
        return dominant

    except Exception as e:
        logger.error(f"Continent inference failed: {e}", exc_info=True)
        return "Unknown"


def build_pc_profile(df_loadings: pd.DataFrame,
                     sector_map: dict,
                     continent_map: dict,
                     top_k: int = 5) -> pd.DataFrame:
    """
    Build a PC profile table with dominant sector and continent for each PC.

    Parameters
    ----------
    df_loadings : pd.DataFrame
        PCA loadings matrix (index = assets, columns = PCs).
    sector_map : dict
        Mapping from asset identifier -> sector name.
    continent_map : dict
        Mapping from asset identifier -> continent name.
    top_k : int
        Number of top absolute loadings to consider for attribution.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ["PC", "Sector", "Continent"].
    """
    try:
        if df_loadings is None or df_loadings.empty:
            logger.error("build_pc_profile received empty df_loadings.")
            return pd.DataFrame(columns=["PC", "Sector", "Continent"])

        profile_rows = []

        for pc in df_loadings.columns:
            load = df_loadings[pc]

            sector = infer_sector_for_pc(load, sector_map, top_k=top_k)
            continent = infer_continent_for_pc(load, continent_map, top_k=top_k)

            profile_rows.append({
                "PC": pc,
                "Sector": sector,
                "Continent": continent
            })

        df_profile = pd.DataFrame(profile_rows)
        
        # Add dominant columns for visualization
        df_profile["Sector_Dominant"] = df_profile["Sector"]
        df_profile["Continent_Dominant"] = df_profile["Continent"]
        
        logger.info("PC profile table built successfully.")
        return df_profile

    except Exception as e:
        logger.error(f"build_pc_profile failed: {e}", exc_info=True)
        return pd.DataFrame(columns=["PC", "Sector", "Continent"])


def compute_sector_tension(torsion: np.ndarray,
                           outflow: np.ndarray,
                           pc_profile: pd.DataFrame) -> pd.DataFrame:
    """
    Compute sector-level tension metrics from PC torsion and outflow.

    Torsion < 0  → geometric contraction (stress)
    High outflow → strong stress emission

    Parameters
    ----------
    torsion : np.ndarray
        Array of torsion values per PC (length = number of PCs).
    outflow : np.ndarray
        Array of total contagion outflow per PC.
    pc_profile : pd.DataFrame
        DataFrame with columns ["PC", "Sector", "Continent"].

    Returns
    -------
    pd.DataFrame
        Aggregated sector metrics with columns:
        ["Torsion", "Outflow"] (mean torsion, sum outflow).
    """
    try:
        if pc_profile is None or pc_profile.empty:
            logger.error("compute_sector_tension received empty pc_profile.")
            return pd.DataFrame(columns=["Sector", "Torsion", "Outflow"])

        if len(torsion) != len(pc_profile) or len(outflow) != len(pc_profile):
            logger.error("Length mismatch in compute_sector_tension.")
            return pd.DataFrame(columns=["Sector", "Torsion", "Outflow"])

        df = pd.DataFrame({
            "PC": pc_profile["PC"].values,
            "Sector": pc_profile["Sector"].values,
            "Torsion": torsion,
            "Outflow": outflow
        })

        agg = df.groupby("Sector").agg({
            "Torsion": "mean",
            "Outflow": "sum"
        }).reset_index()

        logger.info("Sector tension computed successfully.")
        return agg

    except Exception as e:
        logger.error(f"compute_sector_tension failed: {e}", exc_info=True)
        return pd.DataFrame(columns=["Sector", "Torsion", "Outflow"])


def compute_continent_tension(torsion: np.ndarray,
                              outflow: np.ndarray,
                              pc_profile: pd.DataFrame) -> pd.DataFrame:
    """
    Compute continent-level tension metrics from PC torsion and outflow.

    Parameters
    ----------
    torsion : np.ndarray
        Array of torsion values per PC.
    outflow : np.ndarray
        Array of total contagion outflow per PC.
    pc_profile : pd.DataFrame
        DataFrame with columns ["PC", "Sector", "Continent"].

    Returns
    -------
    pd.DataFrame
        Aggregated continent metrics with columns:
        ["Continent", "Torsion", "Outflow"].
    """
    try:
        if pc_profile is None or pc_profile.empty:
            logger.error("compute_continent_tension received empty pc_profile.")
            return pd.DataFrame(columns=["Continent", "Torsion", "Outflow"])

        if len(torsion) != len(pc_profile) or len(outflow) != len(pc_profile):
            logger.error("Length mismatch in compute_continent_tension.")
            return pd.DataFrame(columns=["Continent", "Torsion", "Outflow"])

        df = pd.DataFrame({
            "PC": pc_profile["PC"].values,
            "Continent": pc_profile["Continent"].values,
            "Torsion": torsion,
            "Outflow": outflow
        })

        agg = df.groupby("Continent").agg({
            "Torsion": "mean",
            "Outflow": "sum"
        }).reset_index()

        logger.info("Continent tension computed successfully.")
        return agg

    except Exception as e:
        logger.error(f"compute_continent_tension failed: {e}", exc_info=True)
        return pd.DataFrame(columns=["Continent", "Torsion", "Outflow"])
