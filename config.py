"""Paths and run settings. Edit this file, not the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# PISA 2022 Student Questionnaire public-use file (see data/README.md)
SAV = ROOT / "CY08MSP_STU_QQQ.SAV"

# Chapter 19 annex tables of the PISA 2022 Technical Report
OECD_TABLES = ROOT / "data" / "oecd_tables" / "tablas_capitulo19_oecd.xlsx"

DERIVED = ROOT / "data" / "derived"
FIGURES = ROOT / "figures"

# Country-level fits
MIN_N = 1000          # minimum students per country
MAX_ITER = 60         # EM iteration cap for the country-level fits
QUAD = (15, 11)       # quadrature nodes, general x method factor
