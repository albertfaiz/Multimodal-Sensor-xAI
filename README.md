# Multimodal-Sensor-xAI

# Beyond Temperature: Atmospheric Moisture Dominates Environmental Predictors of US Life Expectancy

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20602064.svg)](https://doi.org/10.5281/zenodo.20602064)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Official repository for the paper **"Beyond Temperature: Atmospheric Moisture Dominates Environmental Predictors of US Life Expectancy in a 20-Year Multimodal Framework"** (2026).

## Overview
This repository contains the complete multimodal machine learning framework (LightGBM, XGBoost, Random Forest) and TreeSHAP interventional attribution pipeline used to predict US county-level life expectancy from an 8-modality satellite and environmental panel (2000–2019).

## Data Availability
The full dataset (61,540 observations, 403 features) is hosted on Zenodo: [10.5281/zenodo.20602064](https://doi.org/10.5281/zenodo.20602064). To run this code, download the `data2p.csv` file from Zenodo and place it in the `data/` directory.

## Repository Structure
* `src/data_prep/`: Google Earth Engine extraction and preprocessing pipelines.
* `src/models/`: Training scripts with spatial grouped k-fold cross-validation. Counties grouped by FIPS to strictly prevent spatial leakage.
* `src/evaluation/`: TreeSHAP attribution and ablation study generation.

## Installation & Setup
```bash
git clone [https://github.com/albertfaiz/Multimodal-Sensor-xAI.git](https://github.com/albertfaiz/Multimodal-Sensor-xAI.git)
cd Multimodal-Sensor-xAI
conda env create -f environment.yml
conda activate life-expectancy-ml
