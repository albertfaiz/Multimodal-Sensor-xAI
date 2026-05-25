# Multimodal-Sensor-xAI

# Beyond Temperature: Atmospheric Moisture Dominates Environmental Predictors of US Life Expectancy

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Official repository for the paper **"Beyond Temperature: Atmospheric Moisture Dominates Environmental Predictors of US Life Expectancy in a 20-Year Multimodal Framework"** (2025).

## Overview
This repository contains the complete multimodal machine learning framework (LightGBM, XGBoost, Random Forest) and TreeSHAP interventional attribution pipeline used to predict US county-level life expectancy from an 8-modality satellite and environmental panel (2000–2019).

## Data Availability
The full dataset (61,540 observations, 403 features) is hosted on Zenodo: [Insert Zenodo Link Here]. To run this code, download the data from Zenodo and place it in the `data/` directory.

## Repository Structure
* `src/data_prep/`: Google Earth Engine extraction and preprocessing pipelines.
* `src/models/`: Training scripts with spatial grouped k-fold cross-validation.
* `src/evaluation/`: TreeSHAP attribution and ablation study generation.

## Installation & Setup
```bash
git clone [https://github.com/albertfaiz/YOUR_REPO_NAME.git](https://github.com/albertfaiz/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME
conda env create -f environment.yml
conda activate life-expectancy-ml
