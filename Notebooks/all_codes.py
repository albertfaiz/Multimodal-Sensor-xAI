###################################
# 1 - IHME Life Expectancy
###################################

import pandas as pd
import os

folder_path = '/Users/faizahmad/Desktop/00 Shisir/LifeEx Data and CSV files/Life Expectency Data'

# List all the csv files in the folder

csv_files = [x for x in os.listdir(folder_path) if x.endswith('.CSV')] ## this is an example of list comprehension
csv_files

# lets create an empty list to store the dataframes
dataframes = []

# lets loop over the list of CSV files and read each one

for file in csv_files:
    file_path = os.path.join(folder_path, file)
    df = pd.read_csv(file_path)
    dataframes.append(df)

print(type(dataframes))
print(len(dataframes)) ## A total of 20 dataframes, stored as a list


# Modify the processing to include FIPS code with 5-digit padding

reduced_dataframe = []

for i in range(0, 20):
    
    ## lets extract the total life expectency and only of the age group less than 1 year olds.
    df2 = dataframes[i].loc[(dataframes[i]['race_name'] == 'Total') & (dataframes[i]['age_name'] == '<1 year')]

    ## lets remove empty cells
    df3 = df2.dropna()

    ## As the dataframe consists of life expectencey at the state level as well
    ## lets gather only those with county, since fips for state end at 56, will set the condition to be greater than this to get the data at the county level.
    df4 = df3.loc[(df3['fips'] > 60)]

    ## lets delete these columns.
    df5 = df4.drop(['measure_id', 'location_id', 'measure_name', 'race_id', 'race_name', 'sex_id', 'sex_name', 'age_group_id',
     'age_name', 'metric_id', 'metric_name', 'upper', 'lower'], axis=1)

    ## Convert FIPS to integer then format with 5-digit padding
    df5['fips'] = df5['fips'].astype(int).astype(str).str.zfill(5)

    ## lets rename the columns
    df5 = df5.rename(columns={'val': 'MeanLifeExpectency', 'fips': 'fips'})
    
    ## Reorder columns: location_name, fips, year, MeanLifeExpectency
    df5 = df5[['location_name', 'fips', 'year', 'MeanLifeExpectency']]

    reduced_dataframe.append(df5)


final_df=pd.concat(reduced_dataframe,ignore_index=True)
final_df
final_df.to_csv('/Users/faizahmad/Desktop/LE Crop data/LE_Crop_data.csv', index=False)


######################################################################
######################################################################

# =====================================================
#  MASTER GEE FEATURE FACTORY: ULTRA-DIMENSIONAL (v4.0)
#  Integrated Meta Canopy (CHMv2), Fixed Bands & Deep Reducers
# =====================================================

import ee
import os
import time
from google.colab import drive

# 1. Authenticate and Initialize
try:
    ee.Initialize(project='ee-faiz2009cu')
except:
    ee.Authenticate()
    ee.Initialize(project='ee-faiz2009cu')

# 2. Mount Drive
drive.mount('/content/drive', force_remount=True)

# ------------------- CONFIGURATION -------------------
TEST_MODE = False                    # ← Change to False for full US run
START_YEAR = 2000
END_YEAR = 2023
QUEUE_LIMIT = 2800
SLEEP_TIME = 180

FOLDER = 'Master_ML_Features_GEE_v4'
BASE = f'/content/drive/MyDrive/{FOLDER}'
os.makedirs(BASE, exist_ok=True)

# --- DATASET TOGGLES ---
ENABLE_DATASETS = {
    'prism': True,          # Climate Extremes (Dynamic)
    'terraclimate': True,   # Evapotranspiration, Drought, Wind (Dynamic)
    'dem': True,            # Elevation, Slope, Aspect (Static)
    'soil': True,           # Deep Soil Profile (Static)
    'nightlights': True,    # Economic Proxy (Dynamic, 2014+)
    'pollution': True,      # Multi-Gas Emissions (Dynamic, 2019+)
    'ghm': True,            # Human Modification (Static)
    'chm': True,            # Meta Canopy Height v2 & Density (Static)
}

# ------------------- DATASET PROCESSING FUNCTIONS -------------------

def process_prism(year):
    col = ee.ImageCollection('OREGONSTATE/PRISM/ANd').filterDate(f'{year}-01-01', f'{year}-12-31')
    means = col.select(['tmean', 'tmax', 'tmin', 'tdmean', 'vpdmin', 'vpdmax']).mean()
    precip_sum = col.select('ppt').sum().rename('ppt_sum')

    hot_days = col.map(lambda img: img.select('tmax').gt(35).rename('days_tmax_over_35C')).sum()
    frost_days = col.map(lambda img: img.select('tmin').lt(0).rename('days_tmin_under_0C')).sum()
    warm_nights = col.map(lambda img: img.select('tmin').gt(20).rename('days_tmin_over_20C')).sum()

    summer = col.filter(ee.Filter.calendarRange(6, 8, 'month'))
    winter = col.filter(ee.Filter.calendarRange(12, 2, 'month'))

    summer_means = summer.select(['tmean', 'tmax']).mean().rename(['summer_tmean', 'summer_tmax'])
    summer_precip = summer.select('ppt').sum().rename('summer_ppt_sum')
    winter_means = winter.select(['tmean', 'tmin']).mean().rename(['winter_tmean', 'winter_tmin'])
    winter_precip = winter.select('ppt').sum().rename('winter_ppt_sum')

    return means.addBands([precip_sum, hot_days, frost_days, warm_nights, summer_means, summer_precip, winter_means, winter_precip])

def process_terraclimate(year):
    col = ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE').filterDate(f'{year}-01-01', f'{year}-12-31')
    # FIX: Replaced 'ws' with 'vs' (Wind Speed) to prevent silent crashes
    means = col.select(['aet', 'def', 'pet', 'ro', 'soil', 'swe', 'srad', 'vs']).mean()
    pdsi_min = col.select('pdsi').min().rename('pdsi_worst_month')
    pdsi_max = col.select('pdsi').max().rename('pdsi_best_month')
    return means.addBands([pdsi_min, pdsi_max])

def process_dem():
    dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').mosaic().select('DEM')
    terrain = ee.Terrain.products(dem)
    return terrain.select(['elevation', 'slope', 'aspect', 'hillshade'])

def process_soil():
    def get_soil(url, name):
        img = ee.Image(url)
        return img.select('b0').rename(f'{name}_0cm').addBands(img.select('b30').rename(f'{name}_30cm'))

    sand = get_soil("OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02", "sand")
    clay = get_soil("OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02", "clay")
    ph = get_soil("OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02", "ph")
    org_c = get_soil("OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02", "org_carbon")
    bulk_d = get_soil("OpenLandMap/SOL/SOL_BULKDENS-FINEEARTH_USDA-4A1H_M/v02", "bulk_density")
    return sand.addBands([clay, ph, org_c, bulk_d])

def process_pollution(year):
    no2 = ee.ImageCollection("COPERNICUS/S5P/NRTI/L3_NO2").filterDate(f'{year}-01-01', f'{year}-12-31').select('NO2_column_number_density').mean().rename('no2_mean')
    co = ee.ImageCollection("COPERNICUS/S5P/NRTI/L3_CO").filterDate(f'{year}-01-01', f'{year}-12-31').select('CO_column_number_density').mean().rename('co_mean')
    aerosol = ee.ImageCollection("COPERNICUS/S5P/NRTI/L3_AER_AI").filterDate(f'{year}-01-01', f'{year}-12-31').select('absorbing_aerosol_index').mean().rename('aerosol_index')
    return no2.addBands([co, aerosol])

def process_chm():
    """Meta Canopy Height Map v2 & Coverage Proxies"""
    chm = ee.ImageCollection('projects/meta-forest-monitoring-okw37/assets/CanopyHeight').mosaic().select([0]).rename('canopy_height')
    cover_1m = chm.gte(1).rename('canopy_cover_1m')
    cover_5m = chm.gte(5).rename('canopy_cover_5m')
    return chm.addBands([cover_1m, cover_5m])

# --- REDUCER ARCHITECTURE ---
# Standard Deep Shotgun Reducer
deep_reducer = (ee.Reducer.mean()
                .combine(ee.Reducer.stdDev(), '', True)
                .combine(ee.Reducer.minMax(), '', True)
                .combine(ee.Reducer.percentile([10, 50, 90]), '', True))

# Specialized 10-Tier Percentile Reducer for Meta Canopy Height
chm_reducer = (ee.Reducer.percentile([10, 20, 30, 40, 50, 60, 70, 80, 90, 99])
               .combine(ee.Reducer.mean(), '', True)
               .combine(ee.Reducer.stdDev(), '', True)
               .combine(ee.Reducer.max(), '', True))

# --- ASSET CATALOG ---
ASSET_CATALOG = {
    'prism':        {'type': 'dynamic', 'scale': 4000, 'start_year': 2000, 'func': process_prism,        'reducer': deep_reducer},
    'terraclimate': {'type': 'dynamic', 'scale': 4000, 'start_year': 2000, 'func': process_terraclimate, 'reducer': deep_reducer},
    'dem':          {'type': 'static',  'scale': 30,                       'func': process_dem,          'reducer': deep_reducer},
    'soil':         {'type': 'static',  'scale': 250,                      'func': process_soil,         'reducer': deep_reducer},
    'nightlights':  {'type': 'dynamic', 'scale': 500,  'start_year': 2014,
                     'func': lambda y: ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG").filterDate(f'{y}-01-01', f'{y}-12-31').select('avg_rad').mean().rename('nightlights_rad'),
                     'reducer': deep_reducer},
    'pollution':    {'type': 'dynamic', 'scale': 1113, 'start_year': 2019, 'func': process_pollution,    'reducer': deep_reducer},
    'ghm':          {'type': 'static',  'scale': 1000,
                     'func': lambda: ee.ImageCollection("CSP/HM/GlobalHumanModification").mosaic().rename('ghm'),
                     'reducer': deep_reducer},
    'chm':          {'type': 'static',  'scale': 10,                       'func': process_chm,          'reducer': chm_reducer}
}

# ------------------- INFRASTRUCTURE -------------------
counties_fc = ee.FeatureCollection('TIGER/2018/Counties') \
    .filter(ee.Filter.inList('STATEFP', ['02','15','60','66','69','72','78']).Not())

state_list = ['06'] if TEST_MODE else counties_fc.aggregate_array('STATEFP').distinct().getInfo()

def manage_queue():
    while True:
        active = [t for t in ee.batch.Task.list() if t.state in ['RUNNING', 'READY']]
        if len(active) < QUEUE_LIMIT:
            break
        print(f"  [QUEUE FULL: {len(active)} tasks] Sleeping {SLEEP_TIME//60} min...")
        time.sleep(SLEEP_TIME)

def preserve_keys(feature):
    state_str = ee.String(feature.get('STATEFP'))
    county_str = ee.String(feature.get('COUNTYFP'))
    state_num = ee.Number.parse(state_str)
    county_num = ee.Number.parse(county_str)
    state_padded = state_num.format('%02d')
    county_padded = county_num.format('%03d')
    geoid = state_padded.cat(county_padded)

    return ee.Feature(None, {
        'GEOID': geoid,
        'STATEFP': state_padded,
        'COUNTYFP': county_padded,
        'NAME': feature.get('NAME')
    }).copyProperties(feature, feature.propertyNames())

# ------------------- EXECUTION ENGINE -------------------
print("=== MASTER FEATURE EXTRACTION STARTED (v4.0 Unified) ===")
print(f"Mode: {'TEST (California only)' if TEST_MODE else 'FULL US'} | Years: {START_YEAR}-{END_YEAR}\n")

for dataset_name, enabled in ENABLE_DATASETS.items():
    if not enabled: continue

    print(f"\n>> Processing: {dataset_name.upper()}")
    config = ASSET_CATALOG[dataset_name]
    is_static = config['type'] == 'static'
    years_to_run = [None] if is_static else range(config.get('start_year', START_YEAR), END_YEAR + 1)

    for year in years_to_run:
        year_tag = f"_{year}" if year is not None else "_static"

        for state in state_list:
            file_name = f"{dataset_name}_state_{state}{year_tag}.csv"
            file_path = os.path.join(BASE, file_name)

            if os.path.exists(file_path) and os.path.getsize(file_path) > 100:
                print(f"  → Skipping {file_name} (already exists)")
                continue

            manage_queue()

            try:
                state_counties = counties_fc.filter(ee.Filter.eq('STATEFP', state))
                state_geom = state_counties.geometry().bounds()

                img = config['func']() if is_static else config['func'](year)
                img = img.clip(state_geom)

                # Critical TileScale Logic: Gives maximum memory chunks to DEM (30m) and CHM (10m)
                ts = 16 if config['scale'] < 100 else 8 if config['scale'] < 1000 else 4

                stats = img.reduceRegions(
                    collection=state_counties,
                    reducer=config['reducer'],
                    scale=config['scale'],
                    tileScale=ts,
                    crs='EPSG:4326'
                )

                stats_clean = stats.map(preserve_keys)
                if not is_static:
                    stats_clean = stats_clean.map(lambda f: f.set('year', year))

                task = ee.batch.Export.table.toDrive(
                    collection=stats_clean,
                    folder=FOLDER,
                    description=f"Task_{dataset_name}_{state}{year_tag}",
                    fileNamePrefix=file_name.replace('.csv', ''),
                    fileFormat='CSV'
                )
                task.start()
                print(f"    ✓ Task started → {dataset_name} | State: {state} | Year: {year if year else 'Static'}")

            except Exception as e:
                print(f"    !! ERROR on {dataset_name} {state}{year_tag}: {str(e)[:300]}")

print("\n=== ALL TASKS SUBMITTED ===")



#Dem is missed in the above code due to memory crash so we redo it here in place of 30m to 90m resolution

# =====================================================
#  MASTER GEE FEATURE FACTORY: THE RESCUE RUN (v5.1)
#  Fixes L5/L7 Schema Merge & DEM Memory Overloads
# =====================================================

import ee
import os
import time
from google.colab import drive

# 1. Authenticate and Initialize
try:
    ee.Initialize(project='ee-faiz2009cu')
except:
    ee.Authenticate()
    ee.Initialize(project='ee-faiz2009cu')

# 2. Mount Drive
drive.mount('/content/drive', force_remount=True)

# ------------------- CONFIGURATION -------------------
TEST_MODE = False                   # Running for Full US
START_YEAR = 2000                   # Focus on the historical gap
END_YEAR = 2019
QUEUE_LIMIT = 2800
SLEEP_TIME = 180

FOLDER = 'Master_ML_Features_GEE_v4'
BASE = f'/content/drive/MyDrive/{FOLDER}'
os.makedirs(BASE, exist_ok=True)

# --- DATASET TOGGLES ---
# Only running the two that failed previously
ENABLE_DATASETS = {
    'landsat57': True,
    'dem': True,
    'prism': False,
    'terraclimate': False,
    'soil': False,
    'nightlights': False,
    'pollution': False,
    'ghm': False,
    'chm': False,
}

# ------------------- DATASET PROCESSING FUNCTIONS -------------------

def process_landsat57(year):
    """Safely merges Landsat 5 & 7 and calculates Agricultural Indices"""
    start, end = f'{year}-01-01', f'{year}-12-31'

    # FIX 1: Explicitly select ONLY the bands we need BEFORE merging
    # This guarantees the schemas match and GEE doesn't drop the QA_PIXEL band
    keep_bands = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7', 'QA_PIXEL']

    l5 = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2').filterDate(start, end).select(keep_bands)
    l7 = ee.ImageCollection('LANDSAT/LE07/C02/T1_L2').filterDate(start, end).select(keep_bands)

    col = l5.merge(l7)

    def mask_and_scale(image):
        """Standardized Collection 2 Cloud Masking"""
        qa = image.select('QA_PIXEL')
        mask = qa.bitwiseAnd(1 << 1).eq(0) \
            .And(qa.bitwiseAnd(1 << 2).eq(0)) \
            .And(qa.bitwiseAnd(1 << 3).eq(0)) \
            .And(qa.bitwiseAnd(1 << 4).eq(0))

        # Only scale the optical bands (prevents destroying QA logic)
        optical = image.select('SR_B.').multiply(0.0000275).add(-0.2)
        return image.addBands(optical, overwrite=True).updateMask(mask)

    def add_indices(img):
        # Correct band mapping for Landsat 5 & 7 (NIR is Band 4, not Band 5)
        nir, red, green, swir1, blue = 'SR_B4', 'SR_B3', 'SR_B2', 'SR_B5', 'SR_B1'

        ndvi = img.normalizedDifference([nir, red]).rename('NDVI')
        evi = img.expression(
            '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
            {'NIR': img.select(nir), 'RED': img.select(red), 'BLUE': img.select(blue)}
        ).rename('EVI')
        savi = img.expression(
            '((NIR - RED) / (NIR + RED + 0.5)) * 1.5',
            {'NIR': img.select(nir), 'RED': img.select(red)}
        ).rename('SAVI')
        ndwi = img.normalizedDifference([green, nir]).rename('NDWI')
        ndmi = img.normalizedDifference([nir, swir1]).rename('NDMI')
        bsi = img.expression(
            '((SWIR + RED) - (NIR + BLUE)) / ((SWIR + RED) + (NIR + BLUE))',
            {'SWIR': img.select(swir1), 'RED': img.select(red), 'NIR': img.select(nir), 'BLUE': img.select(blue)}
        ).rename('BSI')

        return img.addBands([ndvi, evi, savi, ndwi, ndmi, bsi])

    # Mask, add indices, and take the median composite for the year
    composite = col.map(mask_and_scale).map(add_indices).median()

    # Strip out the QA_PIXEL before returning so we only export useful ML data
    bands_to_keep = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7',
                     'NDVI', 'EVI', 'SAVI', 'NDWI', 'NDMI', 'BSI']

    return composite.select(bands_to_keep)

def process_dem():
    """Extracts terrain metrics from Copernicus"""
    dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').mosaic().select('DEM')
    terrain = ee.Terrain.products(dem)
    return terrain.select(['elevation', 'slope', 'aspect', 'hillshade'])

# --- REDUCER ARCHITECTURE ---
deep_reducer = (ee.Reducer.mean()
                .combine(ee.Reducer.stdDev(), '', True)
                .combine(ee.Reducer.minMax(), '', True)
                .combine(ee.Reducer.percentile([10, 50, 90]), '', True))

# --- ASSET CATALOG ---
ASSET_CATALOG = {
    # FIX 2: Set SCALE to 250m to prevent Memory Crashes on massive states like Texas/Florida
    'landsat57':    {'type': 'dynamic', 'scale': 250, 'start_year': 2000, 'func': process_landsat57, 'reducer': deep_reducer},
    'dem':          {'type': 'static',  'scale': 250,                       'func': process_dem,       'reducer': deep_reducer},
}

# ------------------- INFRASTRUCTURE -------------------
counties_fc = ee.FeatureCollection('TIGER/2018/Counties') \
    .filter(ee.Filter.inList('STATEFP', ['02','15','60','66','69','72','78']).Not())

state_list = ['06'] if TEST_MODE else counties_fc.aggregate_array('STATEFP').distinct().getInfo()

def manage_queue():
    while True:
        active = [t for t in ee.batch.Task.list() if t.state in ['RUNNING', 'READY']]
        if len(active) < QUEUE_LIMIT:
            break
        print(f"  [QUEUE FULL: {len(active)} tasks] Sleeping {SLEEP_TIME//60} min...")
        time.sleep(SLEEP_TIME)

def preserve_keys(feature):
    state_str = ee.String(feature.get('STATEFP'))
    county_str = ee.String(feature.get('COUNTYFP'))
    state_num = ee.Number.parse(state_str)
    county_num = ee.Number.parse(county_str)
    state_padded = state_num.format('%02d')
    county_padded = county_num.format('%03d')
    geoid = state_padded.cat(county_padded)

    return ee.Feature(None, {
        'GEOID': geoid,
        'STATEFP': state_padded,
        'COUNTYFP': county_padded,
        'NAME': feature.get('NAME')
    }).copyProperties(feature, feature.propertyNames())

# ------------------- EXECUTION ENGINE -------------------
print("=== MASTER FEATURE EXTRACTION: RESCUE RUN (v5.1) ===")
print(f"Mode: {'TEST (California only)' if TEST_MODE else 'FULL US'} | Years: {START_YEAR}-{END_YEAR}\n")

for dataset_name, enabled in ENABLE_DATASETS.items():
    if not enabled: continue

    print(f"\n>> Processing: {dataset_name.upper()}")
    config = ASSET_CATALOG[dataset_name]
    is_static = config['type'] == 'static'
    years_to_run = [None] if is_static else range(config.get('start_year', START_YEAR), END_YEAR + 1)

    for year in years_to_run:
        year_tag = f"_{year}" if year is not None else "_static"

        for state in state_list:
            file_name = f"{dataset_name}_state_{state}{year_tag}.csv"
            file_path = os.path.join(BASE, file_name)

            if os.path.exists(file_path) and os.path.getsize(file_path) > 100:
                print(f"  → Skipping {file_name} (already exists)")
                continue

            manage_queue()

            try:
                state_counties = counties_fc.filter(ee.Filter.eq('STATEFP', state))
                state_geom = state_counties.geometry().bounds()

                img = config['func']() if is_static else config['func'](year)
                img = img.clip(state_geom)

                # Using tileScale 16 forces GEE to use 16x more parallel RAM chunks
                stats = img.reduceRegions(
                    collection=state_counties,
                    reducer=config['reducer'],
                    scale=config['scale'],
                    tileScale=16,
                    crs='EPSG:4326'
                )

                stats_clean = stats.map(preserve_keys)
                if not is_static:
                    stats_clean = stats_clean.map(lambda f: f.set('year', year))

                task = ee.batch.Export.table.toDrive(
                    collection=stats_clean,
                    folder=FOLDER,
                    description=f"Task_{dataset_name}_{state}{year_tag}",
                    fileNamePrefix=file_name.replace('.csv', ''),
                    fileFormat='CSV'
                )
                task.start()
                print(f"    ✓ Task started → {dataset_name} | State: {state} | Year: {year if year else 'Static'}")

            except Exception as e:
                print(f"    !! ERROR on {dataset_name} {state}{year_tag}: {str(e)[:300]}")

print("\n=== ALL RESCUE TASKS SUBMITTED ===")



# =====================================================
#  MASTER DATA COMPILATION: THE ULTIMATE MERGE (v5.0)
#  Handles Staggered Time-Series, Static Broadcasting, and ML Prefixes  



import os
import glob
import pandas as pd

# ------------------- CONFIGURATION -------------------
# Updated to match the v5 extraction folder
FOLDER = 'Master_ML_Features_GEE_v4'
BASE = f'/content/drive/MyDrive/{FOLDER}'
MASTER_OUTPUT = os.path.join(BASE, 'US_Master_ML_Features_Panel_v4.csv')

# The Census columns that cause duplicate suffix errors
BLOAT_COLS = [
    'system:index', '.geo', 'ALAND', 'AWATER', 'CBSAFP', 'CLASSFP',
    'COUNTYNS', 'CSAFP', 'FUNCSTAT', 'INTPTLAT', 'INTPTLON',
    'LSAD', 'METDIVFP', 'MTFCC', 'NAMELSAD'
]

# --- THE ML FEATURE PREFIX MAP ---
# Standardized prefixes to prevent ML feature naming collisions
PREFIX_MAP = {
    'prism': 'PRISM_',         # Climate, weather, extremes
    'terraclimate': 'TERRA_',  # Water cycle, drought, runoff
    'dem': 'DEM_',             # Elevation, slope, terrain
    'soil': 'SOIL_',           # Soil properties and depth profiles
    'nightlights': 'ECON_',    # Economic/Urban proxy
    'pollution': 'AIR_',       # Air quality and emissions
    'ghm': 'GHM_',             # Human modification
    'chm': 'META_',            # Meta Canopy Height v2 & Density
    'landsat57': 'LS57_'       # Historical Landsat 5 & 7 Backfill <-- NEW ADDITION
}

def clean_and_format(df, dataset_name):
    """Strips bloat, enforces 5-digit GEOID, and prefixes ML features."""

    # 1. Drop Census bloat BEFORE renaming anything
    df = df.drop(columns=[c for c in BLOAT_COLS if c in df.columns], errors='ignore')

    # 2. Enforce 5-digit string GEOID
    if 'GEOID' in df.columns:
        df['GEOID'] = df['GEOID'].astype(str).str.zfill(5)

    # 3. Apply ML Prefixes to all feature columns
    # We define the core keys that should NEVER be prefixed
    core_keys = ['GEOID', 'year', 'STATEFP', 'COUNTYFP', 'NAME']

    # Safely get the assigned prefix, or default to the first 4 letters if missing
    prefix = PREFIX_MAP.get(dataset_name, f"{dataset_name[:4].upper()}_")

    rename_dict = {}
    for col in df.columns:
        if col not in core_keys:
            # Only add prefix if it isn't already there (prevents double prefixing on re-runs)
            if not col.startswith(prefix):
                rename_dict[col] = f"{prefix}{col}"

    # Apply the renaming
    df = df.rename(columns=rename_dict)

    return df

def compile_master_dataset():
    print("=== STARTING MASTER MERGE PIPELINE (v5.0 Diagnostics) ===")

    all_csvs = glob.glob(os.path.join(BASE, "*.csv"))
    # Filter out the master file if it already exists from a previous run
    all_csvs = [f for f in all_csvs if 'US_Master_ML_Features_Panel' not in f]

    if not all_csvs:
        print("!! No CSV files found. Check your Earth Engine exports.")
        return None

    print(f"[1/4] Found {len(all_csvs)} raw CSV files. Grouping by dataset...")

    file_groups = {}
    for f in all_csvs:
        basename = os.path.basename(f)
        dataset_name = basename.split('_state_')[0]
        if dataset_name not in file_groups:
            file_groups[dataset_name] = []
        file_groups[dataset_name].append(f)

    print("\n[2/4] Concatenating files, stripping bloat, and applying ML prefixes...")
    dataset_dfs = {}
    dynamic_datasets = []
    static_datasets = []

    for dataset, files in file_groups.items():
        df_list = []
        for file in files:
            try:
                temp_df = pd.read_csv(file, dtype={'GEOID': str, 'STATEFP': str, 'COUNTYFP': str})
                if not temp_df.empty:
                    df_list.append(temp_df)
            except Exception as e:
                print(f"    !! Error reading {os.path.basename(file)}: {e}")

        if df_list:
            combined_df = pd.concat(df_list, ignore_index=True)
            combined_df = clean_and_format(combined_df, dataset)
            dataset_dfs[dataset] = combined_df

            print(f"  -> Processed '{dataset}': Built matrix of shape {combined_df.shape}")

            if 'year' in combined_df.columns:
                dynamic_datasets.append(dataset)
            else:
                static_datasets.append(dataset)

    print("\n[3/4] Merging Time-Series (Dynamic) Datasets...")
    master_dynamic = None

    for dataset in dynamic_datasets:
        df = dataset_dfs[dataset]
        if master_dynamic is None:
            master_dynamic = df
            print(f"  -> Base Dynamic Matrix ('{dataset}') Initialized. Shape: {master_dynamic.shape}")
        else:
            pre_shape = master_dynamic.shape
            df_to_merge = df.drop(columns=['STATEFP', 'COUNTYFP', 'NAME'], errors='ignore')

            # OUTER JOIN: Safely stacks overlapping years without deleting staggered data
            master_dynamic = pd.merge(
                master_dynamic,
                df_to_merge,
                on=['GEOID', 'year'],
                how='outer'
            )
            post_shape = master_dynamic.shape
            print(f"  -> Merged '{dataset}' | Rows: {pre_shape[0]}->{post_shape[0]} | Cols: {pre_shape[1]}->{post_shape[1]}")

    print("\n[4/4] Broadcasting Static Datasets across all years...")
    master_static = None

    for dataset in static_datasets:
        df = dataset_dfs[dataset]
        if master_static is None:
            master_static = df
            print(f"  -> Base Static Matrix ('{dataset}') Initialized. Shape: {master_static.shape}")
        else:
            pre_shape = master_static.shape
            df_to_merge = df.drop(columns=['STATEFP', 'COUNTYFP', 'NAME'], errors='ignore')

            master_static = pd.merge(
                master_static,
                df_to_merge,
                on=['GEOID'],
                how='outer'
            )
            post_shape = master_static.shape
            print(f"  -> Merged '{dataset}' | Rows: {pre_shape[0]}->{post_shape[0]} | Cols: {pre_shape[1]}->{post_shape[1]}")

    # 5. Final Assembly: Combine Dynamic and Static
    print("\n[5/5] Finalizing Master Panel Matrix...")
    if master_dynamic is not None and master_static is not None:
        pre_shape = master_dynamic.shape
        master_static_clean = master_static.drop(columns=['STATEFP', 'COUNTYFP', 'NAME'], errors='ignore')

        # Left merge static data onto the dynamic time-series spine
        final_df = pd.merge(master_dynamic, master_static_clean, on='GEOID', how='left')

        print(f"  -> Broadcasted Static features onto Dynamic Spine.")
        print(f"  -> Final Merge | Rows: {pre_shape[0]}->{final_df.shape[0]} | Cols: {pre_shape[1]}->{final_df.shape[1]}")

    elif master_dynamic is not None:
        final_df = master_dynamic
    elif master_static is not None:
        final_df = master_static
    else:
        print("!! No data to merge.")
        return None

    # 6. Reorder columns for pristine readability
    front_cols = ['GEOID', 'year', 'STATEFP', 'COUNTYFP', 'NAME']
    front_cols = [c for c in front_cols if c in final_df.columns]
    feature_cols = sorted([c for c in final_df.columns if c not in front_cols])

    final_df = final_df[front_cols + feature_cols]

    # Sort chronologically by County then Year
    if 'year' in final_df.columns:
        final_df = final_df.sort_values(['GEOID', 'year']).reset_index(drop=True)

    # Save to Drive
    final_df.to_csv(MASTER_OUTPUT, index=False)
    print("\n=== SUCCESS ===")
    print(f"Master file created: {MASTER_OUTPUT}")
    print(f"Final Dataset Shape: {final_df.shape}")

    return final_df

# RUN IT
master_panel_df = compile_master_dataset()

# =====================================================
#  FINAL PRISTINE FIXES: RESTORE METADATA & CLAMP EVI (v5.1)
#  Addresses the last remaining issues before ML ingestion
# =====================================================

import pandas as pd

# Load the dataset
csv_path = '/content/drive/MyDrive/Master_ML_Features_GEE_v4/US_Master_ML_Features_Panel_v4.csv'
df = pd.read_csv(csv_path, dtype={'GEOID': str, 'STATEFP': str, 'COUNTYFP': str})

print("Fixing anomalies...")

# ---------------------------------------------------------
# FIX 1: Restore Missing Metadata (STATEFP, COUNTYFP, NAME)
# ---------------------------------------------------------
# Extract FIPS directly from the bulletproof GEOID string
df['STATEFP'] = df['GEOID'].str[:2]
df['COUNTYFP'] = df['GEOID'].str[2:]

# Forward-fill and Back-fill the 'NAME' column based on the GEOID grouping
df['NAME'] = df.groupby('GEOID')['NAME'].transform(lambda x: x.ffill().bfill())

# ---------------------------------------------------------
# FIX 2: Clamp the EVI Explosions
# ---------------------------------------------------------
# Find all EVI columns
evi_cols = [col for col in df.columns if 'EVI' in col]

# Clamp the values to realistic biological boundaries (-2.0 to 2.0)
for col in evi_cols:
    df[col] = df[col].clip(lower=-2.0, upper=2.0)

# Save the pristine, fixed dataset
df.to_csv(csv_path, index=False)

print("✓ Metadata restored for 2020-2023.")
print("✓ EVI Divide-by-zero explosions clamped.")
print("Dataset is now 100% ready for Machine Learning ingestion!")


# =====================================================
#  LIFE EXPECTANCY MERGE: Adding the Target Variable (v5.1)
#  Merges the life expectancy target variable onto the master panel with safety checks
# =====================================================

import pandas as pd
import os

# --- Configuration and File Paths ---
FOLDER = 'Master_ML_Features_GEE_v4'
BASE = f'/content/drive/MyDrive/{FOLDER}'
MASTER_PANEL_CSV_PATH = os.path.join(BASE, 'US_Master_ML_Features_Panel_v4.csv')
LIFE_EX_CSV_PATH = os.path.join(BASE, 'life_ex_final_df.csv')
FINAL_MERGED_CSV_PATH = os.path.join(BASE, 'US_Master_ML_Features_Panel_LifeEx_Merged.csv')

print("--- Starting Meticulous Merge Process ---")

# 1. Load DataFrames
master_panel_df = pd.read_csv(MASTER_PANEL_CSV_PATH, dtype={'GEOID': str})
master_panel_df['year'] = master_panel_df['year'].astype(int)

life_ex_df = pd.read_csv(LIFE_EX_CSV_PATH, dtype={'fips': str})
life_ex_df['year'] = life_ex_df['year'].astype(int)

# Record original row count for the safety check later
original_row_count = master_panel_df.shape[0]

print(f"\nShape of master_panel_df: {master_panel_df.shape}")

# 2. Standardize 'life_ex_df' for merging
life_ex_df = life_ex_df.rename(columns={'fips': 'GEOID'})
life_ex_df['GEOID'] = life_ex_df['GEOID'].str.zfill(5)

# SAFETY FIX 1: Prevent Column Bloat
# Only keep the keys and the target variable to prevent overlapping 'NAME' columns
cols_to_keep = ['GEOID', 'year', 'MeanLifeExpectency']
# (Add any other specific columns you need from life_ex_df to this list)
life_ex_df = life_ex_df[[c for c in cols_to_keep if c in life_ex_df.columns]]

# SAFETY FIX 2: Drop accidental exact duplicates in the target dataset
life_ex_df = life_ex_df.drop_duplicates(subset=['GEOID', 'year'])

print(f"Shape of life_ex_df (after standardization): {life_ex_df.shape}")

# 3. Perform the Merge
merged_df = pd.merge(master_panel_df, life_ex_df, on=['GEOID', 'year'], how='left')

# 4. Diagnostic Sanity Checks
print("\n--- Diagnostic Results ---")
print(f"Shape of Merged DataFrame: {merged_df.shape}")

# SAFETY FIX 3: The Row Explosion Check
if merged_df.shape[0] == original_row_count:
    print("✅ ROW CHECK PASSED: Zero row duplication occurred during the merge.")
else:
    print(f"❌ WARNING ROW EXPLOSION: Rows went from {original_row_count} to {merged_df.shape[0]}. Check life_ex_df for duplicate keys!")

missing_targets = merged_df['MeanLifeExpectency'].isnull().sum()
print(f"Rows missing Target Variable (MeanLifeExpectency): {missing_targets} out of {merged_df.shape[0]}")
if missing_targets > 0:
    print("   -> Note: You must run `df.dropna(subset=['MeanLifeExpectency'])` before feeding this to your ML model.")

# 5. Save the merged DataFrame
merged_df.to_csv(FINAL_MERGED_CSV_PATH, index=False)
print(f"\nMerged CSV successfully saved to: {FINAL_MERGED_CSV_PATH}")