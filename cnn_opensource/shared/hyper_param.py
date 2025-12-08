# Primary feature configuration replicated for the open-source package.
NUM_FEATURE: int = 10
# Backward-compat alias used by some legacy scripts.
NUM_FEATRUE: int = NUM_FEATURE

# Wind training CSVs ordered by year.
WIND_DATA_FILES = [
    "2019train_data_wind.csv",
    "2020train_data_wind.csv",
    "2021train_data_wind.csv",
    "2022train_data_wind.csv",
    "2023train_data_wind.csv",
]
# Temperature training CSVs ordered by year.
TEMPERATURE_DATA_FILES = [
    "2019train_data_T2.csv",
    "2020train_data_T2.csv",
    "2021train_data_T2.csv",
    "2022train_data_T2.csv",
    "2023train_data_T2.csv",
]
# Supported years corresponding to the files above.
YEAR = [
    "2019",
    "2020",
    "2021",
    "2022",
    "2023",
]

# Average yearly temperature values appended to the static feature vector.
YAER_AVG_TEMP = {
    "2019": 29.88,
    "2020": 27.25,
    "2021": 34.13,
    "2022": 36.38,
    "2023": 33.25,
}
