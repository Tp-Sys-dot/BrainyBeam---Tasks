# Industrial Predictive Maintenance Using Sensor Data, Anomaly Detection and Deep Learning

MCA Project - Parul University, 2026-27

Name: Taraprasad Panda
Company: Brainybeam Info-Tech Pvt Ltd, Ahmedabad
External guide: Sagar Jasani

## About

In this project I am building a system that uses sensor data from machines to find abnormal behaviour and predict when a machine may fail. Later I will also estimate remaining useful life, give a health score to each machine and make a Streamlit dashboard to show everything.

## Dataset

I am using the Microsoft Azure Predictive Maintenance dataset from Kaggle:
https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance

It has 5 files:
- PdM_telemetry.csv - hourly sensor readings (volt, rotate, pressure, vibration) of 100 machines for the year 2015
- PdM_errors.csv - error logs
- PdM_maint.csv - maintenance records
- PdM_failures.csv - failure records
- PdM_machines.csv - machine model and age

The data files are not uploaded here because they are big. Download them from the link and keep them in a folder named `data`.

## Week 01

Task: collect sensor history with machine IDs, failure events and maintenance records, make manifests, define observation windows and keep some machines separate for testing.

What I did (code is in `week01/week01_manifest.py`):

1. Loaded all 5 files and converted the date columns.
2. Made a manifest file with one row per machine. It has the machine model, age, start and end date of data, number of readings, number of failures and maintenance records, failure dates and which components failed.
3. Added failure labels to the hourly sensor data (will the machine fail in next 24 hours and in next 7 days).
4. Set the observation window as 24 hours of past sensor data. The model will predict failure in the next 24 hours and 7 days.
5. Kept some full machines aside for testing, so the test machines are never seen during training. I split by machine and not by row because otherwise data from the same machine would go in both train and test. Random seed is 42.

Split result:
- Train: 68 machines
- Validation: 11 machines
- Test (kept aside): 21 machines

Output files in `week01/`:
- equipment_manifest.csv
- observation_config.json

The full labelled sensor file (sensor_labels.csv) is about 94 MB so I did not upload it. It gets created when the script is run.

## How to run

```
pip install pandas numpy
python week01/week01_manifest.py
```

Put the 5 csv files in the `data` folder before running.

## Progress

- [x] Week 01 - data collection, manifests, observation windows, test machines
- [ ] Week 02 - data cleaning and preprocessing
- [ ] Remaining modules
