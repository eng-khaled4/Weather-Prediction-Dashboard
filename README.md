# Weather Prediction Dashboard

A Streamlit dashboard for the CIS-Weather-807 weather analysis project.

## 1) Project structure

```text
Weather_Prediction_Dashboard/
├── app.py
├── requirements.txt
└── data/
    ├── country_temperature.csv
    ├── yearly_temperature.csv
    └── predictions.csv
```

## 2) Add your exported data

Copy these three files from Google Drive:
`Weather_Prediction/Dashboard_Data/`

- `country_temperature.csv`
- `yearly_temperature.csv`
- `predictions.csv`

Place them inside the `data` folder.

## 3) Run locally

Install Python, then open a terminal in this folder and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- The dashboard uses the already-evaluated Random Forest model results: RMSE=5.86, MAE=4.63, R²=0.7881.
- It visualizes the exported prediction sample; it does not retrain the model.
- The saved PySpark model is kept separately in Google Drive. This dashboard does not need to load the full Spark model to display the analysis.
- The 2026 yearly average is partial data through 29 April 2026 and should not be compared directly with complete years.
