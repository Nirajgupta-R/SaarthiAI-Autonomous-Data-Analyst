# SaarthiAI — Autonomous Data Analyst

**Turn raw business data into actionable insights.**

SaarthiAI is a web-based data analytics platform that helps users explore business datasets, understand performance, identify unusual patterns, and generate reports from CSV and Excel files.

<p align="center">
  <a href="https://saarthiai-autonomous-data-analyst.onrender.com">Live Demo</a> ·
  <a href="https://github.com/Nirajgupta-R/SaarthiAI-Autonomous-Data-Analyst">GitHub Repository</a>
</p>

---

## Overview

Traditional data analysis often involves several separate steps: loading a dataset, checking data quality, calculating KPIs, exploring trends, investigating losses, and preparing reports.

SaarthiAI brings these workflows together in one dashboard. Upload a supported dataset or explore the demo environment, then use the platform's analytical features to understand the data.

## Key Features

- **Dataset upload** — work with CSV and Excel datasets.
- **Data profiling** — inspect dataset dimensions, columns, and basic data characteristics.
- **Data quality checks** — review data-quality indicators and mapped fields.
- **Business KPIs** — view key metrics and financial performance indicators.
- **Interactive analytics** — explore business performance through dashboard visualisations.
- **Forecasting** — examine forecast outputs based on available historical data.
- **Anomaly detection** — identify unusual patterns that may need investigation.
- **Loss investigation** — explore loss-making categories and products where the required fields are available.
- **PDF reports** — generate downloadable analytical reports.
- **Analysis history** — review saved analysis activity and execution traces when signed-in history is available.

> **Note:** Available metrics and analyses depend on the columns, quality, and time coverage of the uploaded dataset. For example, net profit or cost metrics cannot be calculated when the necessary source fields are missing.

## Live Demo

**Application:** https://saarthiai-autonomous-data-analyst.onrender.com

The live deployment may take a short time to wake up when using a free hosting instance. Use the demo environment to explore the dashboard without uploading your own file.

## Technology Stack

| Area | Technology |
|---|---|
| Backend | Python, FastAPI |
| Web server | Uvicorn |
| Data processing | Pandas, NumPy |
| Visualisation | Matplotlib and browser-based dashboard charts |
| Data input | CSV, Excel |
| Reporting | PDF report generation |
| Version control | Git and GitHub |
| Deployment | Render |

## Application Workflow

1. Open the dashboard and select the demo dataset or upload a CSV/Excel file.
2. SaarthiAI reads the dataset and prepares its available fields for analysis.
3. Review the data profile, quality indicators, and mapped columns.
4. Explore KPIs and financial performance.
5. Run available forecasting, anomaly, and loss-investigation analyses.
6. Generate and download a PDF report.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Nirajgupta-R/SaarthiAI-Autonomous-Data-Analyst.git
cd SaarthiAI-Autonomous-Data-Analyst
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the project interpreter directly using `.\.venv\Scripts\python.exe`.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

If your local setup requires environment variables, create a `.env` file in the project root and add the values expected by your deployment or local configuration. Do not commit API keys, passwords, tokens, or other secrets.

### 5. Start the application

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open the local address:

```text
http://127.0.0.1:8000
```

To stop the server, press `Ctrl + C` in the terminal.

## Project Structure

The repository is organised into modules for the application, backend services, analytics, reporting, and frontend assets. The exact contents may evolve as development continues.

```text
SaarthiAI/
├── agents/
├── analytics/
├── backend/
│   ├── lib/
│   └── services/
├── database/
├── datasets/
├── llm/
├── reports/
├── static/
├── templates/
├── tests/
├── app.py
├── requirements.txt
└── README.md
```

## Data and Configuration Notes

- Use datasets that you are authorised to process.
- Keep credentials and private configuration in environment variables or a local `.env` file.
- Do not upload confidential or personally identifiable data to a demo or shared environment unless you have permission and have reviewed the environment's data-handling requirements.
- Analytical results depend on the quality and completeness of the input dataset.

## Current Status

SaarthiAI has a deployed web application with dataset handling, dashboard analytics, financial analysis, forecasting, anomaly detection, loss investigation, data-quality indicators, and PDF reporting.

The project is under active improvement. Features and implementation details may change as testing and development continue.

## Roadmap

- Improve dashboard responsiveness and accessibility.
- Expand automated tests for upload and analysis workflows.
- Improve error handling and guidance for unsupported or incomplete datasets.
- Continue refining analytical explanations and report presentation.

## Author

**Niraj Gupta**

- GitHub: [Nirajgupta-R](https://github.com/Nirajgupta-R)
- Project: [SaarthiAI — Autonomous Data Analyst](https://github.com/Nirajgupta-R/SaarthiAI-Autonomous-Data-Analyst)

---

*Built to make business data easier to understand and act on.*
