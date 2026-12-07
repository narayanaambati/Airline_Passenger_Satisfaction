# ✈️ Airline Passenger Satisfaction Prediction – MLOps Project

## 📌 Project Overview

The **Airline Passenger Satisfaction Prediction** project is an end-to-end Machine Learning and MLOps application designed to predict whether an airline passenger is satisfied or dissatisfied based on passenger and flight-related information.

This project integrates Machine Learning, experiment tracking, data versioning, model deployment, containerization, and CI/CD automation.

## 🎯 Project Objectives

- Analyze airline passenger data.
- Perform data preprocessing and feature engineering.
- Train and evaluate multiple Machine Learning models.
- Track experiments using MLflow.
- Manage dataset versions using DVC.
- Deploy the prediction application using Streamlit.
- Containerize the application using Docker.
- Automate testing and build processes using GitHub Actions.
- Monitor data drift and support model retraining.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas, NumPy | Data Processing |
| Scikit-learn | Machine Learning |
| MLflow | Experiment Tracking |
| DVC | Data Version Control |
| Streamlit | Web Application |
| Docker | Containerization |
| Git & GitHub | Version Control |
| GitHub Actions | CI/CD Automation |
| Pytest | Testing |

## 📂 Project Structure

```text
Airline_Passenger_Satisfaction/
│
├── .dvc/
├── .github/
│   └── workflows/
│       ├── main.yaml
│       └── scheduled_drift_retrain.yaml
│
├── data/
│   ├── raw/
│   ├── ingested/
│   └── processed/
│
├── src/
│   ├── data_ingestion/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── model_building/
│   ├── model_evaluation/
│   └── monitoring/
│
├── models/
├── reports/
├── tests/
│
├── app.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── pytest.ini
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/narayanaambati/Airline_Passenger_Satisfaction.git
```

### 2. Navigate to Project Folder

```bash
cd Airline_Passenger_Satisfaction
```

### 3. Create Virtual Environment

```bash
python -m venv myenv
```

### 4. Activate Virtual Environment

Windows CMD:

```cmd
myenv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Run the Streamlit Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 🐳 Docker Deployment

### Build Docker Image

```bash
docker build -t airline-passenger-satisfaction .
```

### Run Docker Container

```bash
docker run -d -p 8501:8501 --name airline-ml-app airline-passenger-satisfaction
```

Access the application:

```text
http://localhost:8501
```

### Check Running Containers

```bash
docker ps
```

## 📊 Experiment Tracking – MLflow

MLflow is used to track Machine Learning experiments, model parameters, evaluation metrics, and model artifacts.

## 📁 Data Version Control – DVC

DVC is used to manage dataset versioning and support reproducible Machine Learning workflows.

## 🔄 CI/CD – GitHub Actions

GitHub Actions automates project workflows, including:

- Running automated tests.
- Reproducing DVC pipelines where configured.
- Performing quality checks.
- Building Docker images.

## 📈 Model Monitoring

The project includes a data drift monitoring workflow to help identify changes in incoming data and support scheduled model retraining.

## 🧪 Run Tests

```bash
python -m pytest -v
```

## 🌐 GitHub Repository

[Airline Passenger Satisfaction – GitHub](https://github.com/narayanaambati/Airline_Passenger_Satisfaction)

## 👨‍💻 Author

**Narayana Ambati**

Machine Learning | Data Science | MLOps

---

⭐ If you find this project useful, consider giving the repository a star!