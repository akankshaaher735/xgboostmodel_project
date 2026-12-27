#MediCost AI — Medical insurance cost estimation using XGBoost regression.

**MediCost AI** is a Machine Learning web application that predicts estimated annual medical insurance charges using a trained **XGBoost Regression Model**. It takes six personal and lifestyle factors as input and generates an estimated insurance cost through an interactive web interface.

The application combines Machine Learning with a modern, responsive design to make insurance cost estimation simple and accessible.

## Application Preview

![Live application interface](assets/application-preview.jpg)

## Live Demo
[Try MediCost AI](https://xgboostmodel-project-1.onrender.com/)

## ✨ Features
- **AI-Powered Prediction:** Uses a trained XGBoost Regressor to estimate annual medical insurance charges.
- **Six Input Features:** Takes age, gender, BMI, children, smoking status and region.
- **Instant Results:** Displays predicted insurance charges after submitting the form.
- **Prediction History:** Keeps track of predictions during the current session.
- **Light & Dark Mode:** Allows users to switch between two attractive themes.
- **Modern UI:** Clean layouts, elegant cards, gradients and smooth animations.
- **Responsive Design:** Works across desktop, tablet and mobile devices.
- **Interactive Form:** Includes input validation and user-friendly notifications.

## 🧠 Machine Learning Model

| Model Details | Description |
|---|---|
| Algorithm | XGBoost Regression |
| Model Type | XGBRegressor |
| Number of Features | 6 |
| Boosted Trees | 100 |
| Learning Task | Regression |
| Target Variable | Medical Insurance Charges |

### Input Features

| Feature | Description |
|---|---|
| Age | Age of the individual |
| Gender | Gender of the individual |
| BMI | Body Mass Index |
| Children | Number of children |
| Smoker | Smoking status |
| Region | Residential region |

**Prediction Output:** Estimated annual medical insurance charges.

## Evaluation and limitations

The repository includes the trained regressor and its web deployment. The training dataset source, train/test split, and held-out MAE, RMSE and R² are not documented here, so no verified predictive-performance claim is made. These are useful next steps for reproducibility and model evaluation.

This is an educational regression prototype; predictions are illustrative estimates, not an actual insurance quote or a medical recommendation.

## 🛠️ Technologies Used

- **Python** – Core programming language.
- **XGBoost** – Machine Learning regression algorithm.
- **Flask** – Backend web framework.
- **Pandas** – Data manipulation.
- **NumPy** – Numerical operations.
- **Pickle** – Loading the trained ML model.

## 📂 Project Structure

```text
MediCost-AI/
│
├── app.py
├── requirements.txt
├── xgboost.pkl
└── README.md
```

## 📌 Project Objective

The main objective of MediCost AI is to demonstrate how Machine Learning can be integrated into a web-based application to estimate medical insurance charges using personal and lifestyle information.

It provides an interactive way to explore the relationship between individual factors and predicted insurance costs.

Computer Engineering Student | Machine Learning & Data Science 

---

⭐ If you find this project interesting, consider giving the repository a star!
