# 🩺 Diabetes Prediction System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green?style=for-the-badge" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Status-Active-success?style=for-the-badge" alt="Status"/>
</p>

<p align="center">

**An interactive Machine Learning application that predicts diabetes risk using patient health parameters.**

</p>

<p align="center">
Built with ❤️ using Python, Scikit-learn, Streamlit & Data Science.
</p>

---

## 🌐 Live Demo

🚀 **Live Application:** [Diabetes Prediction System](https://diabetes-prediction-2025.streamlit.app/)

📂 **GitHub Repository:** [diabetes-prediction-2025](https://github.com/RahulSinghPathania/diabetes-prediction-2025)

---

## 🌟 Overview

Diabetes Prediction System is a Machine Learning-powered web application designed to estimate diabetes risk based on various health-related parameters.

The application uses a Random Forest Classifier trained on the Pima Indians Diabetes Dataset and provides an interactive interface where users can enter health information and receive model-generated predictions.

With a clean dashboard, visual indicators, and easy-to-understand results, this project demonstrates how Machine Learning can be integrated into a practical web application.

🎯 **Goal:** Make diabetes risk prediction accessible through an intuitive, interactive, and user-friendly application.

---

## ✨ Features

- 🧠 **Machine Learning Prediction** – Uses a trained Random Forest Classification model.
- 📊 **Interactive Dashboard** – Built using Streamlit for a smooth user experience.
- 🩺 **Health Parameter Analysis** – Accepts multiple health-related inputs.
- 📈 **Visual Results** – Displays prediction scores using interactive visualizations.
- 🎯 **Risk Assessment** – Highlights health measurements associated with increased risk.
- ⚡ **Fast Predictions** – Loads a pre-trained model for real-time inference.
- 🎨 **Modern UI** – Clean interface with custom styling and responsive layout.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Random Forest | Classification algorithm |
| Streamlit | Web application framework |
| Plotly | Interactive visualizations |
| Joblib | Model serialization |

---

## 🧬 Machine Learning Model

This project uses a **Random Forest Classifier**, an ensemble learning algorithm that combines multiple decision trees to perform classification.

### Input Features

The model uses eight health-related features:

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| Blood Pressure | Diastolic blood pressure |
| Skin Thickness | Triceps skin fold thickness |
| Insulin | Serum insulin level |
| BMI | Body Mass Index |
| Diabetes Pedigree Function | Family-history-related score |
| Age | Patient's age |

### Model Configuration

- Algorithm: Random Forest Classifier
- Number of estimators: 100
- Random state: 2
- Training/testing split: 80% / 20%
- Cross-validation: Stratified 5-Fold
- Dataset size: 768 records

The training script evaluates the model using accuracy and balanced accuracy, along with five-fold cross-validation.

---

*Note: The structure above is illustrative. Adjust it according to the actual files in your repository.*

---

## 💻 Installation and Setup

Follow these instructions to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/RahulSinghPathania/diabetes-prediction-2025.git
```

### 2. Navigate to the Project Directory

```bash
cd diabetes-prediction-2025
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

---

## 🧪 Train the Machine Learning Model

If you want to retrain the model using the available dataset, execute:

```bash
python train_model.py
```

This script:

1. Loads the diabetes dataset.
2. Validates the dataset columns and target labels.
3. Splits the dataset into training and testing sets.
4. Trains a Random Forest Classifier.
5. Evaluates model performance.
6. Performs stratified five-fold cross-validation.
7. Trains the final model using the complete dataset.
8. Saves the trained model as `diabetes_model.pkl`.

---

## 📖 How to Use

1. Open the deployed application or run it locally.
2. Enter the required health information in the sidebar.
3. Provide values for age, glucose, blood pressure, BMI, insulin, and other parameters.
4. Click **Check my result**.
5. View the model's prediction and corresponding scores.
6. Review the health measurements highlighted by the application.

---

## 📊 Model Evaluation

The training script reports the following performance measurements:

- Holdout Accuracy
- Holdout Balanced Accuracy
- Mean 5-Fold Cross-Validation Accuracy
- Cross-Validation Standard Deviation

The application uses a pre-trained model to generate predictions.

**Note:** Actual evaluation metrics should be obtained by running `train_model.py`.

---

## ⚠️ Important Medical Disclaimer

This project is developed for educational and demonstration purposes only.

- Predictions are generated by a Machine Learning model and are not medical diagnoses.
- Model scores should not be interpreted as actual clinical probabilities.
- The dataset contains historical records and may not represent every population.
- The model has not been validated for clinical use.
- Always consult a qualified healthcare professional for medical advice, diagnosis, or treatment.

**Your health matters. Never rely on this application as a substitute for professional medical evaluation.**

---

## 🔮 Future Improvements

Some potential enhancements include:

- Improve model performance through hyperparameter tuning.
- Add additional classification algorithms.
- Include more comprehensive model evaluation metrics.
- Add feature importance visualizations.
- Improve accessibility and dashboard design.
- Validate the model using more diverse datasets.
- Add more health-related features.
- Improve prediction explanations and user experience.

---

## 👨‍💻 Author

**Rahul Singh Pathania**

- GitHub: [@RahulSinghPathania](https://github.com/RahulSinghPathania)
- Project Repository: [Diabetes Prediction 2025](https://github.com/RahulSinghPathania/diabetes-prediction-2025)
- Live Project: [Open Diabetes Prediction System](https://diabetes-prediction-2025.streamlit.app/)

---

## ⭐ Support

If you find this project interesting or useful:

- Give this repository a ⭐ on GitHub.
- Fork the repository.
- Share your feedback.
- Contribute improvements.

---

<p align="center">

**Made with ❤️ by Rahul Singh Pathania**

</p>

<p align="center">
<i>Exploring the power of Machine Learning for better health awareness.</i>
</p>
