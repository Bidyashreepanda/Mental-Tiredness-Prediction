
# 🧠 Mental Tiredness Prediction Using Machine Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange" />
  <img src="https://img.shields.io/badge/Deployment-Streamlit-red?logo=streamlit" />
  <img src="https://img.shields.io/badge/Container-Docker-blue?logo=docker" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

<p align="center">
  <b>An end-to-end Machine Learning project to predict mental tiredness based on lifestyle, mood, and work-related factors.</b>
</p>

<p align="center">
  <a href="http://localhost:8501/">
    <img src="https://img.shields.io/badge/Streamlit-Run%20Locally-FF4B4B?logo=streamlit&logoColor=white" />
  </a>
  <a href="https://hub.docker.com/repository/docker/bidyashree25/mental-tiredness-prediction/general">
    <img src="https://img.shields.io/badge/Docker%20Hub-View%20Image-2496ED?logo=docker&logoColor=white" />
  </a>
</p>

---

## 📌 Project Overview

Mental tiredness can affect concentration, productivity, motivation, and overall daily performance.

This project uses Machine Learning techniques to predict mental tiredness based on different input features related to an individual's mood, work environment, lifestyle, and daily activities.

The project follows an end-to-end ML workflow, including data preprocessing, exploratory data analysis, model training, evaluation, prediction, and deployment using Streamlit and Docker.

## 🎯 Problem Statement

Mental tiredness is influenced by several factors, including:

- Mood and emotional condition
- Work environment
- Type of work
- Daily activities
- Lifestyle-related factors

The objective of this project is to build a Machine Learning model that identifies patterns in these factors and predicts mental tiredness.

## ✨ Key Features

- 📊 Exploratory Data Analysis (EDA)
- 🧹 Data Cleaning and Preprocessing
- 🔄 Categorical Encoding
- ⚖️ Feature Scaling
- 🤖 Machine Learning Model Training
- 📈 Model Evaluation and Comparison
- 🔮 Real-time Prediction
- 🌐 Interactive Streamlit Web Application
- 🐳 Docker Containerization
- 📝 Logging and Input Validation

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| NumPy | Numerical Operations |
| Pandas | Data Manipulation |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning |
| Streamlit | Web Application |
| Joblib | Model Serialization |
| Docker | Containerization |
| Git & GitHub | Version Control |
| Jupyter Notebook | Model Development |

## 🔄 Machine Learning Workflow

```text
Dataset
   |
   v
Data Understanding
   |
   v
Exploratory Data Analysis
   |
   v
Data Cleaning
   |
   v
Data Preprocessing
   |
   v
Feature Encoding & Scaling
   |
   v
Train-Test Split
   |
   v
Model Training
   |
   v
Model Evaluation
   |
   v
Best Model Selection
   |
   v
Model Saving
   |
   v
Streamlit Application
   |
   v
Docker Deployment
```

## 📂 Project Structure

```text
ML_Mental_Tiredness_Prediction/
│
├── app.py
│
├── models/
│   └── mental_tiredness_model.joblib
│
├── src/
│   ├── logger.py
│   ├── predict.py
│   └── validation.py
│
├── notebooks/
│   └── EDA_and_Model_Training.ipynb
│
├── dataset/
│   └── mental_tiredness.csv
│
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

*Note: Adjust the folder and file names above if your actual repository structure is different.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Bidyashreepanda/ML_Mental_Tiredness_Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd ML_Mental_Tiredness_Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Mac/Linux:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

Open your browser:

```text
http://localhost:8501/
```

## 🌐 Streamlit Application

The project includes an interactive Streamlit interface that allows users to enter relevant information and receive a mental tiredness prediction.

**Run locally:**

[Open Streamlit Application](http://localhost:8501/)

> Note: This is a localhost link. It works only when the application is running on your computer. Replace it with your public Streamlit Community Cloud URL if you deploy the app online.

## 🐳 Docker Deployment

This project is containerized using Docker, making it easier to build and run the application in a consistent environment.

### Docker Hub Repository

[**View Mental Tiredness Prediction on Docker Hub**](https://hub.docker.com/repository/docker/bidyashree25/mental-tiredness-prediction/general)

**Docker Image:**

```text
bidyashree25/mental-tiredness-prediction
```

### Pull Docker Image

```bash
docker pull bidyashree25/mental-tiredness-prediction:latest
```

### Run Docker Container

```bash
docker run -d -p 8501:8501 --name mental-tiredness-app bidyashree25/mental-tiredness-prediction:latest
```

### Access the Application

Open:

```text
http://localhost:8501/
```

### Stop the Docker Container

```bash
docker stop mental-tiredness-app
```

### Remove the Docker Container

```bash
docker rm mental-tiredness-app
```

> Make sure the Docker Hub image has the `latest` tag. If your image uses another tag, replace `latest` in the commands.

## 📊 Model Development

The Machine Learning workflow includes:

1. Understanding the dataset and identifying the target variable.
2. Performing exploratory data analysis.
3. Checking missing values and duplicate records.
4. Identifying numerical and categorical features.
5. Applying suitable encoding techniques.
6. Scaling numerical features where required.
7. Splitting the dataset into training and testing sets.
8. Training and comparing Machine Learning algorithms.
9. Evaluating model performance.
10. Saving the selected model for predictions.

## 📈 Model Evaluation

Model performance is evaluated using appropriate metrics depending on the classification task.

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 💡 What I Learned

Through this project, I gained practical experience in:

- End-to-end Machine Learning development.
- Data cleaning and exploratory data analysis.
- Feature engineering and preprocessing.
- Model training and evaluation.
- Saving and loading trained ML models.
- Building interactive applications using Streamlit.
- Organizing ML projects into reusable Python modules.
- Using logging and validation.
- Containerizing applications using Docker.
- Managing projects using Git and GitHub.

## 🚀 Future Improvements

- Improve model performance through hyperparameter tuning.
- Explore additional Machine Learning algorithms.
- Add more relevant features.
- Improve the user interface.
- Deploy the application publicly.
- Monitor model performance over time.

## ⚠️ Disclaimer

This project is developed for educational and learning purposes. Its predictions should not be considered a medical or psychological diagnosis. Mental tiredness is complex and cannot be reliably assessed through a machine learning prediction alone.

## 👩‍💻 Author

**Bidyashree Panda**

- GitHub: [Bidyashreepanda](https://github.com/Bidyashreepanda)
- LinkedIn: [Bidyashree Panda](https://www.linkedin.com/in/bidyashree-panda/)

---

<p align="center">
  ⭐ If you find this project interesting, please consider giving it a star!
</p>

<p align="center">
  <b>Built with ❤️ using Python, Machine Learning, Streamlit, and Docker.</b>
</p>
