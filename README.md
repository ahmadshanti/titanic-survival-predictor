# 🚢 Titanic Survival Predictor

A simple machine learning web system that predicts whether a Titanic passenger would survive, using **Logistic Regression**.

**🔗 Live demo:** https://ash-titanic.streamlit.app/

## 👥 Team ASH
| Name |
|------|
| Ahmad Al-Shanti |
| Shaimaa Dwikat |
| Hala Odwan |

Fundamentals of Artificial Intelligence (10672224) · An-Najah National University · Fall 2026

## 📊 Results (30% test set)
| Metric | Score |
|--------|-------|
| Accuracy | 0.799 |
| Precision | 0.747 |
| Recall | 0.718 |

## 🧠 Pipeline
1. **Data:** Titanic dataset (Kaggle), 891 passengers, target `Survived` (0 / 1)
2. **Features:** Pclass, Sex, Age, SibSp, Parch, Fare, Embarked
3. **Split:** 70% train / 30% test, `random_state=42`, stratified
4. **Preprocessing (fit on train only):** median / most-frequent imputation, one-hot encoding, standard scaling
5. **Model:** Logistic Regression
6. **Saved model:** `model.joblib`, loaded by the website without retraining

## 📁 Files
| File | Description |
|------|-------------|
| `train_model.ipynb` | Exploration, preprocessing, training and evaluation |
| `app.py` | Streamlit website |
| `model.joblib` | Trained pipeline |
| `titanic.csv` | Dataset |
| `requirements.txt` | Python dependencies |

## ▶️ Run locally
    pip install -r requirements.txt
    jupyter notebook train_model.ipynb    # optional: retrain the model
    streamlit run app.py