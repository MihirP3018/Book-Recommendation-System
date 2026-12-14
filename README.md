# 📚 Book Recommendation System

A machine learning-based book recommendation system that helps readers discover books through personalized recommendations, content similarity and popularity. Five recommendation approaches are evaluated, and the best-performing ranking model is integrated into an interactive Streamlit application.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)

## 🚀 Live Application

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://book-recommendation-system-mihirp3018.streamlit.app/)

**Live demo:** [Open Book Recommendation System](https://book-recommendation-system-mihirp3018.streamlit.app/)

## Project Objectives

- Clean, explore and integrate book, user and rating datasets.
- Engineer meaningful book and user features.
- Build and compare five recommendation approaches.
- Select the best model using recommendation ranking metrics.
- Deploy an interactive application using Streamlit.

## Dataset

The project uses three book-rating datasets:

| Dataset | Original records | Description |
|---|---:|---|
| Books.csv | 271,360 | ISBN, title, author, publication year, publisher and cover URLs |
| Ratings.csv | 1,149,780 | User ID, ISBN and book rating |
| Users.csv | 278,858 | User ID, location and age |

Ratings from 1 to 10 represent explicit feedback; zero represents implicit feedback. Explicit ratings are used for model training and evaluation. The dataset files are excluded from this repository and are required only to reproduce the notebooks, not to run the deployed application.

## Project Workflow

### Phase 1 — EDA and Feature Engineering

- Data quality assessment, missing-value handling and duplicate checks.
- Publication year and age validation.
- Exploratory analysis of ratings, books and user demographics.
- Feature engineering: book age, age group, country, rating counts, average ratings and combined textual features.
- Dataset integration and export of cleaned datasets.

### Phase 2 — Model Building and Evaluation

| Model | Approach |
|---|---|
| Popularity-Based | Bayesian weighted average ratings |
| Content-Based | TF-IDF and cosine similarity using title, author and publisher |
| User-Based CF | Nearest-neighbor collaborative filtering using user rating patterns |
| SVM | LinearSVR for rating prediction and recommendation ranking |
| ANN | MLPRegressor for rating prediction and recommendation ranking |

The modeling dataset is filtered to retain sufficiently active users and books. A per-user train/test split is used, with model features derived from training data. Ranking evaluation uses 200 sampled eligible users, relevant held-out ratings of at least 8, and top-10 recommendations with popularity fallback where required.

## Model Performance

### Recommendation Ranking

| Model | Precision@10 | Recall@10 | Hit Rate@10 |
|---|---:|---:|---:|
| Popularity-Based | 0.20% | 0.53% | 1.50% |
| **Content-Based** | **1.35%** | **5.68%** | **11.00%** |
| User-Based CF | 0.45% | 1.36% | 4.50% |
| SVM | 0.85% | 2.82% | 7.50% |
| ANN | 0.80% | 2.65% | 6.50% |

### Rating Prediction

| Model | MAE | RMSE |
|---|---:|---:|
| SVM | **1.1438** | 1.5321 |
| ANN | 1.1479 | **1.5108** |

**Selected model: Content-Based Filtering.** It achieved the highest precision, recall and hit rate among the evaluated approaches. These are ranking metrics, not classification accuracy. The numerical rating prediction metrics are reported separately.

The results above reflect the saved model-building notebook evaluation; they are not guarantees of performance on new users or unseen datasets.

### Phase 3 — Streamlit Deployment

The application loads the serialized recommendation artifacts using Joblib. It generates recommendations without retraining the models at runtime.

## Application Features

| Page | Functionality |
|---|---|
| Home | Project overview, dataset/model statistics and popular books |
| Personalized Recommendations | Recommendations based on a selected user's historical favorite book |
| Similar Books | Content similarity recommendations for a selected book |
| Popular Books | Weighted-rating recommendations, including a cold-start option |
| Model Performance | Ranking and rating prediction evaluation tables |
| About Project | Objectives, methodology, technologies and limitations |

The interface includes sidebar navigation, an adjustable recommendation count (5–20), and book cards displaying available cover images and metadata.

## System Architecture

```mermaid
flowchart TD
    A[Books, Ratings and Users] --> B[Data Cleaning and EDA]
    B --> C[Feature Engineering]
    C --> D[Train and Evaluate Five Models]
    D --> E[Select Content-Based Model]
    E --> F[Save Model Artifacts with Joblib]
    F --> G[Recommendation Engine]
    G --> H[Streamlit Application]
    D --> I[Evaluation CSV Files]
    I --> H
    H --> J[Book Recommendations and Performance Tables]
```

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data analysis | Pandas, NumPy |
| Machine learning | scikit-learn, SciPy |
| Text representation | TF-IDF, cosine similarity |
| Visualization | Matplotlib, Seaborn |
| Serialization | Joblib |
| Application | Streamlit |
| Development | Jupyter Notebook, VS Code, Git, GitHub |

## Project Structure

```text
Book-Recommendation-System/
├── .streamlit/
│   └── config.toml
├── datasets/                         # Local only; ignored by Git
│   ├── Books.csv
│   ├── Ratings.csv
│   ├── Users.csv
│   ├── Books_Cleaned.csv
│   ├── Ratings_Cleaned.csv
│   ├── Users_Cleaned.csv
│   └── Final_Book_Dataset.csv
├── models/
│   └── final_model.pkl
├── results/
│   ├── Model_Evaluation_Results.csv
│   └── Rating_Prediction_Results.csv
├── Book Recommendation System.ipynb
├── Book_Recommendation_Model_Building.ipynb
├── P730_Project_Objective.docx
├── app.py
├── recommender.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Local Usage

### 1. Clone the repository

```bash
git clone https://github.com/MihirP3018/Book-Recommendation-System.git
cd Book-Recommendation-System
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows Git Bash:

```bash
source .venv/Scripts/activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use a Python and scikit-learn version compatible with the saved model artifacts. Only load trusted serialized model files.

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Reproducing the Model

1. Place the original datasets in the local `datasets/` directory.
2. Run `Book Recommendation System.ipynb` to clean and engineer features.
3. Run `Book_Recommendation_Model_Building.ipynb` to train and evaluate the models.
4. Ensure the model artifact is saved in `models/` and evaluation CSV files in `results/`.
5. Start the Streamlit application.

Notebook-only dependencies such as Jupyter and Seaborn may need to be installed separately.

## Cloud Deployment

The application is configured for Streamlit Community Cloud.

1. Sign in at https://share.streamlit.io/ using GitHub.
2. Create an app from the `MihirP3018/Book-Recommendation-System` repository.
3. Select the `main` branch and `app.py` as the entry point.
4. Choose a compatible Python version in Advanced settings.
5. Click Deploy and verify the application pages.

No external API key is required for the recommendation engine. Book covers depend on external image availability.

## Limitations

- Sparse user-item interactions and limited explicit feedback affect recommendation quality.
- Personalized recommendations rely on available historical preferences; new users can explore popular or similar books.
- Content similarity may favor books with similar metadata rather than diverse interests.
- Offline evaluation is based on observed held-out interactions, not all potentially relevant books.
- Some external book cover URLs may be unavailable.
- The saved model represents a fixed training snapshot and does not learn automatically from new interactions.

## Future Enhancements

- Hybrid content-based and collaborative recommendation approaches.
- Personalized recommendations using multiple favorite books.
- Improved cold-start handling and recommendation diversity.
- User feedback collection and periodic model retraining.
- More extensive ranking evaluation and reliable book cover fallbacks.

## Developer

**Mihir Prajapati** — Data Science | Machine Learning | AI

- GitHub: [MihirP3018](https://github.com/MihirP3018)
- LinkedIn: [Mihir Prajapati](https://www.linkedin.com/in/mihir-3018-prajapati/)

---

If you find this project useful, consider giving the repository a ⭐.
