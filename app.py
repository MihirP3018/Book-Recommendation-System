import streamlit as st
import pandas as pd
import streamlit.components.v1 as components

from pathlib import Path
from recommender import (
    load_model,
    similar_books,
    final_recommendation,
    get_popular_books,
    get_favorite_book
)

# Page Configuration
st.set_page_config(
    page_title = 'Book Recommendation System',
    page_icon = '📚',
    layout = 'wide',
    initial_sidebar_state = 'expanded'
)

BASE_DIR = Path(__file__).resolve().parent

# Load Model
@st.cache_resource
def initialize_model():
    return load_model()

try:
    model = initialize_model()

except Exception as e:
    st.error(f'Unable to load the recommendation model: {e}')
    st.stop()

# Load Evaluation Results
@st.cache_data
def load_evaluation_results():
    results = pd.read_csv(
        BASE_DIR / 'results' / 'Model_Evaluation_Results.csv'
    )

    rating_results = pd.read_csv(
        BASE_DIR / 'results' / 'Rating_Prediction_Results.csv'
    )

    return results, rating_results

# Custom CSS
st.markdown("""
<style>

    /* Main Page */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Metric Cards */
    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 20px;
        border-radius: 12px;
    }

    /* Main Page Buttons */
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        min-height: 45px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.2);
    }

    /* Sidebar Header */
    [data-testid="stSidebarHeader"] {
        padding-top: 0.5rem;
        padding-bottom: 0.5rem;
        min-height: 3rem;
    }

    /* Sidebar Content */
    [data-testid="stSidebarUserContent"] {
        padding-top: 0.75rem;
        padding-bottom: 1rem;
    }

    /* Sidebar Element Spacing */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.65rem;
    }

    /* Sidebar Main Title */
    .sidebar-title {
        font-size: 1.4rem;
        font-weight: 700;
        line-height: 1.4;
        margin: 0 0 4px 0;
    }

    /* Sidebar Subtitle */
    .sidebar-subtitle {
        font-size: 0.85rem;
        color: #64748b;
        line-height: 1.5;
        margin: 0;
    }

    /* Sidebar Section Headings */
    .sidebar-heading {
        font-size: 0.95rem;
        font-weight: 600;
        line-height: 1.5;
        margin: 2px 0;
    }

    /* Navigation Buttons */
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        width: 100%;
        min-height: 38px;
        padding: 8px 12px;
        border-radius: 8px;
        justify-content: flex-start;
        font-size: 0.85rem;
        font-weight: 500;
    }

    /* Navigation Button Text Alignment */
    [data-testid="stSidebar"] [data-testid="stButton"] button
    [data-testid="stMarkdownContainer"] {
        width: 100%;
        text-align: left;
    }

    [data-testid="stSidebar"] [data-testid="stButton"] button p {
        font-size: 0.85rem;
        line-height: 1.4;
        margin: 0;
        text-align: left;
    }

    /* Selected Navigation Button */
    [data-testid="stSidebar"] button[kind="primary"] {
        background-color: #6366F1;
        color: white;
        border: 1px solid #6366F1;
    }

    /* Navigation Button Hover */
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
        border-color: #6366F1;
    }

    /* Sidebar Dividers */
    [data-testid="stSidebar"] hr {
        margin: 0.4rem 0;
    }

    /* Sidebar Footer */
    .sidebar-footer {
        font-size: 0.78rem;
        color: #64748b;
        line-height: 1.6;
        margin: 0;
    }

    /* Book Title */
    .book-title {
        font-size: 18px;
        font-weight: 600;
        margin-top: 10px;
    }

</style>
""", unsafe_allow_html = True)

# Automatic Scroll to Results
def scroll_to_results():

    components.html("""
        <script>

            let attempts = 0;

            const scrollInterval = setInterval(function() {
                attempts++;
                const doc = window.parent.document;
                const headings = doc.querySelectorAll(
                    "h1, h2, h3, h4"
                );

                const target = Array.from(headings).find(
                    element => element.textContent.includes(
                        "Recommended Books For You"
                    )
                );

                if (target) {
                    target.scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });

                    clearInterval(scrollInterval);
                }

                if (attempts >= 20) {
                    clearInterval(scrollInterval);
                }

            }, 250);

        </script>
    """, height = 0, width = 0)

# Display Book Cards
def display_book_cards(recommendations):
    if recommendations.empty:
        st.warning('No recommendations found.')
        return

    recommendations = recommendations.reset_index(drop = True)
    books_per_row = 5

    for start in range(
        0,
        len(recommendations),
        books_per_row
    ):

        columns = st.columns(books_per_row)

        for col, (_, book) in zip(
            columns,
            recommendations.iloc[
                start:start + books_per_row
            ].iterrows()
        ):

            with col:

                with st.container(border = True):
                    image_url = book['Image-URL-M']
                    if (
                        pd.notna(image_url)
                        and str(image_url).startswith(
                            ("http://", "https://")
                        )
                    ):
                        image_url = str(image_url).replace(
                            "http://",
                            "https://",
                            1
                        )

                        try:
                            st.image(image_url, width = 130)

                        except Exception:
                            st.caption('📖 Cover unavailable')

                    else:
                        st.caption('📖 Cover unavailable')

                    st.markdown(f"**{book['Book-Title']}**")

                    st.caption(f"Author: {book['Book-Author']}")

                    st.caption(
                        f"Publisher: {book['Publisher']}"
                    )

                    year = book['Year-Of-Publication']

                    if pd.notna(year):
                        st.caption(f"Published: {int(float(year))}")

                    else:
                        st.caption('Published: Unknown')

                    st.caption(f"ISBN: {book['ISBN']}")

# Sidebar Navigation

# Initialize the selected page
if 'page' not in st.session_state:
    st.session_state.page = '🏠 Home'


# Function to change the selected page
def change_page(selected_page):
    st.session_state.page = selected_page


with st.sidebar:

    # Sidebar Header
    st.markdown("""
        <div class="sidebar-title">
            📚 Book Recommender
        </div>
        <div class="sidebar-subtitle">
            Discover. Explore. Read.
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Navigation Heading
    st.markdown("""
        <div class="sidebar-heading">
            Navigation
        </div>
    """, unsafe_allow_html=True)

    # Navigation Pages
    navigation_pages = [
        '🏠 Home',
        '👤 Personalized Recommendations',
        '🔍 Similar Books',
        '🔥 Popular Books',
        '📊 Model Performance',
        'ℹ️ About Project'
    ]

    # Navigation Buttons
    for nav_page in navigation_pages:

        st.button(
            nav_page,
            key=f'nav_{nav_page}',
            type=(
                'primary'
                if st.session_state.page == nav_page
                else 'secondary'
            ),
            width='stretch',
            on_click=change_page,
            args=(nav_page,)
        )

    st.divider()

    # Recommendation Settings
    st.markdown("""
        <div class="sidebar-heading">
            Recommendation Settings
        </div>
    """, unsafe_allow_html=True)

    number_of_books = st.slider(
        'Number of recommendations',
        min_value=5,
        max_value=20,
        value=10,
        step=5
    )

    st.divider()

    # Sidebar Footer
    st.markdown("""
        <div class="sidebar-footer">
            Book Recommendation System
        </div>
        <div class="sidebar-footer">
            Developed by Mihir Prajapati
        </div>
    """, unsafe_allow_html = True)


# Get the currently selected page
page = st.session_state.page

# HOME PAGE
if page == '🏠 Home':
    st.title('📚 Book Recommendation System')
    st.subheader('Discover Your Next Favorite Book')
    st.write("""
    An intelligent book recommendation system that
    helps readers discover books based on their
    reading preferences, historical ratings and
    book similarities.
    """)

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric('Available Books',
        f"{len(model['model_books']):,}"
    )

    col2.metric('Active Users',
        f"{len(model['user_history']):,}"
    )

    col3.metric('Evaluated Models', '5')
    col4.metric('Selected Model', model["model_name"])

    st.divider()

    st.subheader('Explore Recommendation Features')

    feature1, feature2, feature3 = st.columns(3)

    with feature1:
        st.markdown('### 👤 Personalized')
        st.write("""
        Discover books based on your historical
        ratings and reading preferences.
        """)

    with feature2:
        st.markdown('### 🔍 Similar Books')
        st.write("""
        Select a book and discover other books
        with similar textual characteristics.
        """)

    with feature3:
        st.markdown('###  Popular Books')
        st.write("""
        Explore highly ranked books using
        weighted rating scores.
        """)

    st.divider()

    st.subheader('Popular Books')
    recommendations = get_popular_books(model, n = 5)

    display_book_cards(recommendations)

# PERSONALIZED RECOMMENDATION PAGE
elif page == '👤 Personalized Recommendations':
    st.title('👤 Personalized Book Recommendations')
    st.write("""
    Select an existing user to discover personalized
    recommendations based on historical book ratings.
    """)

    user_ids = sorted(model['user_history'].keys())

    user_id = st.selectbox(
        'Select User-ID',
        options = user_ids,
        index = None,
        placeholder = 'Choose an existing User-ID'
    )

    if user_id is not None:
        favorite_book = get_favorite_book(model, user_id)

        col1, col2 = st.columns(2)

        col1.metric('User-ID', str(user_id))
        col2.metric('Training Books Rated', len(model["user_history"].get(user_id, set())))

        if favorite_book:
            st.info(f"Reference Book: {favorite_book}")

    if st.button('Generate Personalized Recommendations', type = 'primary'):

        if user_id is None:
            st.warning('Please select a User-ID.')

        else:
            with st.spinner(
                'Generating personalized recommendations...'
            ):

                recommendations = final_recommendation(
                    model,
                    user_id = user_id,
                    n = number_of_books
                )

            # Recommendation Results Anchor
            st.markdown(
                '<div id="recommendation-results"></div>',
                unsafe_allow_html = True
            )

            st.success(
                f"{len(recommendations)} recommendations generated."
            )

            st.subheader('Recommended Books For You')

            display_book_cards(recommendations)

            # Automatically scroll to recommendation results
            scroll_to_results()

# SIMILAR BOOKS PAGE
elif page == '🔍 Similar Books':

    st.title('🔍 Find Similar Books')
    st.write("""
    Select your favorite book to discover similar
    books using TF-IDF vectorization and cosine
    similarity.
    """)

    book_titles = sorted(
        model["model_books"]["Book-Title"]
        .dropna().unique().tolist()
    )

    selected_book = st.selectbox(
        'Select or Search Book Title',
        options = book_titles,
        index = None,
        placeholder = 'Search for a book...'
    )

    if st.button('Find Similar Books', type = 'primary'):

        if selected_book is None:
            st.warning('Please select a book.')

        else:
            with st.spinner('Finding similar books...'):
                recommendations = similar_books(
                    model,
                    selected_book,
                    n = number_of_books
                )

            st.subheader(f"Books Similar to {selected_book}")
            display_book_cards(recommendations)

# POPULAR BOOKS PAGE
elif page == '🔥 Popular Books':
    st.title('🔥 Popular Books')
    st.write("""
    Discover popular books ranked using weighted
    rating scores calculated from historical
    training interactions.
    """)

    recommendations = get_popular_books(
        model,
        n = number_of_books
    )

    st.subheader(f"Top {number_of_books} Popular Books")
    display_book_cards(recommendations)

# MODEL PERFORMANCE PAGE
elif page == '📊 Model Performance':

    st.title('📊 Model Performance')

    st.write("""
    Comparison of the five recommendation approaches
    developed and evaluated during Phase 2.
    """)

    # Load evaluation results
    try:
        results, rating_results = load_evaluation_results()

    except Exception as e:
        st.error(f"Unable to load evaluation results: {e}")
        st.stop()

    # Identify the best-performing model
    best_model = results.sort_values(
        by=['Recall@10', 'Precision@10', 'Hit Rate@10'],
        ascending=False
    ).iloc[0]

    # Best-Performing Model
    st.subheader('Best-Performing Model')

    st.success(best_model['Model'])

    col1, col2, col3 = st.columns(3)

    col1.metric(
        'Precision@10',
        f"{best_model['Precision@10'] * 100:.2f}%"
    )

    col2.metric(
        'Recall@10',
        f"{best_model['Recall@10'] * 100:.2f}%"
    )

    col3.metric(
        'Hit Rate@10',
        f"{best_model['Hit Rate@10'] * 100:.2f}%"
    )

    st.divider()

    # Recommendation Model Comparison
    st.subheader('Recommendation Model Comparison')

    display_results = results.copy()

    metrics = [
        'Precision@10',
        'Recall@10',
        'Hit Rate@10'
    ]

    for metric in metrics:

        display_results[metric] = (
            display_results[metric] * 100
        ).map(lambda value: f"{value:.2f}%")

    st.dataframe(
        display_results,
        hide_index=True,
        width='stretch'
    )

    st.divider()

    # Rating Prediction Performance
    st.subheader('Rating Prediction Performance')

    st.dataframe(
        rating_results.round(4),
        hide_index=True,
        width='stretch'
    )

    st.caption(
        'Lower MAE and RMSE indicate better '
        'numerical rating prediction performance.'
    )

    st.divider()

    # Model Selection Explanation
    st.subheader('Model Selection Summary')

    st.info("""
    Content-Based Filtering was selected based on
    recommendation ranking performance rather than
    numerical rating prediction errors.

    Evaluation scores represent held-out observed
    interactions and include popularity fallback
    where required.
    """)

# ABOUT PROJECT PAGE
elif page == 'ℹ️ About Project':
    st.title('ℹ️ About the Project')
    st.subheader('Project Overview')
    st.write("""
    The Book Recommendation System is designed
    to provide personalized and similarity-based
    book recommendations using historical ratings
    and book metadata.
    """)

    st.subheader('Project Objectives')
    st.markdown("""
    - Analyze book, user and rating datasets.
    - Perform data cleaning and feature engineering.
    - Develop multiple recommendation approaches.
    - Compare recommendation model performance.
    - Select the best-performing recommendation model.
    - Deploy an interactive Streamlit application.
    """)

    st.subheader('Recommendation Models')
    st.markdown("""
    1. Popularity-Based Recommendation
    2. Content-Based Filtering
    3. User-Based Collaborative Filtering
    4. Support Vector Machine (SVM)
    5. Artificial Neural Network (ANN)
    """)

    st.subheader('Selected Model')
    st.write("""
    Content-Based Filtering uses TF-IDF vectorization
    and cosine similarity to identify books with
    similar textual characteristics.

    Popularity-Based Recommendation is used as
    a fallback for users without historical
    rating information.
    """)

    st.subheader('Technologies Used')
    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - SciPy
    - Matplotlib
    - Joblib
    - Streamlit
    """)

    st.subheader('Project Limitations')
    st.markdown("""
    - Recommendations are limited to the training catalogue.
    - Only explicit ratings are used for model development.
    - Personalized recommendations use one reference book.
    - New users receive popularity-based recommendations.
    - Some external book cover images may be unavailable.
    - Recommendation quality can be improved further.
    """)

    st.divider()
    st.subheader('Developer')
    st.write('**Mihir Prajapati**')
    st.write('Data Science Project')

# Footer
st.divider()
st.caption(
    'Book Recommendation System | '
    'Machine Learning Project | '
    'Developed by Mihir Prajapati'
)