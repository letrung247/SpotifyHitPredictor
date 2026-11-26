import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# STEP 1: Configure the website
st.set_page_config(
    page_title="Spotify Hit Predictor",
    layout="wide"
)


# STEP 2: Define file locations
project_folder = Path(__file__).resolve().parent

model_path = project_folder / "Models" / "best_model.joblib"

demo_path = project_folder / "Data" / "demo_songs.csv"

results_folder = project_folder / "Results"


# STEP 3: Load the trained model
@st.cache_resource
def load_model():

    return joblib.load(model_path)


# STEP 4: Load historical song data
@st.cache_data
def load_demo_data():

    df = pd.read_csv(demo_path)

    return df


model_information = load_model()

df_demo = load_demo_data()

model = model_information["model"]

features = model_information["features"]

model_name = model_information["model_name"]

test_accuracy = model_information["test_accuracy"]

validation_accuracy = model_information["validation_accuracy"]

test_metrics = model_information["test_metrics"]


# STEP 5: Website header
st.title("Spotify Hit Predictor")

st.write(
    "Predicting long-term Spotify chart success "
    "using Machine Learning."
)

st.caption("CSC-325 Machine Learning Course Project")


# STEP 6: Display project statistics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset Size", "1,377")

col2.metric("Searchable Songs", len(df_demo))

col3.metric("Model", model_name)

col4.metric(
    "Test Accuracy",
    f"{test_accuracy * 100:.2f}%"
)

st.divider()


# STEP 7: Create website tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Search Real Songs",
    "Manual Prediction",
    "Model Performance",
    "About Project"
])


# STEP 8: Calculate the eight chart features
def calculate_features(ranks, streams):

    chart_ranks = []

    chart_streams = []

    # Keep only charted days
    for i in range(7):

        if ranks[i] > 0:

            chart_ranks.append(ranks[i])

            chart_streams.append(streams[i])


    initial_rank = chart_ranks[0]

    initial_streams = chart_streams[0]

    average_rank = sum(chart_ranks) / len(chart_ranks)

    best_rank = min(chart_ranks)

    average_streams = sum(chart_streams) / len(chart_streams)

    total_streams = sum(chart_streams)

    days_on_chart = len(chart_ranks)

    last_rank = chart_ranks[-1]

    rank_improvement = initial_rank - last_rank


    # Create a dictionary containing all features
    song_features = {
        "initial_rank": initial_rank,
        "initial_streams": initial_streams,
        "average_rank": average_rank,
        "best_rank": best_rank,
        "average_streams": average_streams,
        "total_streams": total_streams,
        "days_on_chart": days_on_chart,
        "rank_improvement": rank_improvement
    }


    input_data = pd.DataFrame([song_features])

    return input_data


# STEP 9: Function to display chart performance
def show_chart_performance(ranks, streams):

    days = [1, 2, 3, 4, 5, 6, 7]

    performance_data = pd.DataFrame({
        "Day": days,
        "Chart Rank": ranks,
        "Chart Streams": streams
    })

    st.subheader("First-Week Chart Data")

    st.dataframe(
        performance_data,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Daily Chart Streams")

        stream_data = performance_data[
            ["Day", "Chart Streams"]
        ]

        stream_data = stream_data.set_index("Day")

        st.line_chart(stream_data)

    with col2:

        st.subheader("Daily Chart Rank")

        rank_data = performance_data[
            ["Day", "Chart Rank"]
        ].copy()

        # Do not display rank 0 as a real chart rank
        rank_data["Chart Rank"] = rank_data[
            "Chart Rank"
        ].replace(0, float("nan"))

        rank_data = rank_data.set_index("Day")

        st.line_chart(rank_data)

        st.caption("A smaller rank means a better position.")


    st.caption(
        "Rank 0 represents a day outside the Global Top 200. "
        "Zero chart streams does not mean zero actual streams."
    )


# STEP 10: Function to make and display predictions
def show_prediction(
    song_name,
    artist_name,
    ranks,
    streams,
    actual_outcome=None
):

    # Calculate input features
    input_data = calculate_features(
        ranks,
        streams
    )

    input_data = input_data[features]


    # Predict the class
    prediction = model.predict(input_data)

    predicted_class = int(prediction[0])


    # Calculate estimated probabilities
    probabilities = model.predict_proba(input_data)

    class_index = list(model.classes_).index(1)

    hit_probability = probabilities[0][class_index]

    non_hit_probability = 1 - hit_probability


    st.divider()

    st.header("Prediction Results")

    st.subheader(song_name)

    st.write("Artist:", artist_name)


    # Display predicted outcome
    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Predicted Outcome")

        if predicted_class == 1:

            st.success("Lasting Hit")

        else:

            st.warning("Not a Lasting Hit")


    # Display actual historical outcome, if available
    with col2:

        st.subheader("Actual Outcome")

        if actual_outcome is None:

            st.info("Historical outcome unavailable")

        elif actual_outcome == 1:

            st.success("Lasting Hit")

        else:

            st.warning("Not a Lasting Hit")


    # Check whether the prediction is correct
    if actual_outcome is not None:

        if predicted_class == actual_outcome:

            st.success("The model predicted correctly!")

        else:

            st.error("The model predicted incorrectly.")


    # Display probabilities
    st.subheader("Estimated Prediction Probabilities")

    col1, col2 = st.columns(2)

    col1.metric(
        "Lasting Hit",
        f"{hit_probability * 100:.2f}%"
    )

    col2.metric(
        "Not a Lasting Hit",
        f"{non_hit_probability * 100:.2f}%"
    )

    st.progress(float(hit_probability))

    st.caption(
        "These are model-estimated probabilities, "
        "not guaranteed or calibrated probabilities."
    )


    # Display calculated features
    with st.expander("View Calculated Machine Learning Features"):

        feature_table = input_data.T

        feature_table = feature_table.rename(
            columns={0: "Value"}
        )

        st.dataframe(feature_table)


    # Display charts
    show_chart_performance(
        ranks,
        streams
    )


    # Download prediction results
    prediction_data = input_data.copy()

    prediction_data["song_name"] = song_name

    prediction_data["artist_name"] = artist_name

    prediction_data["predicted_class"] = predicted_class

    prediction_data["hit_probability"] = hit_probability

    prediction_data["actual_outcome"] = actual_outcome

    csv_data = prediction_data.to_csv(index=False)

    st.download_button(
        "Download Prediction Results",
        data=csv_data,
        file_name="song_prediction.csv",
        mime="text/csv"
    )


# STEP 11: Historical song search page
with tab1:

    st.header("Search Real Songs")

    st.write(
        "Search for a song or artist from our "
        "276 historical testing songs."
    )

    st.info(
        "These songs were not used to train "
        "our selected Random Forest model."
    )


    # Search box
    search = st.text_input(
        "Search by song name or artist",
        placeholder="Example: Harry Styles"
    )

    search = search.strip()


    # Search matching songs
    title_matches = df_demo["title"].str.contains(
        search,
        case=False,
        regex=False,
        na=False
    )

    artist_matches = df_demo["artist"].str.contains(
        search,
        case=False,
        regex=False,
        na=False
    )

    matching_songs = df_demo[
        title_matches | artist_matches
    ].copy()

    st.write(
        "Matching songs:",
        len(matching_songs)
    )


    if matching_songs.empty:

        st.warning(
            "No matching songs were found. "
            "Try another name or use Manual Prediction."
        )

    else:

        # Create readable and unique song labels
        song_options = []

        for index, song in matching_songs.iterrows():

            title = str(song["title"])

            artist = str(song["artist"])

            date = str(song["first_date"])

            track_id = str(song["track_id"])

            label = (
                title + " — " + artist
                + " | " + date
                + " | ID: " + track_id
            )

            song_options.append(label)


        matching_songs["display_name"] = song_options


        # Allow users to choose a song
        selected_song = st.selectbox(
            "Select a Song",
            song_options
        )


        selected_rows = matching_songs[
            matching_songs["display_name"]
            == selected_song
        ]

        song = selected_rows.iloc[0]


        # Display selected song information
        st.subheader(song["title"])

        st.write("Artist:", song["artist"])

        st.write(
            "First observed chart appearance:",
            song["first_date"]
        )


        # Create Spotify song link
        spotify_url = (
            "https://open.spotify.com/track/"
            + str(song["track_id"])
        )

        st.link_button(
            "Open Song on Spotify",
            spotify_url
        )


        # Automatically retrieve daily ranks and streams
        ranks = []

        streams = []

        for day in range(1, 8):

            rank_column = f"rank_day_{day}"

            streams_column = f"streams_day_{day}"

            rank = int(song[rank_column])

            daily_streams = int(song[streams_column])

            ranks.append(rank)

            streams.append(daily_streams)


        # Display quick statistics
        col1, col2, col3 = st.columns(3)

        days_on_chart = 0

        for rank in ranks:

            if rank > 0:

                days_on_chart += 1


        col1.metric(
            "Initial Rank",
            ranks[0]
        )

        col2.metric(
            "Days on Chart",
            f"{days_on_chart}/7"
        )

        col3.metric(
            "First-Week Chart Streams",
            f"{sum(streams):,}"
        )


        # Make prediction
        if st.button(
            "Predict Chart Success",
            type="primary",
            key="historical_predict"
        ):

            show_prediction(
                song["title"],
                song["artist"],
                ranks,
                streams,
                int(song["actual_outcome"])
            )


# STEP 12: Manual prediction page
with tab2:

    st.header("Manual Song Prediction")

    st.write(
        "Enter chart performance for a song "
        "that is not available in our historical dataset."
    )

    st.info(
        "Day 1 must be the first chart appearance. "
        "Enter rank 0 and streams 0 for uncharted days."
    )

    st.caption("Default values are fictional examples.")


    default_ranks = [
        80, 65, 50, 40, 30, 25, 20
    ]

    default_streams = [
        800000,
        950000,
        1100000,
        1250000,
        1400000,
        1500000,
        1700000
    ]


    with st.form("manual_prediction_form"):

        song_name = st.text_input(
            "Song Name",
            value="Example Song"
        )

        artist_name = st.text_input(
            "Artist Name",
            value="Example Artist"
        )

        ranks = []

        streams = []


        for i in range(7):

            st.write("Day", i + 1)

            col1, col2 = st.columns(2)

            rank = col1.number_input(
                "Chart Rank",
                min_value=0,
                max_value=200,
                value=default_ranks[i],
                step=1,
                key=f"manual_rank_{i}"
            )

            daily_streams = col2.number_input(
                "Daily Streams",
                min_value=0,
                value=default_streams[i],
                step=1000,
                key=f"manual_streams_{i}"
            )

            ranks.append(rank)

            streams.append(daily_streams)


        predict_button = st.form_submit_button(
            "Predict Chart Success",
            type="primary"
        )


    if predict_button:

        valid_input = True

        if ranks[0] == 0:

            st.error(
                "Day 1 must be a valid chart appearance."
            )

            valid_input = False


        # Validate daily values
        for i in range(7):

            if ranks[i] == 0 and streams[i] != 0:

                st.error(
                    f"Day {i + 1}: "
                    "Uncharted days must have zero recorded streams."
                )

                valid_input = False


            if ranks[i] > 0 and streams[i] == 0:

                st.error(
                    f"Day {i + 1}: "
                    "Charted days must have positive streams."
                )

                valid_input = False


        # Generate prediction
        if valid_input:

            show_prediction(
                song_name,
                artist_name,
                ranks,
                streams
            )


# STEP 13: Model performance page
with tab3:

    st.header("Machine Learning Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Validation Accuracy",
        f"{validation_accuracy * 100:.2f}%"
    )

    col2.metric(
        "Test Accuracy",
        f"{test_accuracy * 100:.2f}%"
    )

    col3.metric(
        "Precision",
        f"{test_metrics['precision'] * 100:.2f}%"
    )

    col4.metric(
        "Recall",
        f"{test_metrics['recall'] * 100:.2f}%"
    )


    col1, col2 = st.columns(2)

    col1.metric(
        "F1-Score",
        f"{test_metrics['f1_score']:.4f}"
    )

    col2.metric(
        "Balanced Accuracy",
        f"{test_metrics['balanced_accuracy'] * 100:.2f}%"
    )


    # Load final model comparison
    df_results = pd.read_csv(
        results_folder / "final_test_results.csv"
    )

    display_columns = [
        "model",
        "experiment",
        "test_accuracy",
        "precision",
        "recall",
        "f1_score",
        "balanced_accuracy"
    ]

    display_results = df_results[
        display_columns
    ].copy()

    display_results["test_accuracy"] = (
        display_results["test_accuracy"] * 100
    )

    display_results["balanced_accuracy"] = (
        display_results["balanced_accuracy"] * 100
    )

    display_results = display_results.round(4)

    display_results = display_results.rename(
        columns={
            "test_accuracy": "Test Accuracy (%)",
            "balanced_accuracy": "Balanced Accuracy (%)"
        }
    )

    st.subheader("Classifier Comparison")

    st.dataframe(
        display_results,
        hide_index=True
    )


    # Display comparison graph
    st.subheader("Final Testing Accuracy")

    st.image(
        str(
            results_folder / "final_test_comparison.png"
        )
    )


    # Display confusion matrix
    st.subheader("Selected Model Confusion Matrix")

    st.image(
        str(
            results_folder / "final_confusion_matrix.png"
        )
    )


    st.write(
        "Random Forest with chart features was selected "
        "based on validation balanced accuracy "
        "before final testing."
    )


# STEP 14: About project page
with tab4:

    st.header("About This Project")

    st.subheader("Research Objective")

    st.write(
        "This project investigates whether musical "
        "characteristics and early chart performance "
        "can predict long-term Spotify chart success."
    )


    st.subheader("Definition of a Lasting Hit")

    st.write(
        "A lasting hit is a song that appears on "
        "the Spotify Global Top 200 exactly 30 days "
        "after its first observed chart appearance."
    )


    st.subheader("Datasets")

    st.write("Original chart records: 362,182")

    st.write("Final merged songs: 1,377")

    st.write("Final training songs: 1,051")

    st.write("Final testing songs: 276")

    st.write("Songs excluded for the final safety gap: 50")


    st.subheader("Machine Learning Classifiers")

    st.write("1. Naive Bayes")

    st.write("2. K-Nearest Neighbor")

    st.write("3. Decision Tree")

    st.write("4. Random Forest")


    st.subheader("Key Findings")

    st.write(
        "Early chart performance was more useful "
        "than audio characteristics alone."
    )

    st.write(
        "Adding more features did not always "
        "improve prediction accuracy."
    )

    st.write(
        f"The selected Random Forest achieved "
        f"{test_accuracy * 100:.2f}% final test accuracy."
    )


    st.subheader("Limitations")

    st.write(
        "The model uses historical data from "
        "2017 to 2021."
    )

    st.write(
        "The model was trained only on songs "
        "available in both datasets."
    )

    st.write(
        "Historical search supports 276 testing "
        "songs, not the entire Spotify catalog."
    )

    st.write(
        "The model predicts chart presence on day 30, "
        "not 30 consecutive days on the chart."
    )

    st.write(
        "The model cannot predict whether an "
        "uncharted song will enter the chart."
    )

    st.write(
        "Future music trends may differ from "
        "our historical training data."
    )


# STEP 15: Website footer
st.divider()

st.caption(
    "CSC-325 Machine Learning | Academic Research Project"
)

st.caption(
    "Independent student project. "
    "Not affiliated with Spotify."
)