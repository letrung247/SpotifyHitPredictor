# Spotify Hit Predictor

### What Makes a Song a Lasting Hit?

Predicting long-term Spotify chart success using machine learning.

**Course:** CSC-325 Machine Learning — Augustana College  
**Author:** Jay Nguyen

## Live application

[Open Spotify Hit Predictor](https://share.streamlit.io/)

> Replace the link above with the exact public `.streamlit.app` URL from the deployed application before committing this README.

## Research objective

This project investigates whether musical characteristics and early chart performance can predict long-term Spotify chart success. A lasting hit is defined as a track that appears on the Spotify Global Top 200 exactly 30 days after its first observed chart appearance. Predictions use only information from the first seven days and, where applicable, audio characteristics.

## Dataset and preparation

| Stage | Records |
|---|---:|
| Original global chart records | 362,182 |
| Original audio records | 32,833 |
| Unique chart tracks | 7,549 |
| Tracks after chart feature engineering | 6,955 |
| Tracks with matched chart and audio features | 1,377 |
| Final development tracks | 1,051 |
| Final testing tracks | 276 |
| Tracks excluded for the final temporal gap | 50 |

Chart source: [Spotify Charts dataset (Kaggle)](https://www.kaggle.com/datasets/dhruvildave/spotify-charts). The second source is the Spotify Songs audio-feature dataset (`spotify_songs.csv`); the original source URL and redistribution license should be verified and added before public submission.

The data was cleaned, matched by track ID and transformed into one record per track. The chronological split and 30-day gap ensured that training outcomes were known before the testing period began. The internal model-development split used 795 training tracks, 212 validation tracks and a 44-track temporal gap.

## Experiments

- **A — Audio only:** 11 attributes, including danceability, energy, loudness and tempo.
- **B — Chart only:** 8 first-week chart attributes, including rank, streams, days on chart and rank improvement.
- **C — Combined:** All 19 selected predictive attributes.

Four classifiers were compared: Gaussian Naive Bayes, K-Nearest Neighbor, Decision Tree and Random Forest. Hyperparameters were selected using validation balanced accuracy. The final testing dataset was not used for model selection.

### Final testing accuracy

| Classifier | Audio only | Chart only | Combined |
|---|---:|---:|---:|
| Naive Bayes | 47.10% | 68.84% | 71.38% |
| K-Nearest Neighbor | 48.19% | 81.16% | 76.45% |
| Decision Tree | 48.91% | 79.35% | 80.07% |
| Random Forest | 52.17% | 80.43% | 81.16% |

![Final testing accuracy comparison](Results/final_test_comparison.png)

### Selected model: Random Forest (chart only)

The selected model achieved the highest validation balanced accuracy. It uses 100 trees, maximum depth 8, minimum leaf size 1, entropy and square-root feature sampling. It was retrained on all 1,051 development tracks before final testing.

| Metric | Result |
|---|---:|
| Validation accuracy | 85.38% |
| Validation balanced accuracy | 85.30% |
| Final training accuracy | 88.68% |
| Final testing accuracy | 80.43% |
| Testing error rate | 19.57% |
| Testing balanced accuracy | 80.62% |
| Precision | 74.02% |
| Recall | 81.74% |
| F1-score | 0.7769 |
| Correct predictions | 222 / 276 |

![Selected model confusion matrix](Results/final_confusion_matrix.png)

The training-majority baseline achieved 41.67% test accuracy (50% balanced accuracy). Always predicting the majority class of the test set would retrospectively achieve 58.33% accuracy. KNN (chart only) and Random Forest (combined) tied for the highest observed test accuracy, 81.16%, but the deployment model remains the Random Forest selected before final testing to avoid test-set selection bias.

## Key findings

- Early chart performance was substantially more predictive than audio characteristics alone.
- Days on chart, rank improvement and total streams were informative features across the analyses.
- Adding audio attributes did not consistently improve classifier performance.
- Audio-only models performed close to chance in balanced accuracy and showed limited generalization.

## Web application

The Streamlit application loads the saved model without retraining. It supports searching 276 historical testing tracks, automatically calculating chart features, comparing predictions with actual outcomes, manual prediction for other tracks, daily chart visualizations, downloadable prediction results and classifier performance comparisons. Song and artist names are identifiers, not model inputs. Estimated probabilities are not calibrated guarantees.

## Run locally

Use Python 3.13 and the versions listed in `requirements.txt`.

```bash
git clone https://github.com/letrung247/SpotifyHitPredictor.git
cd SpotifyHitPredictor
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501` in a browser. Only load serialized model files from trusted sources.

## Repository structure

```text
SpotifyHitPredictor/
├── .streamlit/config.toml
├── Data/demo_songs.csv
├── Models/best_model.joblib
├── Results/
│   ├── final_confusion_matrix.png
│   ├── final_test_comparison.png
│   └── final_test_results.csv
├── app.py
└── requirements.txt
```

This repository contains the deployment application and selected results, not the full training datasets or training scripts.

## Limitations

- The chart data covers 2017–2021, and most matched tracks are from 2017–2019.
- Matching two data sources may introduce selection bias; different track IDs can represent versions of the same song.
- The target is presence on the chart on day 30, not 30 consecutive days of chart presence.
- The model applies to tracks already appearing on the Global Top 200, not songs that have never charted.
- Feature importance and correlation do not establish causation. The historical demonstration is not a new independent evaluation.
- Future music trends and streaming volumes may differ from the training period.

## Conclusion

Early chart performance provides useful information for predicting long-term chart success in the studied dataset. The validation-selected Random Forest achieved 80.43% accuracy on 276 held-out historical tracks and was integrated into a deployed Streamlit web application.

---

Independent academic project. Not affiliated with Spotify.
