MindSense Streamlit deployment files

1. Put app.py, requirements.txt, and your trained stress_model.joblib in the same folder/repository.
2. Locally, install dependencies: pip install -r requirements.txt
3. Run: streamlit run app.py
4. For Streamlit Community Cloud, push these files to GitHub and deploy app.py.
5. The app loads stress_model.joblib relative to app.py, so it no longer expects the Colab /content path.

Important: the model artifact must contain the keys: model, features, class_values, feature_ranges, as expected by the frontend.
