import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

FEATURES = ["pclass", "sex", "age", "fare"]


@st.cache_resource
def load_model(path: str = "model.joblib"):
    return joblib.load(path)


st.title("Would this passenger have survived?")
st.write("An educational model trained on historical Titanic passenger data.")

pclass = st.selectbox("Ticket class", options=[1, 2, 3], index=2)
sex = st.radio("Sex", options=["female", "male"], horizontal=True)
age = st.slider("Age", min_value=1, max_value=80, value=30)
fare = st.slider("Fare paid", min_value=0, max_value=500, value=30)

if st.button("Predict"):
    try:
        model = load_model("model.joblib")
    except FileNotFoundError:
        st.error("Model file (`model.joblib`) is missing. Train and save it first.")
        st.stop()
    except Exception as exc:
        st.error(f"Could not load the model cleanly: {exc}")
        st.stop()

    row = pd.DataFrame(
        [[int(pclass), str(sex), float(age), float(fare)]],
        columns=FEATURES,
    )

    try:
        if not hasattr(model, "predict_proba"):
            st.error("Loaded model does not support probability predictions.")
            st.stop()
        chance = float(model.predict_proba(row)[0][1])
    except Exception as exc:
        st.error(f"Prediction failed for the given input: {exc}")
        st.stop()

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.caption(
        "Educational example trained on historical Titanic data; not factual or medical/financial advice. "
        "No personal data is collected."
    )
