import streamlit as st
import joblib

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Fake News Detection")

st.title("Fake News Detection System")
st.write("Enter a news headline to check its prediction.")

news = st.text_area("Enter News Here")

if st.button("Check News"):
    if news.strip():
        data = vectorizer.transform([news])
        prediction = model.predict(data)[0]

        if prediction == "Real":
            st.success("Predicted Real News")
        else:
            st.error("Predicted Fake News")
    else:
        st.warning("Please enter some news.")

st.caption("Educational demo using a small training dataset.")