import streamlit as st
import joblib
from preprocess import preprocess_text

# Load model and vectorizer
model = joblib.load("model/spam_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Email Spam Classifier")
st.markdown("### Detect whether a message is Spam or Not Spam")

message = st.text_area(
    "Enter Email or SMS Message",
    height=200,
    placeholder="Type your message here..."
)

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        cleaned = preprocess_text(message)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)

        if prediction[0] == 1:
            st.error("🚫 This is a Spam Message")
        else:
            st.success("✅ This is a Genuine Message")

st.markdown("---")
st.caption("Built using Python, Scikit-learn, NLP & Streamlit")