import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string

# Download nltk data (ek baar download hoga)
@st.cache_resource
def download_nltk():
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('punkt_tab')

download_nltk()

ps = PorterStemmer()

# Ye function bilkul WAISA hi hona chahiye jaisa Colab me use kiya tha
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
    
    text = y[:]
    y.clear()
    
    for i in text:
        y.append(ps.stem(i))
    
    return " ".join(y)

# Load model
@st.cache_resource
def load_model():
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model

# UI Setup
st.set_page_config(page_title="Spam Detector", page_icon="📧", layout="centered")

st.title("📧 SMS/Email Spam Detector")
st.markdown("*Powered by Machine Learning*")
st.markdown("---")

# Load model
vectorizer, model = load_model()

# Input box
user_input = st.text_area("✏️ **Enter your message here:**", height=150, 
                          placeholder="Type or paste your message...")

# Analyze button
if st.button("🔍 Analyze Message", type="primary", use_container_width=True):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text to analyze!")
    else:
        with st.spinner("Analyzing..."):
            # Transform
            transformed = transform_text(user_input)
            # Vectorize
            vectorized = vectorizer.transform([transformed])
            # Predict
            result = model.predict(vectorized)[0]
            prob = model.predict_proba(vectorized)[0]
            
            # Show result
            if result == 1:
                st.markdown(f"""
                <div style="background-color: #ffebee; padding: 1.5rem; border-radius: 10px; border-left: 5px solid #c62828;">
                    <h2 style="color: #c62828; margin: 0;">🚨 SPAM DETECTED!</h2>
                    <hr>
                    <p style="font-size: 18px;"><strong>Confidence:</strong> {prob[1]*100:.2f}%</p>
                    <p style="color: #666;">⚠️ This message appears to be spam. Be cautious!</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background-color: #e8f5e9; padding: 1.5rem; border-radius: 10px; border-left: 5px solid #2e7d32;">
                    <h2 style="color: #2e7d32; margin: 0;">✅ SAFE MESSAGE (HAM)</h2>
                    <hr>
                    <p style="font-size: 18px;"><strong>Confidence:</strong> {prob[0]*100:.2f}%</p>
                    <p style="color: #666;">✓ This message appears to be legitimate.</p>
                </div>
                """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **Model:** Multinomial Naive Bayes  
    **Vectorizer:** TF-IDF  
    **Dataset:** SMS Spam Collection  
    **Accuracy:** ~98%  
    """)
    
    st.markdown("---")
    st.header("📝 Examples")
    st.markdown("**Spam:**")
    st.code("Congratulations! You've won $1000 cash!")
    st.markdown("**Ham:**")
    st.code("Hey, are we meeting tomorrow?")
    
    st.markdown("---")
    st.caption("Made with ❤️")

st.markdown("---")