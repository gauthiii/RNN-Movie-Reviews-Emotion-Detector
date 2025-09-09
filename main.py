# app.py
# ----------------------------
# Polished Streamlit UI for IMDB Sentiment
# ----------------------------
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow import keras
import streamlit as st

# ---------- Page config ----------
st.set_page_config(
    page_title="IMDB Sentiment Classifier",
    page_icon="🎬",
    layout="centered"
)

# ---------- Minimal CSS ----------
st.markdown("""
<style>
.badge {
  display:inline-block; padding:4px 10px; border-radius:999px;
  font-weight:600; font-size:0.95rem; line-height:1;
}
.badge-green { color:#0f5132; background:#d1e7dd; border:1px solid #badbcc; }
.badge-red   { color:#842029; background:#f8d7da; border:1px solid #f5c2c7; }

.kv {
  font-size: 1rem; margin: 0.25rem 0;
}
.kv b { font-weight:600; }
.value-green { color:#0f5132; font-weight:700; }
.value-red   { color:#842029; font-weight:700; }

.bar-wrap {
  width:100%; height:14px; background:#eee; border-radius:999px; overflow:hidden; margin-top:8px;
  border:1px solid #e5e5e5;
}
.bar-fill {
  height:100%;
  background: linear-gradient(90deg, #ccc, #8fd19e);
  transition: width 300ms ease;
}
.bar-fill.red {
  background: linear-gradient(90deg, #ccc, #f5a5ab);
}

.smallnote { color:#666; font-size:0.85rem; }
</style>
""", unsafe_allow_html=True)

# ---------- Load resources ----------
@st.cache_resource(show_spinner=False)
def get_word_index():
    return imdb.get_word_index()

@st.cache_resource(show_spinner=True)
def load_sentiment_model(model_path: str):
    custom_objects = {
        'Orthogonal': keras.initializers.Orthogonal,
    }
    model = keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

word_index = get_word_index()
reverse_word_index = {v: k for k, v in word_index.items()}
model = load_sentiment_model("simple_rnn_emotion_detector.h5")  # change if needed

# ---------- Helpers ----------
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

def preprocess_text(text: str, max_len: int):
    words = text.lower().split()
    encoded_review = [word_index.get(w, 2) + 3 for w in words]  # 2 is <UNK>, +3 shift
    padded_review = sequence.pad_sequences([encoded_review], maxlen=max_len)
    return padded_review, len(encoded_review)

# ---------- Sidebar controls ----------
st.sidebar.header("Settings")
threshold = st.sidebar.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.01)
max_len = st.sidebar.select_slider("Max Sequence Length", options=[50, 100, 200, 300, 400, 500], value=100)
st.sidebar.caption("• Larger max length can capture more context but may be slower.\n• Adjust threshold if you want stricter positives.")

# ---------- Header ----------
st.title("🎬 IMDB Movie Review Sentiment")
st.write("Enter a review and classify it as positive or negative.")

# ---------- Examples ----------
cols = st.columns(3)
if cols[0].button("👍 Example Positive"):
    st.session_state["user_input"] = "I absolutely loved this movie. Great performances and a compelling story."
if cols[1].button("👎 Example Negative"):
    st.session_state["user_input"] = "This was terrible and boring. I regret watching it."
if cols[2].button("🤷 Mixed Opinion"):
    st.session_state["user_input"] = "Some parts were amazing but overall it felt slow and predictable."

# ---------- Input ----------
user_input = st.text_area("Movie Review", value=st.session_state.get("user_input", ""), height=160, placeholder="Type or paste your review here...")

# ---------- Classify ----------
if st.button("Classify"):
    if not user_input.strip():
        st.warning("Please enter a movie review.")
    else:
        x, token_count = preprocess_text(user_input, max_len=max_len)
        prob = float(model.predict(x, verbose=0)[0][0])
        is_positive = prob >= threshold
        sentiment = "Positive" if is_positive else "Negative"
        color_class = "green" if is_positive else "red"
        emoji = "😊" if is_positive else "😞"

        # Top line with badge
        st.markdown(
            f"{emoji} Sentiment: <span class='badge badge-{color_class}'>{sentiment}</span>",
            unsafe_allow_html=True
        )

        # Value-only colored text lines
        st.markdown(
            f"<div class='kv'>Prediction Score: <span class='value-{color_class}'>{prob*100:.2f}%</span></div>",
            unsafe_allow_html=True
        )
        st.markdown(
            f"<div class='kv'>Threshold: <b>{threshold:.2f}</b> &nbsp;|&nbsp; Tokens: <b>{token_count}</b> &nbsp;|&nbsp; Max Len: <b>{max_len}</b></div>",
            unsafe_allow_html=True
        )

        # Confidence bar (styled)
        width_pct = int(round(prob * 100))
        bar_class = "bar-fill" + ("" if is_positive else " red")
        st.markdown(
            f"""
            <div class="bar-wrap">
              <div class="{bar_class}" style="width:{width_pct}%;"></div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.caption("Confidence bar (closer to 100% indicates stronger model confidence).")

        # Optional: show a lightly decoded preview (first 30 tokens) for transparency
        with st.expander("See preprocessed tokens (first 30)"):
            # show token IDs and first N decoded tokens
            token_ids = x[0].tolist()
            st.write(token_ids[-30:])
            decoded_preview = " ".join([reverse_word_index.get(i - 3, "?") for i in token_ids[-30:]])
            st.markdown(f"<span class='smallnote'>{decoded_preview}</span>", unsafe_allow_html=True)

else:
    st.info("Type a review or use an example, then click **Classify**.")

# ---------- Footer note ----------
st.markdown("<div class='smallnote'>Tip: Adjust the threshold in the sidebar to be stricter or more lenient.</div>", unsafe_allow_html=True)
