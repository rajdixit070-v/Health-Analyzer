import streamlit as st
import pandas as pd
import plotly.express as px
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import re

# Initialize Sentiment Analyzer
analyzer = SentimentIntensityAnalyzer()

# Risk dictionary: words that might indicate depression, anxiety or self-harm
RISK_KEYWORDS = [
    "depressed", "anxiety", "hopeless", "worthless", "suicide", "kill myself",
    "end it all", "give up", "tired of living", "no one cares", "lonely",
    "sad", "pain", "hurt", "miserable"
]

def clean_text(text):
    """Normalize and clean the message."""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters but keep punctuation like ?, ! for sentiment analysis
    text = re.sub(r'[^a-zA-Z0-9\s\.\?!,]', '', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def analyze_sentiment(text):
    """Analyze sentiment using VADER and TextBlob."""
    # VADER for Polarity Options
    vader_scores = analyzer.polarity_scores(text)
    compound = vader_scores['compound']
    
    # TextBlob for Subjectivity
    blob = TextBlob(text)
    subjectivity = blob.sentiment.subjectivity
    
    # Determine Label
    if compound >= 0.05:
        label = "Positive"
        color = "green"
    elif compound <= -0.05:
        label = "Negative"
        color = "red"
    else:
        label = "Neutral"
        color = "gray"
        
    return compound, subjectivity, label, color

def check_risk(text, compound_score):
    """Flag if text has high negativity or contains risk keywords."""
    text_lower = text.lower()
    
    # Check for direct keyword matches
    has_risk_words = any(word in text_lower for word in RISK_KEYWORDS)
    
    # Check for highly negative sentiment score via VADER
    has_high_negativity = compound_score <= -0.6
    
    if has_risk_words or has_high_negativity:
        return True, "⚠️ High Risk Alert: Depression or anxiety-related content detected. Professional support is recommended."
    return False, ""

def main():
    st.set_page_config(page_title="Mental Health Sentiment Analyzer", page_icon="🧠", layout="wide")
    
    st.title("🧠 Mental Health Chat Sentiment Analyzer")
    st.markdown("""
    Analyzes the emotional tone of user chat input to detect risk signals and flags negative or concerning messages in real-time.
    """)
    
    # Initialize session state for tracking message history and sentiment scores over time
    if "history" not in st.session_state:
        st.session_state.history = []
        
    # Input Area
    st.subheader("Chat Input")
    
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_area("How are you feeling today?", height=100, placeholder="Type your message here...")
        submitted = st.form_submit_button("Analyze Message", type="primary")
        
    if submitted:
        if user_input.strip():
            # 1. & 2. Accept & Clean User Input
            cleaned_text = clean_text(user_input)
            
            # 3. & 4. Analyze Sentiment & Extract Scores (VADER and TextBlob)
            compound, subjectivity, label, color = analyze_sentiment(cleaned_text)
            
            # Add to history for timestamp modeling/heatmap BEFORE displaying results
            # so the latest input is included in the history and heatmap right away
            st.session_state.history.append({
                "Message": user_input,
                "Compound Score": compound,
                "Subjectivity": subjectivity,
                "Label": label,
                "Message Length": len(user_input)
            })
        else:
            st.warning("Please enter a message to analyze.", icon="⚠️")
            
    # Display the latest result if history is not empty
    if len(st.session_state.history) > 0:
        latest = st.session_state.history[-1]
        
        st.markdown(f"### Most Recent Message Sentiment: **:{latest['Label'].lower()}[{latest['Label']}]**")
        
        # Display detailed scores
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Polarity (Compound Score)", value=f"{latest['Compound Score']:.2f}")
            st.caption("Ranges from -1 (Extremely Negative) to 1 (Extremely Positive)")
        with col2:
            st.metric(label="Subjectivity Score", value=f"{latest['Subjectivity']:.2f}")
            st.caption("0 is Objective, 1 is Subjective")
        
        # 6. Flag if text has high negativity
        is_risk, alert_msg = check_risk(latest['Message'], latest['Compound Score'])
        if is_risk:
            st.error(alert_msg, icon="🚨")
        elif latest['Label'] == "Negative":
            st.warning("Monitor closely: The message contains negative sentiment.", icon="⚠️")
        elif latest['Label'] == "Positive":
            st.success("Great! The message contains positive sentiment.", icon="✅")
        else:
            st.info("The message is relatively neutral.", icon="ℹ️")
                
        st.divider()
            
        # 7. Show emotional heatmap over time
        st.subheader("📊 Emotional Tracker & Heatmap")
        
        df = pd.DataFrame(st.session_state.history)
        df['Message Index'] = range(1, len(df) + 1)
        
        # Line chart for Polarity Trend
        st.write("### Emotional Trend Over Time")
        fig_line = px.line(
            df, 
            x="Message Index", 
            y="Compound Score", 
            markers=True, 
            color_discrete_sequence=['#1f77b4'],
            title="User Mood Variation (Polarity)"
        )
        # Add a zero line for reference
        fig_line.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="Neutral Baseline")
        fig_line.add_hrect(y0=-1, y1=-0.05, line_width=0, fillcolor="red", opacity=0.1, layer="below")
        fig_line.add_hrect(y0=0.05, y1=1, line_width=0, fillcolor="green", opacity=0.1, layer="below")
        
        fig_line.update_layout(yaxis_range=[-1.1, 1.1])
        st.plotly_chart(fig_line, use_container_width=True)
        
        # Heatmap / Scatter Matrix
        st.write("### Subjectivity vs. Polarity (Emotional Map)")
        fig_scatter = px.scatter(
            df,
            x="Subjectivity",
            y="Compound Score",
            color="Label",
            size="Message Length",
            hover_data=["Message Index", "Message"],
            title="Emotional Complexity Map",
            color_discrete_map={
                "Positive": "green",
                "Neutral": "gray",
                "Negative": "red"
            }
        )
        # Add quadrants
        fig_scatter.add_hline(y=0, line_dash="dot", line_color="black")
        fig_scatter.add_vline(x=0.5, line_dash="dot", line_color="black")
        fig_scatter.update_layout(
            xaxis_range=[-0.1, 1.1],
            yaxis_range=[-1.1, 1.1]
        )
        
        # Add quadrant labels
        fig_scatter.add_annotation(x=0.25, y=0.5, text="Objective Positive", showarrow=False, font=dict(color="green", size=10))
        fig_scatter.add_annotation(x=0.75, y=0.5, text="Subjective Positive", showarrow=False, font=dict(color="green", size=10))
        fig_scatter.add_annotation(x=0.25, y=-0.5, text="Objective Negative", showarrow=False, font=dict(color="red", size=10))
        fig_scatter.add_annotation(x=0.75, y=-0.5, text="Subjective Negative", showarrow=False, font=dict(color="red", size=10))

        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Display as a dataframe for reference
        with st.expander("Show Chat History"):
            st.dataframe(df[['Message Index', 'Message', 'Compound Score', 'Subjectivity', 'Label']], use_container_width=True)
        
        if st.button("Clear Chat History", type="secondary"):
            st.session_state.history = []
            st.rerun()

if __name__ == "__main__":
    main()
