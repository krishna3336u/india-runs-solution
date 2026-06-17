"""
app.py - Streamlit Web Interface
For HuggingFace Spaces / Streamlit Cloud deployment
"""
import streamlit as st
import json
import pandas as pd
import gzip
import os
from rank import rank_candidates, extract_features, days_since_date

st.set_page_config(page_title="Redrob AI Ranker", page_icon="🎯", layout="wide")
st.title("🎯 Redrob AI Candidate Ranker")
st.write("Ranks candidates for the Senior AI Engineer role using multi-signal scoring")

# Sidebar
st.sidebar.header("⚙️ Settings")
top_n = st.sidebar.slider("Number of top candidates", 10, 200, 100)

# File upload
uploaded = st.file_uploader(
    "Upload candidates file (JSONL or JSONL.GZ)",
    type=['jsonl', 'gz', 'json']
)

# Or use sample
use_sample = st.checkbox("Or use sample (first 1000 from sample_candidates.json)")

if st.button("🚀 Rank Candidates", type="primary"):
    candidates = []
    
    try:
        if uploaded:
            if uploaded.name.endswith('.gz'):
                with gzip.open(uploaded, 'rt') as f:
                    for line in f:
                        if line.strip():
                            candidates.append(json.loads(line))
            else:
                content = uploaded.read()
                if isinstance(content, bytes):
                    content = content.decode('utf-8')
                for line in content.split('\n'):
                    if line.strip():
                        candidates.append(json.loads(line))
        elif use_sample:
            with open('data/India_runs_data_and_ai_challenge/sample_candidates.json', 'r') as f:
                candidates = json.load(f)
        
        if not candidates:
            st.error("No candidates loaded. Please upload a file or use sample.")
        else:
            st.success(f"✅ Loaded {len(candidates)} candidates")
            
            with st.spinner(f"🤖 Ranking {len(candidates)} candidates..."):
                results = rank_candidates(candidates, top_n=top_n)
            
            st.success(f"✅ Top {len(results)} candidates ranked!")
            
            # Show top results
            st.subheader(f"🏆 Top {min(20, len(results))} Candidates")
            display_df = results[['rank', 'name', 'matched_title', 'exp_years', 'final_score']].head(20)
            st.dataframe(display_df, use_container_width=True)
            
            # Charts
            st.subheader("📊 Score Distribution")
            chart_data = results.head(50)[['name', 'final_score']].set_index('name')
            st.bar_chart(chart_data)
            
            # Full results table
            with st.expander("📋 View all results"):
                st.dataframe(results, use_container_width=True)
            
            # Download
            csv = results.to_csv(index=False)
            st.download_button(
                label="📥 Download submission.csv",
                data=csv,
                file_name="submission.csv",
                mime="text/csv"
            )
            
    except Exception as e:
        st.error(f"Error: {e}")
        st.exception(e)

# Info
with st.sidebar:
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.write("""
    This ranker uses:
    - **Title matching** (3x weight)
    - **Experience scoring** (2x weight)
    - **Company background** (product vs consulting)
    - **Skills matching** (retrieval/ranking/LLM)
    - **Career trajectory** (anti-title-chasing)
    - **Open source signals**
    - **Redrob behavioral signals** (1.2x)
    - **Honeypot detection**
    
    All scoring is local CPU-based, no API calls.
    """)