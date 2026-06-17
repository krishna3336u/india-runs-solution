# Redrob AI Candidate Ranker
URL:https://huggingface.co/spaces/krishna-singh-78/redrob-ranker

Ranks top 100 candidates from a pool of 100,000 for the Senior AI Engineer role at Redrob AI.

## 🎯 Approach

Multi-signal rule-based ranker that combines:
- **Title matching** (3x weight) - catches Tier 5 plain-language candidates
- **Experience scoring** (2x weight) - target band 5-9 years
- **Company background** - product companies (+), consulting firms (-)
- **Skills matching** - retrieval, ranking, LLM expertise
- **Career trajectory** - production vs research, tenure stability
- **Open source validation** - GitHub, papers, contributions
- **Redrob behavioral signals** (1.2x) - response rate, activity, notice period
- **Honeypot detection** - expert+0mo, non-AI titles with AI keywords

Sentence-BERT (all-MiniLM-L6-v2) used for semantic similarity (25% weight).

## 🛠️ Tech Stack

- Python 3.11
- Sentence-Transformers (CPU)
- Pandas, NumPy, Scikit-learn
- Streamlit (for web interface)

## 📋 Setup

```bash
pip install -r requirements.txt
