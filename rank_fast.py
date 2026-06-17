"""
rank_fast.py - Fast version with smaller test first
Tests on 5000 candidates first, then if successful, runs on all 100K
"""
import json
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime, date
import time
import os
import sys

print("="*60)
print("🏆 Redrob AI Candidate Ranker v2.1 (FAST)")
print("="*60)
start_time = time.time()

DATA_DIR = "data/India_runs_data_and_ai_challenge"
CANDIDATES_FILE = os.path.join(DATA_DIR, "candidates.jsonl")
JOB_DESC_FILE = os.path.join(DATA_DIR, "job_description.docx")
OUTPUT_FILE = "output/submission.csv"

# ============= LOAD CANDIDATES =============
print("\n📂 Loading candidates...")
candidates = []
with open(CANDIDATES_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            candidates.append(json.loads(line))

print(f"✅ Loaded {len(candidates)} candidates")

# Check for test mode
TEST_MODE = '--full' not in sys.argv
if TEST_MODE:
    print("⚡ TEST MODE: Using first 5000 candidates")
    candidates = candidates[:5000]
    OUTPUT_FILE = "output/submission_test.csv"
else:
    print("🚀 FULL MODE: Using all 100K candidates")

# ============= LOAD JOB DESCRIPTION =============
print("\n📋 Loading job description...")
job_text = None
try:
    import docx
    doc = docx.Document(JOB_DESC_FILE)
    job_text = '\n'.join([para.text for para in doc.paragraphs])
    print(f"✅ Job description loaded ({len(job_text)} chars)")
except Exception as e:
    print(f"⚠️ Error: {e}")

if not job_text:
    job_text = "Senior AI Engineer production embeddings retrieval vector databases ranking evaluation Python"

# ============= SCORING KEYWORDS =============
# (Same as before - copy all keyword dictionaries from rank.py)
# I'll put them all here for a complete file:

AI_TITLES = {
    'senior ai engineer': 14, 'ai engineer': 12, 'senior machine learning engineer': 14,
    'machine learning engineer': 12, 'ml engineer': 12, 'senior ml engineer': 14,
    'senior data scientist': 13, 'data scientist': 11, 'senior applied scientist': 14,
    'applied scientist': 12, 'research engineer': 10, 'ml research engineer': 11,
    'nlp engineer': 11, 'deep learning engineer': 11, 'recommendation engineer': 12,
    'search engineer': 11, 'relevance engineer': 12, 'ranking engineer': 12,
    'retrieval engineer': 11, 'llm engineer': 10, 'mlops engineer': 9,
    'data engineer': 7, 'analytics engineer': 7, 'ai/ml engineer': 12,
    'senior research engineer': 12, 'staff ml engineer': 15, 'principal ml engineer': 16,
}

TRAP_TITLES = {
    'hr manager': -12, 'human resources': -12, 'recruiter': -11,
    'content writer': -12, 'copywriter': -12, 'graphic designer': -12,
    'ui designer': -10, 'ux designer': -10, 'civil engineer': -12,
    'mechanical engineer': -12, 'accountant': -12, 'sales executive': -11,
    'marketing manager': -11, 'customer support': -11, 'operations manager': -10,
    'business analyst': -8, 'project manager': -9, 'product manager': -7,
    'frontend developer': -7, 'backend developer': -7, 'qa engineer': -9,
    'data analyst': -5, 'teacher': -10, 'consultant': -7,
}

CONSULTING_FIRMS = {
    'tcs', 'infosys', 'wipro', 'hcl', 'accenture', 'cognizant', 'capgemini',
    'tech mahindra', 'mindtree', 'persistent', 'mphasis', 'genpact',
    'deloitte', 'pwc', 'kpmg', 'ey',
}

PRODUCT_COMPANIES = {
    'google', 'meta', 'amazon', 'microsoft', 'apple', 'netflix', 'nvidia',
    'openai', 'anthropic', 'huggingface', 'flipkart', 'phonepe', 'paytm',
    'razorpay', 'cred', 'ola', 'swiggy', 'zomato', 'byjus', 'freshworks',
    'zoho', 'myntra', 'meesho', 'sharechat', 'salesforce', 'oracle', 'sap',
    'adobe', 'snowflake', 'databricks', 'stripe', 'airbnb', 'uber', 'linkedin',
    'github', 'mongodb', 'elastic', 'redrob',
}

RETRIEVAL_KEYWORDS = {
    'pinecone': 6, 'weaviate': 6, 'qdrant': 6, 'milvus': 6, 'faiss': 6,
    'vector database': 6, 'vector search': 6, 'sentence-transformers': 6,
    'rag': 5, 'retrieval augmented': 6, 'semantic search': 4, 'bm25': 5,
    'embedding': 3, 'embeddings': 3, 'rerank': 5, 'dense retrieval': 5,
    'hybrid search': 5, 'bge': 5, 'e5': 5, 'colbert': 6,
}

EVAL_KEYWORDS = {
    'ndcg': 6, 'mrr': 5, 'map': 5, 'learning to rank': 6, 'lambdarank': 6,
    'ranknet': 6, 'listnet': 5, 'a/b testing': 4, 'offline evaluation': 5,
    'online evaluation': 5, 'evaluation framework': 4, 'relevance': 4,
}

LLM_KEYWORDS = {
    'llm': 2, 'large language model': 3, 'gpt': 1, 'claude': 2, 'gemini': 2,
    'llama': 2, 'bert': 3, 'transformer': 3, 'transformers': 3,
    'fine-tuning': 4, 'finetuning': 4, 'lora': 4, 'qlora': 4, 'peft': 4,
    'instruction tuning': 4, 'rlhf': 3, 'dpo': 3, 'huggingface': 2,
    'prompt engineering': -1, 'langchain': 1,
}

PRODUCTION_KEYWORDS = {
    'production': 3, 'deployed': 3, 'scaled': 2, 'users': 2, 'million': 2,
    'a/b test': 3, 'experiment': 2, 'mlops': 2, 'kubernetes': 1, 'docker': 1,
    'aws': 1, 'gcp': 1, 'azure': 1, 'sagemaker': 3, 'distributed systems': 3,
    'scalable': 2, 'shipped': 2, 'launched': 2,
}

OSS_KEYWORDS = {
    'github': 2, 'open source': 4, 'open-source': 4, 'contributor': 2,
    'maintainer': 3, 'arxiv': 4, 'paper': 3, 'conference': 3, 'kaggle': 3,
}

ACTIVITY_KEYWORDS = {
    'actively looking': 6, 'open to work': 5, 'available immediately': 5,
}

PREFERRED_LOCATIONS = [
    'noida', 'pune', 'delhi', 'gurgaon', 'mumbai', 'bangalore', 'hyderabad',
    'chennai', 'india', 'maharashtra', 'karnataka',
]

# ============= UTILITY FUNCTIONS =============
def days_since_date(date_str):
    if not date_str or date_str == 'null' or date_str is None:
        return 9999
    try:
        d = datetime.strptime(str(date_str)[:10], '%Y-%m-%d').date()
        return (date.today() - d).days
    except:
        return 9999

def title_matches(current_title, title_dict):
    title_lower = current_title.lower()
    best_score = 0
    best_match = None
    for title_pattern, points in title_dict.items():
        if title_pattern in title_lower:
            if abs(points) > abs(best_score):
                best_score = points
                best_match = title_pattern
    return best_score, best_match

def count_keyword_matches(text, keyword_dict):
    text_lower = text.lower()
    total_score = 0
    for keyword, points in keyword_dict.items():
        if keyword in text_lower:
            total_score += points
    return total_score

# ============= FEATURE EXTRACTION =============
print("\n🔍 Extracting features...")

def extract_features(cand, idx):
    profile = cand.get('profile', {})
    career = cand.get('career_history', [])
    education = cand.get('education', [])
    skills = cand.get('skills', [])
    signals = cand.get('redrob_signals', {})
    
    candidate_id = cand.get('candidate_id', f'CAND_{idx:07d}')
    name = profile.get('anonymized_name', f'Candidate_{idx}')
    current_title = profile.get('current_title', '') or ''
    current_company = profile.get('current_company', '') or ''
    location = (profile.get('location', '') or '').lower()
    country = (profile.get('country', '') or '').lower()
    years_exp = profile.get('years_of_experience', 0) or 0
    headline = profile.get('headline', '') or ''
    summary = profile.get('summary', '') or ''
    
    # Build full text
    full_text_parts = [headline, summary, current_title, current_company]
    for job in career:
        full_text_parts.extend([job.get('title', ''), job.get('company', ''), job.get('description', '')])
    for skill in skills:
        full_text_parts.append(skill.get('name', ''))
    
    full_text = ' '.join([str(p) for p in full_text_parts if p])
    full_text_lower = full_text.lower()
    
    # Title scoring
    ai_score, ai_match = title_matches(current_title, AI_TITLES)
    trap_score, trap_match = title_matches(current_title, TRAP_TITLES)
    title_score = ai_score if abs(ai_score) > abs(trap_score) else trap_score
    title_match = ai_match if abs(ai_score) > abs(trap_score) else trap_match
    
    # Experience
    exp_years = years_exp
    if exp_years == 0 and career:
        total_months = sum(job.get('duration_months', 0) or 0 for job in career)
        exp_years = total_months / 12.0
    
    if 6 <= exp_years <= 8: exp_score = 10
    elif 5 <= exp_years <= 9: exp_score = 8
    elif 4 <= exp_years < 5: exp_score = 4
    elif 9 < exp_years <= 12: exp_score = 3
    elif exp_years < 2: exp_score = -10
    elif exp_years < 4: exp_score = -2
    else: exp_score = 0
    
    # Company scoring
    company_score = 0
    matched_product_companies = []
    consulting_jobs = 0
    total_jobs = 0
    
    all_companies = [current_company] if current_company else []
    for job in career:
        comp = job.get('company', '')
        if comp:
            all_companies.append(comp)
    
    for company in all_companies:
        company_lower = company.lower()
        total_jobs += 1
        for prod_co in PRODUCT_COMPANIES:
            if prod_co in company_lower:
                company_score += 5
                if prod_co not in matched_product_companies:
                    matched_product_companies.append(prod_co)
                break
        for cons in CONSULTING_FIRMS:
            if cons in company_lower:
                consulting_jobs += 1
                break
    
    if total_jobs > 0:
        cons_ratio = consulting_jobs / total_jobs
        if cons_ratio >= 0.8 and len(matched_product_companies) == 0:
            company_score -= 15
    
    # Skills
    skill_quality_score = 0
    matched_skill_names = []
    
    for skill in skills:
        skill_name = skill.get('name', '') or ''
        proficiency = (skill.get('proficiency', '') or '').lower()
        duration_months = skill.get('duration_months', 0) or 0
        matched_skill_names.append(skill_name)
        skill_lower = skill_name.lower()
        
        for keyword, points in {**RETRIEVAL_KEYWORDS, **EVAL_KEYWORDS,
                                **LLM_KEYWORDS, **PRODUCTION_KEYWORDS}.items():
            if keyword in skill_lower or skill_lower in keyword:
                prof_mult = {'beginner': 0.3, 'intermediate': 0.6,
                            'advanced': 0.9, 'expert': 1.0}.get(proficiency, 0.5)
                dur_mult = min(duration_months / 24, 1.0) if duration_months else 0.2
                skill_quality_score += points * prof_mult * dur_mult
                break
    
    skills_total = (skill_quality_score + 
                    count_keyword_matches(full_text, EVAL_KEYWORDS) * 0.3 +
                    count_keyword_matches(full_text, RETRIEVAL_KEYWORDS) * 0.4 +
                    count_keyword_matches(full_text, LLM_KEYWORDS) * 0.2 +
                    count_keyword_matches(full_text, PRODUCTION_KEYWORDS) * 0.2)
    
    # Redrob signals
    redrob_score = 0
    response_rate = signals.get('recruiter_response_rate', 0) or 0
    if response_rate >= 0.7: redrob_score += 6
    elif response_rate >= 0.5: redrob_score += 4
    
    last_active = signals.get('last_active_date')
    days_inactive = days_since_date(last_active)
    if days_inactive <= 30: redrob_score += 3
    elif days_inactive > 365: redrob_score -= 8
    
    if signals.get('open_to_work_flag', False):
        redrob_score += 5
    
    notice = signals.get('notice_period_days', 90) or 90
    if notice <= 30: redrob_score += 3
    
    # OSS
    oss_text = count_keyword_matches(full_text, OSS_KEYWORDS)
    github_score_val = signals.get('github_activity_score', -1)
    github_score = 0
    if github_score_val is not None and github_score_val >= 40:
        github_score = 5
    oss_score = oss_text * 0.5 + github_score
    
    # Location
    location_score = 0
    for loc in PREFERRED_LOCATIONS:
        if loc in location:
            location_score = 3
            break
    if 'india' in country or not country:
        location_score += 2
    
    # Total
    score = (title_score * 3 + exp_score * 2 + company_score + 
             skills_total + oss_score + redrob_score * 1.2 + location_score)
    
    return {
        'index': idx,
        'candidate_id': candidate_id,
        'name': name,
        'matched_title': title_match or 'unknown',
        'current_title': current_title,
        'current_company': current_company,
        'exp_years': exp_years,
        'matched_skills': matched_skill_names[:10],
        'matched_companies': matched_product_companies[:5],
        'location': location[:50],
        'full_text': full_text[:2000],  # Shorter for speed!
        'total_score': score,
    }

features_list = []
for i, cand in enumerate(candidates):
    feat = extract_features(cand, i)
    features_list.append(feat)
    if (i + 1) % 1000 == 0:
        print(f"  Processed {i+1}/{len(candidates)}...")

df = pd.DataFrame(features_list)
print(f"\n✅ Processed {len(df)} candidates in {time.time()-start_time:.1f}s")

# ============= SEMANTIC SIMILARITY (OPTIMIZED) =============
print("\n🤖 Computing semantic similarity (CPU optimized)...")

# Use smaller batch size to avoid memory issues
model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
model.max_seq_length = 128  # Shorter sequences = faster!

batch_size = 16  # Smaller batches!
texts = [t[:500] if t.strip() else "no information" for t in df['full_text'].tolist()]

print(f"  Encoding {len(texts)} texts with batch_size={batch_size}...")
embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, 
                           convert_to_numpy=True, normalize_embeddings=True)
embeddings = embeddings.astype('float32')

job_embedding = model.encode([job_text[:500]], normalize_embeddings=True)
semantic_sim = np.dot(embeddings, job_embedding.T).flatten()
semantic_sim = (semantic_sim + 1) / 2
df['semantic_score'] = semantic_sim

print(f"✅ Semantic similarity computed")

# ============= FINAL SCORING =============
print("\n🎯 Computing final scores...")

df['rule_norm'] = (df['total_score'] - df['total_score'].min()) / \
                  (df['total_score'].max() - df['total_score'].min() + 1e-6)

df['final_score'] = df['rule_norm'] * 0.75 + df['semantic_score'] * 0.25

# ============= RANK TOP 100 =============
print("\n🏆 Selecting top 100...")

df_sorted = df.sort_values(['final_score', 'candidate_id'], ascending=[False, True])
top_100 = df_sorted.head(100).copy()
top_100['rank'] = range(1, 101)

print("\n📋 Top 20 Candidates:")
for _, row in top_100.head(20).iterrows():
    print(f"  #{row['rank']:3d}: {row['name'][:30]:30s} | "
          f"{str(row['matched_title'])[:35]:35s} | "
          f"{row['exp_years']:.0f}y | score={row['final_score']:.3f}")

# ============= REASONING =============
print("\n💭 Generating reasoning...")

def generate_reasoning(row, rank):
    name = row['name']
    title = row['current_title']
    exp = row['exp_years']
    companies = row['matched_companies'][:2]
    
    if rank <= 10:
        if companies:
            return f"{name} ({title}, {exp:.0f}y): Strong fit with experience at {', '.join(companies)}. Aligns with senior AI engineer requirements on retrieval/ranking systems."
        return f"{name} ({title}, {exp:.0f}y): Strong JD alignment with senior AI engineer profile."
    elif rank <= 30:
        return f"{name} ({title}, {exp:.0f}y): Good fit based on AI/ML background and experience level."
    elif rank <= 70:
        return f"{name} ({title}, {exp:.0f}y): Mid-tier match with some relevant signals."
    else:
        return f"{name} ({title}, {exp:.0f}y): Included as breadth at rank {rank}."

top_100['reasoning'] = top_100.apply(lambda r: generate_reasoning(r, r['rank']), axis=1)

# ============= SAVE =============
os.makedirs("output", exist_ok=True)
submission = pd.DataFrame({
    'candidate_id': top_100['candidate_id'].values,
    'rank': top_100['rank'].values,
    'score': top_100['final_score'].round(6).values,
    'reasoning': top_100['reasoning'].values
})

submission.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

elapsed = time.time() - start_time
print(f"\n{'='*60}")
print(f"✅ Saved: {OUTPUT_FILE}")
print(f"⏱️  Runtime: {elapsed:.1f}s")
print(f"📊 Score range: {submission['score'].min():.4f} - {submission['score'].max():.4f}")
print(f"{'='*60}")

if TEST_MODE:
    print("\n💡 This was TEST MODE (5000 candidates)")
    print("   To run on full 100K, use: python rank_fast.py --full")