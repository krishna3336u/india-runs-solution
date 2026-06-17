"""
rank.py - Redrob AI Candidate Ranker v2.0 (FIXED)
Ranks candidates for Senior AI Engineer role
Usage: python rank.py
Output: output/submission.csv (top 100 ranked candidates)
"""
import json
import gzip
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime, date
import time
import os

print("="*60)
print("🏆 Redrob AI Candidate Ranker v2.0")
print("="*60)
start_time = time.time()

# ============= CONFIGURATION =============
DATA_DIR = "data/India_runs_data_and_ai_challenge"
CANDIDATES_FILE = os.path.join(DATA_DIR, "candidates.jsonl")
CANDIDATES_GZ = os.path.join(DATA_DIR, "candidates.jsonl.gz")
JOB_DESC_FILE = os.path.join(DATA_DIR, "job_description.docx")  # FIXED: .docx
OUTPUT_FILE = "output/submission.csv"

# ============= LOAD CANDIDATES =============
print("\n📂 Loading candidates...")

candidates = []
if os.path.exists(CANDIDATES_FILE):
    with open(CANDIDATES_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
elif os.path.exists(CANDIDATES_GZ):
    with gzip.open(CANDIDATES_GZ, 'rt', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
else:
    print(f"❌ ERROR: Cannot find candidates file in {DATA_DIR}")
    exit(1)

print(f"✅ Loaded {len(candidates)} candidates")

# ============= LOAD JOB DESCRIPTION (FIXED for .docx) =============
print("\n📋 Loading job description...")
job_text = None
try:
    if JOB_DESC_FILE.endswith('.docx'):
        import docx
        doc = docx.Document(JOB_DESC_FILE)
        job_text = '\n'.join([para.text for para in doc.paragraphs])
        print(f"✅ Job description loaded from .docx ({len(job_text)} chars)")
    else:
        with open(JOB_DESC_FILE, 'r', encoding='utf-8') as f:
            job_text = f.read()
        print(f"✅ Job description loaded ({len(job_text)} chars)")
except Exception as e:
    print(f"⚠️ Could not load job description: {e}")

if not job_text:
    print("⚠️ Using default job description")
    job_text = """Senior AI Engineer with 5-9 years experience in production embeddings-based 
retrieval systems (sentence-transformers, BGE, E5), vector databases (Pinecone, 
Weaviate, Qdrant, FAISS), strong Python, evaluation frameworks (NDCG, MRR, MAP, 
A/B testing), LLM fine-tuning (LoRA, QLoRA). Located in or willing to relocate 
to Noida/Pune, India."""

# ============= SCORING KEYWORDS =============

# AI/ML Engineer titles (strong positive)
AI_TITLES = {
    'senior ai engineer': 14, 'staff ai engineer': 15, 'principal ai engineer': 16,
    'ai engineer': 12, 'lead ai engineer': 14,
    'senior machine learning engineer': 14, 'staff machine learning engineer': 15,
    'principal machine learning engineer': 16, 'lead machine learning engineer': 14,
    'machine learning engineer': 12, 'ml engineer': 12, 'senior ml engineer': 14,
    'staff ml engineer': 15, 'principal ml engineer': 16, 'lead ml engineer': 14,
    'senior data scientist': 13, 'staff data scientist': 14, 'principal data scientist': 15,
    'lead data scientist': 13, 'data scientist': 11,
    'senior applied scientist': 14, 'staff applied scientist': 15,
    'principal applied scientist': 16, 'lead applied scientist': 14,
    'applied scientist': 12,
    'senior research engineer': 12, 'staff research engineer': 13,
    'principal research engineer': 14, 'lead research engineer': 13,
    'research engineer': 10, 'ml research engineer': 11,
    'senior nlp engineer': 13, 'nlp engineer': 11,
    'senior deep learning engineer': 13, 'deep learning engineer': 11,
    'recommendation engineer': 12, 'recommendation systems engineer': 12,
    'search engineer': 11, 'search relevance engineer': 12,
    'relevance engineer': 12, 'ranking engineer': 12,
    'retrieval engineer': 11, 'llm engineer': 10,
    'mlops engineer': 9, 'ml platform engineer': 10,
    'data engineer': 7, 'analytics engineer': 7,
    'ai/ml engineer': 12, 'senior ai/ml engineer': 14,
}

# Non-AI titles (strong negative - these are TRAPS)
TRAP_TITLES = {
    'hr manager': -12, 'human resources': -12, 'recruiter': -11,
    'content writer': -12, 'copywriter': -12, 'technical writer': -8,
    'graphic designer': -12, 'ui designer': -10, 'ux designer': -10,
    'civil engineer': -12, 'mechanical engineer': -12, 'electrical engineer': -10,
    'accountant': -12, 'chartered accountant': -12,
    'sales executive': -11, 'sales manager': -10,
    'marketing manager': -11, 'digital marketing': -10,
    'customer support': -11, 'customer service': -11,
    'operations manager': -10,
    'business analyst': -8, 'project manager': -9,
    'product manager': -7,
    'frontend developer': -7, 'backend developer': -7, 'fullstack developer': -8,
    'web developer': -8, 'mobile developer': -8,
    'android developer': -8, 'ios developer': -8,
    'devops engineer': -6, 'qa engineer': -9, 'test engineer': -9,
    'data analyst': -5, 'database administrator': -8,
    'system administrator': -8, 'network engineer': -9,
    'consultant': -7, 'associate consultant': -7,
    'teacher': -10, 'lecturer': -8, 'trainer': -8,
}

# Consulting firms (mentioned in JD)
CONSULTING_FIRMS = {
    'tcs', 'tata consultancy', 'infosys', 'wipro', 'hcl', 'hcl technologies',
    'accenture', 'cognizant', 'capgemini', 'tech mahindra', 'mindtree',
    'lti', 'persistent', 'mphasis', 'genpact', 'deloitte', 'pwc', 'kpmg', 'ey',
    'ibm global services', 'hexaware', 'cyient', 'zensar', 'syntel',
    'atos', 'dxc', 'virtusa', 'csc',
}

# Product companies (positive)
PRODUCT_COMPANIES = {
    'google', 'meta', 'facebook', 'amazon', 'aws', 'microsoft', 'apple',
    'netflix', 'nvidia', 'openai', 'anthropic', 'huggingface', 'cohere',
    'flipkart', 'phonepe', 'paytm', 'razorpay', 'cred', 'zerodha',
    'ola', 'swiggy', 'zomato', 'byjus', 'freshworks', 'zoho', 'inmobi',
    'myntra', 'meesho', 'lenskart', 'urban company', 'sharechat',
    'salesforce', 'oracle', 'sap', 'adobe', 'vmware', 'snowflake', 'databricks',
    'palantir', 'stripe', 'coinbase', 'airbnb', 'uber', 'linkedin',
    'twitter', 'spotify', 'dropbox', 'github', 'gitlab', 'mongodb',
    'elastic', 'redis', 'confluent', 'cloudera',
    'goldman sachs', 'jpmorgan', 'morgan stanley', 'de shaw', 'two sigma',
    'redrob', 'redrob ai',
}

# Production deployment signals
PRODUCTION_KEYWORDS = {
    'production': 3, 'deployed': 3, 'scaled': 2, 'users': 2, 'million': 2,
    'real-time': 2, 'low latency': 2, 'a/b test': 3, 'experiment': 2,
    'monitoring': 1, 'mlops': 2, 'kubernetes': 1, 'docker': 1,
    'aws': 1, 'gcp': 1, 'azure': 1, 'sagemaker': 3, 'vertex': 2,
    'distributed systems': 3, 'scalable': 2, 'shipped': 2, 'launched': 2,
    'go-live': 2, 'rollout': 2, 'productionize': 3,
}

# Evaluation expertise (critical per JD)
EVAL_KEYWORDS = {
    'ndcg': 6, 'mrr': 5, 'map': 5, 'precision': 2, 'recall': 2, 'auc': 2,
    'learning to rank': 6, 'lambdarank': 6, 'ranknet': 6, 'listnet': 5,
    'click-through rate': 3, 'ctr': 3, 'a/b testing': 4,
    'offline evaluation': 5, 'online evaluation': 5,
    'evaluation framework': 4, 'benchmark': 3, 'relevance': 4,
    'ranking quality': 4, 'retrieval quality': 4,
}

# Retrieval/Vector DB (core JD requirement)
RETRIEVAL_KEYWORDS = {
    'pinecone': 6, 'weaviate': 6, 'qdrant': 6, 'milvus': 6, 'chroma': 6,
    'faiss': 6, 'opensearch': 4, 'elasticsearch': 3, 'vector database': 6,
    'vector search': 6, 'sentence-transformers': 6, 'sbert': 5,
    'bge': 5, 'e5': 5, 'dpr': 5, 'colbert': 6,
    'rag': 5, 'retrieval augmented': 6, 'semantic search': 4,
    'hybrid search': 5, 'dense retrieval': 5, 'bm25': 5,
    'embedding': 3, 'embeddings': 3, 'rerank': 5, 'cross-encoder': 4,
}

# LLM keywords
LLM_KEYWORDS = {
    'llm': 2, 'large language model': 3, 'gpt': 1, 'gpt-4': 2,
    'claude': 2, 'gemini': 2, 'llama': 2, 'mistral': 2,
    'bert': 3, 'transformer': 3, 'transformers': 3, 'attention': 3,
    'fine-tuning': 4, 'finetuning': 4, 'lora': 4, 'qlora': 4, 'peft': 4,
    'instruction tuning': 4, 'rlhf': 3, 'dpo': 3,
    'prompt engineering': -1, 'langchain': 1,
    'huggingface': 2, 'inference': 2, 'quantization': 3,
}

# Open source signals
OSS_KEYWORDS = {
    'github': 2, 'open source': 4, 'open-source': 4, 'contributor': 2,
    'maintainer': 3, 'pull request': 2, 'arxiv': 4, 'paper': 3,
    'conference': 3, 'speaker': 3, 'blog post': 2,
    'kaggle': 3, 'stackoverflow': 2, 'patents': 3,
}

# Activity signals
ACTIVITY_KEYWORDS = {
    'actively looking': 6, 'open to work': 5, 'available immediately': 5,
    'immediate joiner': 5, 'shorter notice': 3, 'short notice': 3,
    'serving notice': 2, 'in notice period': 2,
}

# Preferred locations
PREFERRED_LOCATIONS = [
    'noida', 'pune', 'delhi', 'gurgaon', 'gurugram', 'mumbai', 'bangalore',
    'bengaluru', 'hyderabad', 'chennai', 'kolkata', 'india', 'maharashtra',
    'karnataka', 'telangana', 'haryana', 'ncr', 'delhi ncr',
]

# ============= UTILITY FUNCTIONS =============
def days_since_date(date_str):
    """Calculate days since given date"""
    if not date_str or date_str == 'null' or date_str is None:
        return 9999
    try:
        d = datetime.strptime(str(date_str)[:10], '%Y-%m-%d').date()
        return (date.today() - d).days
    except:
        return 9999

def title_matches(current_title, title_dict):
    """Check if title matches any in dict"""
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
    """Count keyword matches and return score"""
    text_lower = text.lower()
    total_score = 0
    for keyword, points in keyword_dict.items():
        if keyword in text_lower:
            total_score += points
    return total_score

# ============= FEATURE EXTRACTION =============
print("\n🔍 Extracting features...")

def extract_features(cand, idx):
    """Extract all features from a candidate"""
    
    profile = cand.get('profile', {})
    career = cand.get('career_history', [])
    education = cand.get('education', [])
    skills = cand.get('skills', [])
    certifications = cand.get('certifications', [])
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
        full_text_parts.extend([
            job.get('title', ''), job.get('company', ''), job.get('description', '')
        ])
    for edu in education:
        full_text_parts.extend([edu.get('institution', ''), edu.get('degree', '')])
    for skill in skills:
        full_text_parts.append(skill.get('name', ''))
    for cert in certifications:
        full_text_parts.extend([cert.get('name', ''), cert.get('issuer', '')])
    
    full_text = ' '.join([str(p) for p in full_text_parts if p])
    full_text_lower = full_text.lower()
    
    # Title scoring
    ai_score, ai_match = title_matches(current_title, AI_TITLES)
    trap_score, trap_match = title_matches(current_title, TRAP_TITLES)
    if abs(ai_score) > abs(trap_score):
        title_score = ai_score
        title_match = ai_match
    else:
        title_score = trap_score
        title_match = trap_match
    
    # Experience scoring
    exp_years = years_exp
    if exp_years == 0 and career:
        total_months = sum(job.get('duration_months', 0) or 0 for job in career)
        exp_years = total_months / 12.0
    
    if 6 <= exp_years <= 8:
        exp_score, exp_match = 10, "ideal"
    elif 5 <= exp_years <= 9:
        exp_score, exp_match = 8, "in_band"
    elif 4 <= exp_years < 5:
        exp_score, exp_match = 4, "junior_band"
    elif 9 < exp_years <= 12:
        exp_score, exp_match = 3, "senior_band"
    elif exp_years < 2:
        exp_score, exp_match = -10, "too_junior"
    elif exp_years < 4:
        exp_score, exp_match = -2, "below_band"
    elif exp_years > 15:
        exp_score, exp_match = -5, "very_senior"
    else:
        exp_score, exp_match = 0, "neutral"
    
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
        is_consulting = False
        
        for prod_co in PRODUCT_COMPANIES:
            if prod_co in company_lower or company_lower in prod_co:
                company_score += 5
                if prod_co not in matched_product_companies:
                    matched_product_companies.append(prod_co)
                break
        
        for cons in CONSULTING_FIRMS:
            if cons in company_lower:
                is_consulting = True
                break
        
        if is_consulting:
            consulting_jobs += 1
    
    if total_jobs > 0:
        cons_ratio = consulting_jobs / total_jobs
        if cons_ratio >= 0.8 and len(matched_product_companies) == 0:
            company_score -= 15
        elif cons_ratio >= 0.5 and len(matched_product_companies) <= 1:
            company_score -= 8
        elif cons_ratio > 0 and len(matched_product_companies) > 0:
            company_score -= 3
    
    # Skills scoring
    honeypot_skill_evidence = []
    skill_quality_score = 0
    matched_skill_names = []
    
    for skill in skills:
        skill_name = skill.get('name', '') or ''
        proficiency = (skill.get('proficiency', '') or '').lower()
        duration_months = skill.get('duration_months', 0) or 0
        
        matched_skill_names.append(skill_name)
        skill_lower = skill_name.lower()
        
        # Honeypot: expert with 0 months (only count, don't penalize yet)
        if proficiency == 'expert' and duration_months == 0:
            honeypot_skill_evidence.append(f'expert_0mo:{skill_name}')
        
        for keyword, points in {**RETRIEVAL_KEYWORDS, **EVAL_KEYWORDS,
                                **LLM_KEYWORDS, **PRODUCTION_KEYWORDS}.items():
            if keyword in skill_lower or skill_lower in keyword:
                prof_mult = {'beginner': 0.3, 'intermediate': 0.6,
                            'advanced': 0.9, 'expert': 1.0}.get(proficiency, 0.5)
                dur_mult = min(duration_months / 24, 1.0) if duration_months else 0.2
                skill_quality_score += points * prof_mult * dur_mult
                break
    
    text_eval = count_keyword_matches(full_text, EVAL_KEYWORDS)
    text_retrieval = count_keyword_matches(full_text, RETRIEVAL_KEYWORDS)
    text_llm = count_keyword_matches(full_text, LLM_KEYWORDS)
    text_production = count_keyword_matches(full_text, PRODUCTION_KEYWORDS)
    
    skills_total = (skill_quality_score + text_eval * 0.3 +
                    text_retrieval * 0.4 + text_llm * 0.2 + text_production * 0.2)
    
    # Career trajectory
    job_durations = [(job.get('duration_months', 0) or 0) for job in career]
    avg_dur = sum(job_durations) / len(job_durations) if job_durations else 0
    senior_titles = sum(
        1 for job in career
        if any(x in (job.get('title', '') or '').lower()
               for x in ['senior', 'lead', 'staff', 'principal'])
    )
    
    trajectory_score = 0
    if avg_dur > 0 and avg_dur < 18 and senior_titles >= 2:
        trajectory_score -= 8
    elif avg_dur > 36:
        trajectory_score += 4
    elif avg_dur > 24:
        trajectory_score += 2
    
    research_kw = ['research', 'lab', 'phd', 'academic']
    research_jobs = sum(
        1 for job in career
        if any(kw in (job.get('title', '') or '').lower() for kw in research_kw)
    )
    production_jobs = sum(
        1 for job in career
        if any(kw in (job.get('description', '') or '').lower()
               for kw in ['production', 'deployed', 'shipped', 'users'])
    )
    
    if research_jobs >= 2 and production_jobs == 0:
        trajectory_score -= 12
    elif research_jobs > 0 and production_jobs >= 2:
        trajectory_score += 3
    
    # Open source
    oss_text = count_keyword_matches(full_text, OSS_KEYWORDS)
    github_score_val = signals.get('github_activity_score', -1)
    github_score = 0
    if github_score_val is not None and github_score_val >= 0:
        if github_score_val >= 70: github_score = 8
        elif github_score_val >= 40: github_score = 5
        elif github_score_val >= 20: github_score = 2
    
    oss_score = oss_text * 0.5 + github_score
    
    # Redrob signals
    redrob_score = 0
    
    response_rate = signals.get('recruiter_response_rate', 0) or 0
    if response_rate >= 0.7: redrob_score += 6
    elif response_rate >= 0.5: redrob_score += 4
    elif response_rate >= 0.3: redrob_score += 2
    elif response_rate < 0.1: redrob_score -= 4
    
    last_active = signals.get('last_active_date')
    days_inactive = days_since_date(last_active)
    if days_inactive <= 7: redrob_score += 4
    elif days_inactive <= 30: redrob_score += 3
    elif days_inactive <= 90: pass
    elif days_inactive <= 180: redrob_score -= 4
    elif days_inactive <= 365: redrob_score -= 8
    else: redrob_score -= 12
    
    if signals.get('open_to_work_flag', False):
        redrob_score += 5
    
    notice = signals.get('notice_period_days', 90) or 90
    if notice <= 15: redrob_score += 5
    elif notice <= 30: redrob_score += 3
    elif notice <= 45: redrob_score += 1
    elif notice > 90: redrob_score -= 5
    
    completeness = signals.get('profile_completeness_score', 0) or 0
    redrob_score += (completeness / 100) * 3
    
    assessments = signals.get('skill_assessment_scores', {}) or {}
    if isinstance(assessments, dict):
        for score in assessments.values():
            if score and score >= 80: redrob_score += 1.0
            elif score and score >= 60: redrob_score += 0.5
            elif score and score >= 40: redrob_score += 0.2
    
    interview_rate = signals.get('interview_completion_rate', 0) or 0
    if interview_rate >= 0.9: redrob_score += 2
    elif interview_rate < 0.5: redrob_score -= 3
    
    offer_rate = signals.get('offer_acceptance_rate', -1)
    if offer_rate is not None and offer_rate >= 0.5: redrob_score += 2
    
    saved = signals.get('saved_by_recruiters_30d', 0) or 0
    if saved > 20: redrob_score += 3
    elif saved > 5: redrob_score += 2
    
    if signals.get('verified_email') and signals.get('verified_phone'):
        redrob_score += 1
    if signals.get('linkedin_connected'):
        redrob_score += 1
    if signals.get('willing_to_relocate'):
        redrob_score += 1
    
    # Salary
    salary = signals.get('expected_salary_range_inr_lpa', {}) or {}
    salary_min = salary.get('min', 0) if isinstance(salary, dict) else 0
    salary_score = 0
    if salary_min > 0:
        if salary_min > 100: salary_score -= 8
        elif salary_min > 70: salary_score -= 3
        elif 20 <= salary_min <= 60: salary_score += 3
        elif salary_min < 15: salary_score -= 2
    
    # Location
    location_score = 0
    for loc in PREFERRED_LOCATIONS:
        if loc in location:
            location_score = 3
            break
    if 'india' in country or not country:
        location_score += 2
    
    # Honeypot detection (LESS AGGRESSIVE - FIXED)
    honeypot_score = 0
    honeypot_flags = []
    
    # Flag 1: Only flag if MULTIPLE expert+0mo skills (real honeypots)
    if len(honeypot_skill_evidence) >= 3:
        honeypot_score += 4
        honeypot_flags.extend(honeypot_skill_evidence[:5])
    
    # Flag 2: Non-AI title with many AI keywords (the TRAP!)
    if title_score < 0:
        ai_kw = sum(1 for kw_set in [RETRIEVAL_KEYWORDS, EVAL_KEYWORDS]
                   for kw in kw_set if kw in full_text_lower)
        if ai_kw >= 8:  # Increased threshold
            honeypot_score += 8
            honeypot_flags.append('trap_title_many_ai_kw')
        elif ai_kw >= 5:
            honeypot_score += 5
            honeypot_flags.append('trap_title_some_ai_kw')
    
    # Flag 3: EXTREME case - many skills with no experience (FIXED threshold)
    if len(skills) > 50 and exp_years < 2:
        honeypot_score += 5
        honeypot_flags.append('too_many_skills_junior')
    
    # Flag 4: Very stale + unresponsive (FIXED - stricter)
    if days_inactive > 365 and response_rate < 0.1:
        honeypot_score += 3
        honeypot_flags.append('inactive_unresponsive')
    
    # Total score
    score = 0
    score += title_score * 3
    score += exp_score * 2
    score += company_score
    score += skills_total
    score += trajectory_score
    score += oss_score
    score += redrob_score * 1.2
    score += salary_score
    score += location_score
    score -= honeypot_score * 2.5
    
    return {
        'index': idx,
        'candidate_id': candidate_id,
        'name': name,
        'matched_title': title_match or 'unknown',
        'current_title': current_title,
        'current_company': current_company,
        'exp_years': exp_years,
        'exp_match': exp_match,
        'num_skills': len(skills),
        'matched_skills': matched_skill_names[:10],
        'matched_companies': matched_product_companies[:5],
        'location': location[:50],
        'response_rate': response_rate,
        'last_active_days': days_inactive,
        'notice_period': notice,
        'salary_min': salary_min,
        'title_score': title_score,
        'exp_score': exp_score,
        'company_score': company_score,
        'skills_score': skills_total,
        'trajectory_score': trajectory_score,
        'oss_score': oss_score,
        'redrob_score': redrob_score,
        'honeypot_score': honeypot_score,
        'honeypot_flags': ','.join(honeypot_flags),
        'is_consulting_only': consulting_jobs >= 3 and len(matched_product_companies) == 0,
        'total_score': score,
        'full_text': full_text[:3000],
    }

# Process all candidates
features_list = []
for i, cand in enumerate(candidates):
    feat = extract_features(cand, i)
    features_list.append(feat)
    if (i + 1) % 20000 == 0:
        print(f"  Processed {i+1}/{len(candidates)}...")

df = pd.DataFrame(features_list)
print(f"\n✅ Processed {len(df)} candidates in {time.time()-start_time:.1f}s")
print(f"   Strong AI/ML candidates (score>30): {(df['total_score']>30).sum()}")
print(f"   Honeypots flagged: {(df['honeypot_score']>0).sum()}")

# ============= SEMANTIC SIMILARITY =============
print("\n🤖 Computing semantic similarity...")

model = SentenceTransformer('all-MiniLM-L6-v2')

batch_size = 64
texts = [t if t.strip() else "no information" for t in df['full_text'].tolist()]

embeddings = []
for i in range(0, len(texts), batch_size):
    batch = texts[i:i+batch_size]
    emb = model.encode(batch, show_progress_bar=False, batch_size=32)
    embeddings.append(emb)
embeddings = np.vstack(embeddings).astype('float32')

job_embedding = model.encode([job_text], show_progress_bar=False)
semantic_sim = cosine_similarity(job_embedding, embeddings)[0]
semantic_sim = (semantic_sim + 1) / 2
df['semantic_score'] = semantic_sim

print(f"✅ Semantic similarity computed")

# ============= FINAL SCORING =============
print("\n🎯 Computing final scores...")

df['rule_norm'] = (df['total_score'] - df['total_score'].min()) / \
                  (df['total_score'].max() - df['total_score'].min() + 1e-6)

df['final_score'] = df['rule_norm'] * 0.75 + df['semantic_score'] * 0.25

# Honeypot penalty (LESS AGGRESSIVE - FIXED)
df.loc[df['honeypot_score'] >= 8, 'final_score'] *= 0.1
df.loc[(df['honeypot_score'] >= 4) & (df['honeypot_score'] < 8), 'final_score'] *= 0.4
df.loc[df['honeypot_score'] == 1, 'final_score'] *= 0.9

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

n_honeypots = (top_100['honeypot_score'] > 0).sum()
print(f"\n🪤 Honeypots in top 100: {n_honeypots}/100")

if n_honeypots > 10:
    print("⚠️  Refilling with non-honeypots...")
    clean_pool = df_sorted[df_sorted['honeypot_score'] == 0]
    top_100 = clean_pool.head(100).copy()
    top_100['rank'] = range(1, 101)
    print(f"   New honeypot count: {(top_100['honeypot_score']>0).sum()}")

# ============= REASONING =============
print("\n💭 Generating reasoning...")

def generate_reasoning(row, rank):
    """Generate specific, honest reasoning"""
    name = row['name']
    title = row['matched_title']
    current_title = row['current_title']
    exp = row['exp_years']
    exp_match = row['exp_match']
    companies = row['matched_companies'][:2]
    
    strengths = []
    if row['title_score'] >= 12: strengths.append("direct AI/ML title")
    if row['exp_score'] >= 8: strengths.append("in 5-9 yr range")
    if row['company_score'] >= 4: strengths.append("product-company bg")
    if row['oss_score'] >= 5: strengths.append("external validation")
    if row['skills_score'] >= 10: strengths.append("strong retrieval signal")
    if row['redrob_score'] >= 5: strengths.append("high engagement")
    
    concerns = []
    if row['honeypot_score'] > 0: concerns.append(f"flagged: {row['honeypot_flags']}")
    if row['is_consulting_only']: concerns.append("consulting background")
    if exp_match == 'too_junior': concerns.append("below exp band")
    if row['trajectory_score'] < -3: concerns.append("title-chasing pattern")
    if row['title_score'] < 0: concerns.append("title not in AI/ML")
    if row['last_active_days'] > 180: concerns.append("stale profile")
    if row['notice_period'] > 60: concerns.append(f"{row['notice_period']}-day notice")
    
    if rank <= 10:
        if strengths and not concerns:
            return f"{name} ({current_title}, {exp:.0f}y): {', '.join(strengths[:2])}. Strong JD alignment on retrieval/ranking with production depth."
        elif concerns:
            return f"{name} ({current_title}, {exp:.0f}y): {strengths[0] if strengths else 'AI bg'}, but {concerns[0]}."
        return f"{name} ({current_title}, {exp:.0f}y): Meets senior AI engineer bar."
    elif rank <= 30:
        if strengths and concerns:
            return f"{name} ({current_title}, {exp:.0f}y): {strengths[0]}; {concerns[0]}. Solid mid-tier."
        return f"{name} ({current_title}, {exp:.0f}y): {strengths[0] if strengths else 'Some AI experience'}."
    elif rank <= 70:
        if concerns:
            return f"{name} ({current_title}, {exp:.0f}y): {concerns[0]}; {strengths[0] if strengths else 'partial signal'}."
        return f"{name} ({current_title}, {exp:.0f}y): Mid-tier with mixed signals."
    else:
        if concerns:
            return f"{name} ({current_title}, {exp:.0f}y): {concerns[0]}; breadth fill at rank {rank}."
        return f"{name} ({current_title}, {exp:.0f}y): Below strong-match threshold."

top_100['reasoning'] = top_100.apply(lambda r: generate_reasoning(r, r['rank']), axis=1)

# ============= VALIDATE & SAVE =============
print("\n✔️ Validating...")

assert len(top_100) == 100
assert sorted(top_100['rank'].tolist()) == list(range(1, 101))
assert top_100['candidate_id'].nunique() == 100
assert top_100['candidate_id'].str.match(r'^CAND_\d{7}$').all()

scores = top_100.sort_values('rank')['final_score'].tolist()
for i in range(len(scores) - 1):
    assert scores[i] >= scores[i+1] - 1e-6, f"Non-monotonic at {i+1}"

n_honeypots = (top_100['honeypot_score'] > 0).sum()
assert n_honeypots <= 10, f"Too many honeypots: {n_honeypots}"

print("✅ All validations passed!")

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
print(f"🪤 Honeypots: {(top_100['honeypot_score']>0).sum()}/100")
print(f"{'='*60}")