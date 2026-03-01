# app.py
import streamlit as st
import pandas as pd
import numpy as np
import json
import math
import os

# ----- Utility: haversine distance (km) -----
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1 = math.radians(lat1); phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1); dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

# ----- Similarity -----
def cosine_sim(a, b):
    a = np.array(a); b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

# ----- Load providers with embeddings -----
@st.cache_data
def load_providers():
    # load providers_with_embeddings.json created earlier
    if os.path.exists("providers_with_embeddings.json"):
        df = pd.read_json("providers_with_embeddings.json", orient="records")
        # ensure embedding arrays are lists of floats
        df["embedding"] = df["embedding"].apply(lambda x: list(x))
        return df
    else:
        st.error("providers_with_embeddings.json not found. Run embedding script first.")
        return pd.DataFrame()

providers = load_providers()

st.set_page_config(page_title="LocalHero Smart Matcher", layout="centered")
st.title("LocalHero — Smart Matcher (Prototype)")

st.markdown("Enter a short description of your job and your location. This demo ranks providers by skill match, distance, rating and availability.")

with st.form("request_form"):
    user_text = st.text_input("Describe the job (e.g. 'kitchen sink leaking, urgent')", value="My sink is leaking, needs repair")
    lat = st.number_input("Your latitude", value=43.256, format="%.6f")
    lon = st.number_input("Your longitude", value=76.928, format="%.6f")
    urgency = st.selectbox("Urgency", ["low", "medium", "high"])
    submitted = st.form_submit_button("Find providers")

if submitted:
    if providers.empty:
        st.stop()

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    user_emb = model.encode(user_text).tolist()

    # scoring: combine cosine similarity, distance penalty, rating boost, availability
    results = []
    for _, row in providers.iterrows():
        skill_sim = float(cosine_sim(user_emb, row["embedding"]))
        dist_km = haversine(lat, lon, float(row["latitude"]), float(row["longitude"]))
        # distance score: 1 at 0 km, decays to 0 at 50km
        dist_score = max(0, 1 - dist_km / 50.0)
        rating_score = float(row["rating"]) / 5.0
        availability_score = 1.0 if str(row["available"]).lower() in ["yes","true","y"] else 0.0
        # urgency multiplier: if high urgency, prioritize distance and availability
        urgency_multiplier = {"low": 1.0, "medium": 1.05, "high": 1.2}[urgency]
        # composite score (simple weighted sum)
        composite = (0.5 * skill_sim) + (0.2 * dist_score) + (0.2 * rating_score) + (0.1 * availability_score)
        composite *= urgency_multiplier
        results.append({
            "provider_id": row["provider_id"],
            "name": row["name"],
            "skills": row["skills"],
            "distance_km": round(dist_km,2),
            "rating": row["rating"],
            "price_per_hour": row["price_per_hour"],
            "available": row["available"],
            "skill_sim": round(skill_sim,3),
            "composite": composite
        })

    df_res = pd.DataFrame(results).sort_values("composite", ascending=False).reset_index(drop=True)
    st.subheader("Top recommendations")
    for i, r in df_res.head(3).iterrows():
        st.markdown(f"**{i+1}. {r['name']}** — {r['skills']}")
        st.markdown(f"""
                - **Distance:** {r['distance_km']} km  
                - **Rating:** {r['rating']} ⭐  
                - **Price/hour:** ${r['price_per_hour']}  
                - **Availability:** {r['available']}  
                - **Skill similarity:** {r['skill_sim']}  
                - **Final score:** {round(r['composite'],3)}
                """)
        st.write("Why ranked: skill similarity weighted highest; distance & rating adjust final score.")
    st.write("---")
    st.write("Full ranking (top 10):")
    st.dataframe(df_res.head(10))