
import os
import streamlit as st
import numpy as np
import pandas as pd
import faiss
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer
from openai import OpenAI


# ==========================================
# AI-Powered SME Lead Qualification System
# ==========================================

class LeadScoringModel:
    def __init__(self):
        self.model = RandomForestClassifier()
        self.encoders = {}

    def train(self):
        data = {
            "budget": [5000, 20000, 15000, 3000, 50000, 8000, 25000, 12000],
            "company_size": ["small", "medium", "medium", "small", "large", "small", "large", "medium"],
            "urgency": ["low", "high", "medium", "low", "high", "medium", "high", "medium"],
            "label": ["Cold", "Hot", "Warm", "Cold", "Hot", "Warm", "Hot", "Warm"]
        }

        df = pd.DataFrame(data)

        for col in ["company_size", "urgency"]:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.encoders[col] = le

        X = df.drop("label", axis=1)
        y = df["label"]

        self.model.fit(X, y)

    def predict(self, budget, company_size, urgency):
        company_size = self.encoders["company_size"].transform([company_size])[0]
        urgency = self.encoders["urgency"].transform([urgency])[0]
        input_data = np.array([[budget, company_size, urgency]])
        return self.model.predict(input_data)[0]


class RAGEngine:
    def __init__(self):
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.documents = [
            "We offer three pricing plans: Basic, Pro, and Enterprise.",
            "The Pro plan includes CRM automation and AI analytics.",
            "Enterprise includes custom integrations and priority support.",
            "Our AI solution helps SMEs improve conversion rates.",
            "We provide 24/7 customer support."
        ]

        embeddings = self.embedding_model.encode(self.documents)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(embeddings))

        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def query(self, question):
        query_embedding = self.embedding_model.encode([question])
        distances, indices = self.index.search(np.array(query_embedding), k=2)

        context = ""
        for idx in indices[0]:
            context += self.documents[idx] + "\n"

        prompt = f"""
You are an AI Sales Assistant.
Use the context below to answer professionally.

Context:
{context}

Question:
{question}
"""

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        return response.choices[0].message.content


class SalesAgent:
    def decide_action(self, lead_category):
        if lead_category == "Hot":
            return "🔥 Schedule immediate sales call and send pricing details."
        elif lead_category == "Warm":
            return "📩 Send product brochure and schedule demo."
        else:
            return "📧 Add to nurturing email campaign."


# =============================
# Streamlit UI
# =============================

st.set_page_config(page_title="AI SME Sales Assistant", layout="centered")

st.title("🚀 AI-Powered SME Lead Qualification & Sales Assistant")

st.sidebar.header("Lead Information")

budget = st.sidebar.number_input("Budget", min_value=1000, max_value=100000, value=20000)
company_size = st.sidebar.selectbox("Company Size", ["small", "medium", "large"])
urgency = st.sidebar.selectbox("Urgency", ["low", "medium", "high"])

if st.sidebar.button("Analyze Lead"):

    lead_model = LeadScoringModel()
    lead_model.train()

    lead_category = lead_model.predict(budget, company_size, urgency)

    st.subheader("📊 Lead Category")
    st.success(lead_category)

    agent = SalesAgent()
    action = agent.decide_action(lead_category)

    st.subheader("🎯 Recommended Sales Action")
    st.info(action)

st.divider()

st.subheader("🤖 Ask AI Sales Assistant")

question = st.text_input("Ask about pricing, features, support...")

if st.button("Get AI Response"):
    rag = RAGEngine()
    response = rag.query(question)
    st.write(response)
