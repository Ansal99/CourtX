"""
CourtX — Court Case Outcome Predictor
Run: python -m streamlit run streamlit_app.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import plotly.graph_objects as go

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

CATEGORICAL = ["state", "case_type", "court_level",
               "evidence_strength", "opposite_lawyer_experience", "case_complexity"]
NUMERICAL   = ["case_duration_years", "has_documents", "num_witnesses",
               "legal_aid", "settlement_attempted", "bench_size", "num_cited_cases"]
FEATURES    = CATEGORICAL + NUMERICAL

# ── States available in the dataset (no "All India") ──────────────────────────
VALID_STATES = [
    "Andhra Pradesh", "Assam", "Bihar", "Chandigarh", "Chhattisgarh",
    "DNH at Silvasa", "Delhi", "Diu and Daman", "Goa", "Gujarat",
    "Haryana", "Himachal Pradesh", "Jammu and Kashmir", "Jharkhand",
    "Karnataka", "Kerala", "Ladakh", "Madhya Pradesh", "Maharashtra",
    "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Orissa", "Puducherry",
    "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal"
]

# ── Your role in the case (with plain-language explanations) ──────────────────
ROLES = {
    "Criminal": [
        "Accused (You are the person who has been charged with the crime)",
        "Victim / Complainant (You are the person who filed the complaint against someone)",
    ],
    "Civil": [
        "Plaintiff (You are the person who started the case / is suing someone)",
        "Defendant (You are the person who has been sued / is defending the case)",
    ],
    "Consumer": [
        "Consumer / Complainant (You bought a product or service and faced a problem)",
        "Company / Seller (You are the business or seller being complained against)",
    ],
    "Family": [
        "Petitioner (You are the one who filed the case — divorce, custody, etc.)",
        "Respondent (You are the one who received the case notice)",
    ],
    "Labour": [
        "Employee (You are the worker who has filed the complaint against the employer)",
        "Employer (You are the company or employer defending against the employee's complaint)",
    ],
    "Motor Accident": [
        "Victim / Claimant (You were injured or suffered loss in the accident)",
        "Driver / Insurance Company (You are the driver or insurance company being claimed against)",
    ],
    "Property": [
        "Plaintiff (You are claiming ownership or rights over the property)",
        "Defendant (You are defending your ownership or possession of the property)",
    ],
    "Cheque Bounce": [
        "Payee (Someone gave you a cheque that bounced — money is owed to you)",
        "Drawer (You issued the cheque that has bounced)",
    ],
    "Tax": [
        "Taxpayer (You are the individual or business challenging the tax demand)",
        "Tax Department (You represent the government tax authority)",
    ],
}

# ── Document checklist per case type and role ─────────────────────────────────
DOC_CHECKLIST = {
    "Criminal": {
        "Accused (You are the person who has been charged with the crime)": {
            "your": [
                "Alibi proof (ticket / bill / hotel receipt showing you were elsewhere)",
                "Witness affidavit supporting your version",
                "Bail papers",
                "CCTV footage that clears you",
                "Medical report (your injury, if relevant)",
            ],
            "opp": [
                "FIR copy (the police complaint filed against you)",
                "Medical report of the victim's injury",
                "Forensic / DNA report",
                "Witness statements against you",
                "Panchnama / Scene inspection report",
            ],
        },
        "Victim / Complainant (You are the person who filed the complaint against someone)": {
            "your": [
                "FIR copy (the police complaint you filed)",
                "Medical report of your injury",
                "Witness statements supporting your version",
                "CCTV footage showing the incident",
                "Forensic / DNA report",
                "Panchnama / Scene inspection report",
            ],
            "opp": [
                "Alibi proof of the accused",
                "Bail papers of the accused",
                "Character certificate of the accused",
            ],
        },
    },
    "Civil": {
        "Plaintiff (You are the person who started the case / is suing someone)": {
            "your": [
                "Original agreement or contract",
                "Correspondence (letters / emails) as evidence",
                "Payment receipts",
                "Property papers (if relevant)",
                "Witness affidavits supporting your claim",
            ],
            "opp": [
                "Counter agreement claimed by the opposite party",
                "Proof of payment claimed by the opposite party",
                "Witness statements from the opposite side",
            ],
        },
        "Defendant (You are the person who has been sued / is defending the case)": {
            "your": [
                "Counter agreement supporting your position",
                "Proof of payment you have made",
                "Witness affidavits in your favor",
            ],
            "opp": [
                "Original agreement or contract filed by the opposite party",
                "Correspondence submitted by the opposite party",
                "Payment receipts submitted by the opposite party",
            ],
        },
    },
    "Consumer": {
        "Consumer / Complainant (You bought a product or service and faced a problem)": {
            "your": [
                "Purchase bill or receipt",
                "Warranty card",
                "Copy of complaint sent to the company",
                "Photos or videos of the defective product",
                "Medical bills (if the product caused injury)",
            ],
            "opp": [
                "Company's service records",
                "Warranty terms document",
                "Denial letter from the company",
            ],
        },
        "Company / Seller (You are the business or seller being complained against)": {
            "your": [
                "Service records showing the issue was handled",
                "Warranty terms document",
                "Denial or response letter sent to the consumer",
            ],
            "opp": [
                "Purchase bill or receipt",
                "Warranty card",
                "Complaint proof submitted by the consumer",
            ],
        },
    },
    "Family": {
        "Petitioner (You are the one who filed the case — divorce, custody, etc.)": {
            "your": [
                "Marriage certificate",
                "Birth certificates of children (if relevant)",
                "Income proof",
                "Bank statements",
                "Witness affidavits supporting your version",
            ],
            "opp": [
                "Opposite party's income proof",
                "Property documents of the opposite party",
                "Character evidence raised against you",
            ],
        },
        "Respondent (You are the one who received the case notice)": {
            "your": [
                "Your income proof",
                "Your property documents",
                "Character certificates in your favor",
            ],
            "opp": [
                "Marriage certificate submitted by the opposite party",
                "Birth certificates submitted by the opposite party",
                "Bank statements submitted by the opposite party",
            ],
        },
    },
    "Labour": {
        "Employee (You are the worker who has filed the complaint against the employer)": {
            "your": [
                "Appointment letter from the company",
                "Salary slips",
                "Termination letter",
                "Service record",
                "Witness statements from colleagues",
            ],
            "opp": [
                "Show-cause notice issued by the employer",
                "Performance reports filed by the employer",
                "Company policy document",
            ],
        },
        "Employer (You are the company or employer defending against the employee's complaint)": {
            "your": [
                "Show-cause notice you issued to the employee",
                "Performance reports",
                "Company policy document",
                "Attendance records",
            ],
            "opp": [
                "Appointment letter claimed by the employee",
                "Salary slips submitted by the employee",
                "Witness statements from colleagues",
            ],
        },
    },
    "Motor Accident": {
        "Victim / Claimant (You were injured or suffered loss in the accident)": {
            "your": [
                "FIR copy",
                "Medical bills and treatment reports",
                "Insurance policy of the vehicle",
                "RC book (Registration Certificate) of the vehicle",
                "Disability certificate (if applicable)",
                "Witness statements",
            ],
            "opp": [
                "Driver's valid license",
                "Vehicle fitness certificate",
                "Insurance company's denial letter",
            ],
        },
        "Driver / Insurance Company (You are the driver or insurance company being claimed against)": {
            "your": [
                "Valid driver's license",
                "Vehicle fitness certificate",
                "Valid insurance policy",
                "Accident reconstruction report",
            ],
            "opp": [
                "FIR copy filed by the victim",
                "Medical bills of the victim",
                "Witness statements from the victim's side",
            ],
        },
    },
    "Property": {
        "Plaintiff (You are claiming ownership or rights over the property)": {
            "your": [
                "Sale deed or registry document",
                "Mutation records (change of ownership records)",
                "Property tax receipts",
                "Survey map of the property",
                "Witness affidavits",
            ],
            "opp": [
                "Sale deed claimed by the opposite party",
                "Encumbrance certificate (property loan or lien history)",
                "Possession proof of the opposite party",
            ],
        },
        "Defendant (You are defending your ownership or possession of the property)": {
            "your": [
                "Possession proof",
                "Encumbrance certificate",
                "Counter sale deed (if any)",
            ],
            "opp": [
                "Sale deed submitted by the opposite party",
                "Mutation records submitted by the opposite party",
                "Property tax receipts submitted by the opposite party",
            ],
        },
    },
    "Cheque Bounce": {
        "Payee (Someone gave you a cheque that bounced — money is owed to you)": {
            "your": [
                "Original bounced cheque",
                "Bank return memo (the bank's rejection slip)",
                "Copy of legal notice sent to the drawer",
                "Proof of delivery of the legal notice",
                "Loan or transaction agreement showing the debt",
            ],
            "opp": [
                "Drawer's reply to your legal notice",
                "Proof of payment claimed by the drawer",
                "Bank account closure proof claimed by the drawer",
            ],
        },
        "Drawer (You issued the cheque that has bounced)": {
            "your": [
                "Proof of payment already made",
                "Bank account closure proof (if applicable)",
                "Your reply to the legal notice",
                "Agreement showing you had no outstanding liability",
            ],
            "opp": [
                "Original bounced cheque",
                "Bank return memo",
                "Legal notice sent to you",
            ],
        },
    },
    "Tax": {
        "Taxpayer (You are the individual or business challenging the tax demand)": {
            "your": [
                "Income Tax Return (ITR) copies",
                "CA certificate or chartered accountant report",
                "Bank statements",
                "Previous assessment orders",
                "Tax payment challans",
            ],
            "opp": [
                "Tax department's assessment order",
                "Notice of demand issued to you",
                "Audit report (if any)",
            ],
        },
        "Tax Department (You represent the government tax authority)": {
            "your": [
                "Assessment order issued",
                "Audit report",
                "Notice of demand issued",
            ],
            "opp": [
                "ITR copies submitted by the taxpayer",
                "CA certificate submitted by the taxpayer",
                "Bank statements submitted by the taxpayer",
            ],
        },
    },
}

# ── Load models (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    xgb       = joblib.load(os.path.join(MODEL_DIR, "xgb_model.pkl"))
    rf        = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
    explainer = joblib.load(os.path.join(MODEL_DIR, "shap_explainer.pkl"))
    encoders  = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    with open(os.path.join(MODEL_DIR, "label_map.json")) as f:
        label_map = json.load(f)
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    with open(os.path.join(MODEL_DIR, "feature_importance.json")) as f:
        importance = json.load(f)
    return xgb, rf, explainer, encoders, label_map, metrics, importance

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="CourtX", page_icon="⚖️", layout="wide")

# Header
st.title("⚖️ CourtX — Court Case Outcome Predictor")
st.caption("AI-powered prediction based on 72,000+ real Indian court cases")

try:
    xgb, rf, explainer, encoders, label_map, metrics, importance = load_models()
except Exception as e:
    st.error(f"Model files not found. Please run `python train_model.py` first.\n\nError: {e}")
    st.stop()

tab1, tab2, tab3 = st.tabs(["🔮 Predict Outcome", "📊 Model Performance", "📈 Feature Importance"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab1:

    st.subheader("Step 1 — Basic Case Details")
    st.caption("Fill in the details about your case below.")

    col1, col2, col3 = st.columns(3)

    with col1:
        state = st.selectbox(
            "State",
            VALID_STATES,
            help="Select the Indian state where your case is filed."
        )
        case_type = st.selectbox(
            "Case Type",
            list(ROLES.keys()),
            help="Select the category that best describes your case."
        )
        court_level = st.selectbox(
            "Court Level",
            ["District Court", "High Court", "Supreme Court"],
            help="Select the level of court where your case is being heard."
        )
        complexity = st.selectbox(
            "Case Complexity",
            ["Low", "Medium", "High"],
            help="How complex is your case? Low = straightforward, High = involves multiple legal issues."
        )

    with col2:
        role_options = ROLES.get(case_type, ["Plaintiff", "Defendant"])
        role = st.selectbox(
            "Your Role in This Case",
            role_options,
            help="Select the side you are on in this case."
        )
        opp_lawyer = st.selectbox(
            "Opposite Party's Lawyer Experience",
            ["Junior", "Mid-level", "Senior", "Expert"],
            help="Junior = less than 5 years, Mid-level = 5–10 years, Senior = 10–20 years, Expert = 20+ years or highly reputed."
        )
        legal_aid = st.selectbox(
            "Do You Have Legal Aid?",
            ["Yes", "No"],
            help="Legal aid means you have access to a lawyer, government legal help, or legal support."
        )
        settlement = st.selectbox(
            "Has a Settlement Been Attempted?",
            ["Yes", "No"],
            help="Has either party tried to resolve this case outside of court?"
        )

    with col3:
        duration = st.slider(
            "Case Duration (Years)",
            0, 30, 3,
            help="How many years has this case been running so far?"
        )
        witnesses = st.slider(
            "Number of Witnesses",
            0, 20, 2,
            help="Total number of witnesses who can testify in your case."
        )
        bench_size = st.slider(
            "Number of Judges (Bench Size)",
            1, 5, 1,
            help="How many judges are hearing this case? Most district cases have 1 judge."
        )
        cited_cases = st.slider(
            "Number of Cited Cases (Precedents)",
            0, 20, 3,
            help="How many previous court judgments are being referenced in your case?"
        )

    # ── Step 2: Document Checklist ─────────────────────────────────────────────
    st.divider()
    st.subheader("Step 2 — Documents Checklist")
    st.caption("Check all the documents that are available. This helps calculate your evidence strength.")

    doc_data  = DOC_CHECKLIST.get(case_type, {}).get(role, {"your": [], "opp": []})
    your_docs = doc_data.get("your", [])
    opp_docs  = doc_data.get("opp",  [])

    opp_role = role_options[1] if role == role_options[0] else role_options[0]

    dcol1, dcol2 = st.columns(2)
    your_checked = []
    opp_checked  = []

    with dcol1:
        st.markdown(f"**Your Documents** — *{role.split('(')[0].strip()}*")
        for doc in your_docs:
            if st.checkbox(doc, key=f"your_{doc}"):
                your_checked.append(doc)

    with dcol2:
        st.markdown(f"**Opposite Party's Documents** — *{opp_role.split('(')[0].strip()}*")
        for doc in opp_docs:
            if st.checkbox(doc, key=f"opp_{doc}"):
                opp_checked.append(doc)

    your_doc_score = len(your_checked) / len(your_docs) if your_docs else 0.0
    opp_doc_score  = len(opp_checked)  / len(opp_docs)  if opp_docs  else 0.0
    has_documents  = 1.0 if your_doc_score > 0 else 0.0

    sc1, sc2 = st.columns(2)
    sc1.progress(your_doc_score, text=f"Your document strength: {your_doc_score*100:.0f}%")
    sc2.progress(opp_doc_score,  text=f"Opposite party's document strength: {opp_doc_score*100:.0f}%")

    # ── Step 3: Additional Evidence ────────────────────────────────────────────
    st.divider()
    st.subheader("Step 3 — Additional Evidence")
    st.caption("Evidence beyond documents — such as CCTV footage, expert witnesses, digital records, etc.")

    ecol1, ecol2 = st.columns(2)
    with ecol1:
        extra_evidence = st.selectbox(
            "Your Additional Evidence",
            ["None", "Weak", "Medium", "Strong"],
            help="None = no additional evidence. Weak = little supporting proof. Medium = some solid proof. Strong = clear, hard-to-dispute evidence."
        )
    with ecol2:
        opp_extra = st.selectbox(
            "Opposite Party's Additional Evidence",
            ["None", "Weak", "Medium", "Strong"],
            help="Estimate how strong the opposite party's additional evidence is."
        )

    extra_map  = {"None": 0, "Weak": 0.3, "Medium": 0.6, "Strong": 1.0}
    final_your = (your_doc_score * 2) + extra_map[extra_evidence]
    final_opp  = (opp_doc_score  * 2) + extra_map[opp_extra]
    net_score  = final_your - final_opp

    if net_score >= 1.0:
        effective_evidence = "Strong"
    elif net_score >= 0:
        effective_evidence = "Medium"
    else:
        effective_evidence = "Weak"

    st.info(
        f"**Calculated Evidence Strength: `{effective_evidence}`** — "
        f"Your score: `{final_your:.2f}` vs Opposite party's score: `{final_opp:.2f}`"
    )

    st.divider()

    # ── Predict Button ─────────────────────────────────────────────────────────
    if st.button("Predict Win Probability", type="primary", use_container_width=True):

        # Encode categorical inputs using trained encoders
        row = {}
        for col, val in {
            "state":                      state,
            "case_type":                  case_type,
            "court_level":                court_level,
            "evidence_strength":          effective_evidence,
            "opposite_lawyer_experience": opp_lawyer,
            "case_complexity":            complexity,
        }.items():
            row[col] = encoders[col].transform([val])[0]

        row["case_duration_years"]  = float(duration)
        row["has_documents"]        = has_documents
        row["num_witnesses"]        = float(witnesses)
        row["legal_aid"]            = 1.0 if legal_aid  == "Yes" else 0.0
        row["settlement_attempted"] = 1.0 if settlement == "Yes" else 0.0
        row["bench_size"]           = float(bench_size)
        row["num_cited_cases"]      = float(cited_cases)

        X_input  = pd.DataFrame([row])[FEATURES]
        xgb_prob = float(xgb.predict_proba(X_input)[0][1])
        rf_prob  = float(rf.predict_proba(X_input)[0][1])
        win_prob = round(0.70 * xgb_prob + 0.30 * rf_prob, 4)
        win_pct  = win_prob * 100

        if win_prob >= 0.70:
            verdict, color = "Strong Case",   "green"
        elif win_prob >= 0.50:
            verdict, color = "Moderate Case", "orange"
        else:
            verdict, color = "Weak Case",     "red"

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(win_pct, 1),
            title={"text": "Win Probability (%)"},
            delta={"reference": 50},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": color},
                "steps": [
                    {"range": [0,  50], "color": "#ffcccc"},
                    {"range": [50, 70], "color": "#fff3cc"},
                    {"range": [70, 100], "color": "#ccffcc"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 4},
                    "thickness": 0.75,
                    "value": win_pct,
                },
            },
        ))
        fig.update_layout(height=300, margin=dict(t=40, b=0))

        r1, r2 = st.columns([2, 1])
        with r1:
            st.plotly_chart(fig, use_container_width=True)
        with r2:
            st.metric("Win Probability", f"{win_pct:.1f}%")
            st.metric("Verdict",         verdict)
            st.metric("XGBoost Model",   f"{xgb_prob*100:.1f}%")
            st.metric("Random Forest",   f"{rf_prob*100:.1f}%")

        # Document summary
        if your_checked or opp_checked:
            st.subheader("Document Summary")
            ds1, ds2 = st.columns(2)
            with ds1:
                st.success(f"**Your documents ({len(your_checked)} / {len(your_docs)} available):**")
                for d in your_checked:
                    st.write(f"✅ {d}")
            with ds2:
                st.error(f"**Opposite party's documents ({len(opp_checked)} / {len(opp_docs)} available):**")
                for d in opp_checked:
                    st.write(f"❌ {d}")

        # SHAP explanation chart
        shap_vals   = explainer.shap_values(X_input)[0]
        shap_dict   = {f: round(float(v), 4) for f, v in zip(FEATURES, shap_vals)}
        sorted_shap = sorted(shap_dict.items(), key=lambda x: x[1], reverse=True)

        readable_labels = {
            "state":                      "State",
            "case_type":                  "Case Type",
            "court_level":                "Court Level",
            "evidence_strength":          "Evidence Strength",
            "opposite_lawyer_experience": "Opposite Lawyer Experience",
            "case_complexity":            "Case Complexity",
            "case_duration_years":        "Case Duration (Years)",
            "has_documents":              "Has Documents",
            "num_witnesses":              "Number of Witnesses",
            "legal_aid":                  "Legal Aid Available",
            "settlement_attempted":       "Settlement Attempted",
            "bench_size":                 "Number of Judges",
            "num_cited_cases":            "Cited Cases (Precedents)",
        }

        fig2 = go.Figure(go.Bar(
            x=[v for _, v in sorted_shap],
            y=[readable_labels.get(f, f) for f, _ in sorted_shap],
            orientation="h",
            marker_color=["#2ecc71" if v > 0 else "#e74c3c" for _, v in sorted_shap],
        ))
        fig2.update_layout(
            title="Why this prediction? (Green = helps your case, Red = hurts your case)",
            height=420,
            margin=dict(t=50, b=20),
            xaxis_title="Impact on prediction",
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Key Factors Summary")
        pos = [(f, v) for f, v in sorted_shap if v > 0][:3]
        neg = [(f, v) for f, v in sorted_shap if v < 0][:3]
        c1, c2 = st.columns(2)
        with c1:
            st.success("**Factors working in your favor:**")
            for f, v in pos:
                st.write(f"✅ {readable_labels.get(f, f)} → +{v:.3f}")
        with c2:
            st.error("**Factors working against you:**")
            for f, v in neg:
                st.write(f"❌ {readable_labels.get(f, f)} → {v:.3f}")

        st.warning(
            "**Disclaimer:** CourtX provides predictions based on historical patterns from "
            "real Indian court data. This is not legal advice. The prediction does not "
            "guarantee any outcome. Please consult a qualified lawyer before making any "
            "legal decision."
        )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Model Evaluation Metrics")
    st.caption("Trained on 80% of the dataset (58,283 cases) | Tested on 20% (14,571 cases)")

    for m in metrics:
        st.markdown(f"### {m['model']}")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy",  f"{m['accuracy']*100:.1f}%")
        c2.metric("Precision", f"{m['precision']*100:.1f}%")
        c3.metric("Recall",    f"{m['recall']*100:.1f}%")
        c4.metric("F1 Score",  f"{m['f1']*100:.1f}%")
        c5.metric("ROC-AUC",   f"{m['roc_auc']:.3f}")
        st.divider()

    fig3 = go.Figure(go.Bar(
        x=[m["model"] for m in metrics],
        y=[m["roc_auc"] for m in metrics],
        marker_color=["#3498db", "#e67e22"],
        text=[f"{m['roc_auc']:.3f}" for m in metrics],
        textposition="outside",
    ))
    fig3.update_layout(
        title="ROC-AUC Score Comparison",
        yaxis=dict(range=[0.5, 1.0]),
        height=350,
    )
    st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Feature Importance (SHAP-based)")
    st.caption(
        "Computed on 2,000 test samples. Shows which factors have the most influence "
        "on the model's predictions overall."
    )

    readable_labels = {
        "state":                      "State",
        "case_type":                  "Case Type",
        "court_level":                "Court Level",
        "evidence_strength":          "Evidence Strength",
        "opposite_lawyer_experience": "Opposite Lawyer Experience",
        "case_complexity":            "Case Complexity",
        "case_duration_years":        "Case Duration (Years)",
        "has_documents":              "Has Documents",
        "num_witnesses":              "Number of Witnesses",
        "legal_aid":                  "Legal Aid Available",
        "settlement_attempted":       "Settlement Attempted",
        "bench_size":                 "Number of Judges",
        "num_cited_cases":            "Cited Cases (Precedents)",
    }

    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    feat_names = [readable_labels.get(x[0], x[0]) for x in sorted_imp]
    feat_vals  = [round(x[1], 4) for x in sorted_imp]

    fig4 = go.Figure(go.Bar(
        x=feat_vals,
        y=feat_names,
        orientation="h",
        marker_color="#3498db",
        text=feat_vals,
        textposition="outside",
    ))
    fig4.update_layout(
        title="Global Feature Importance — Mean Absolute SHAP Value",
        height=500,
        margin=dict(t=50, b=20, l=220),
        xaxis_title="Mean |SHAP Value|",
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.dataframe(
        pd.DataFrame({"Feature": feat_names, "Importance Score": feat_vals}),
        use_container_width=True,
        hide_index=True,
    )