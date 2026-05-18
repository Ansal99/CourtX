"""
Nyaya Sahayak — Streamlit Dashboard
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

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

CATEGORICAL = ["state", "case_type", "court_level",
               "evidence_strength", "opposite_lawyer_experience", "case_complexity"]
NUMERICAL   = ["case_duration_years", "has_documents", "num_witnesses",
               "legal_aid", "settlement_attempted", "bench_size", "num_cited_cases"]
FEATURES    = CATEGORICAL + NUMERICAL

# ── Role options per case type ────────────────────────────────────────────────
ROLES = {
    "Criminal":       ["Accused", "Victim / Complainant"],
    "Civil":          ["Plaintiff", "Defendant"],
    "Consumer":       ["Consumer / Complainant", "Company / Seller"],
    "Family":         ["Petitioner", "Respondent"],
    "Labour":         ["Employee", "Employer"],
    "Motor Accident": ["Victim / Claimant", "Driver / Insurance Company"],
    "Property":       ["Plaintiff", "Defendant"],
    "Cheque Bounce":  ["Payee (money owed to you)", "Drawer (you issued cheque)"],
    "Tax":            ["Taxpayer", "Tax Department"],
}

# ── Document checklist per case_type + role ───────────────────────────────────
DOC_CHECKLIST = {
    "Criminal": {
        "Accused": {
            "your": ["Alibi proof (ticket/bill/hotel receipt)",
                     "Witness affidavit (in your favor)",
                     "Bail papers",
                     "CCTV footage (clears you)",
                     "Medical report (your injury)"],
            "opp":  ["FIR copy",
                     "Medical report (victim injury)",
                     "Forensic / DNA report",
                     "Witness statements (against you)",
                     "Panchnama / Scene report"],
        },
        "Victim / Complainant": {
            "your": ["FIR copy", "Medical report", "Witness statements",
                     "CCTV footage", "Forensic / DNA report", "Panchnama"],
            "opp":  ["Alibi proof of accused", "Bail papers",
                     "Character certificate of accused"],
        },
    },
    "Civil": {
        "Plaintiff": {
            "your": ["Original agreement / contract", "Correspondence (letters/emails)",
                     "Payment receipts", "Property papers", "Witness affidavits"],
            "opp":  ["Counter agreement", "Payment proof (claimed by opponent)",
                     "Witness statements (opponent side)"],
        },
        "Defendant": {
            "your": ["Counter agreement", "Payment proof", "Witness affidavits"],
            "opp":  ["Original agreement / contract", "Correspondence", "Payment receipts"],
        },
    },
    "Consumer": {
        "Consumer / Complainant": {
            "your": ["Purchase bill / receipt", "Warranty card",
                     "Complaint copy (sent to company)",
                     "Photos/videos of defective product",
                     "Medical bills (if injury caused)"],
            "opp":  ["Company's service records", "Warranty terms document",
                     "Denial letter from company"],
        },
        "Company / Seller": {
            "your": ["Service records", "Warranty terms", "Denial / response letter"],
            "opp":  ["Purchase bill", "Warranty card", "Complaint proof"],
        },
    },
    "Family": {
        "Petitioner": {
            "your": ["Marriage certificate", "Birth certificates (children)",
                     "Income proof", "Bank statements", "Witness affidavits"],
            "opp":  ["Opponent's income proof", "Property documents (opponent)",
                     "Character evidence against you"],
        },
        "Respondent": {
            "your": ["Income proof", "Property documents", "Character certificates"],
            "opp":  ["Marriage certificate", "Birth certificates", "Bank statements"],
        },
    },
    "Labour": {
        "Employee": {
            "your": ["Appointment letter", "Salary slips", "Termination letter",
                     "Service record", "Witness statements (colleagues)"],
            "opp":  ["Employer's show-cause notice", "Performance reports",
                     "Company policy document"],
        },
        "Employer": {
            "your": ["Show-cause notice issued", "Performance reports",
                     "Company policy document", "Attendance records"],
            "opp":  ["Appointment letter", "Salary slips", "Witness statements"],
        },
    },
    "Motor Accident": {
        "Victim / Claimant": {
            "your": ["FIR copy", "Medical bills and reports", "Insurance policy",
                     "RC book of vehicle", "Disability certificate (if any)",
                     "Witness statements"],
            "opp":  ["Driver's license", "Vehicle fitness certificate",
                     "Insurance company's denial letter"],
        },
        "Driver / Insurance Company": {
            "your": ["Valid driver's license", "Vehicle fitness certificate",
                     "Insurance policy (valid)", "Accident reconstruction report"],
            "opp":  ["FIR copy", "Medical bills", "Witness statements (victim side)"],
        },
    },
    "Property": {
        "Plaintiff": {
            "your": ["Sale deed / Registry", "Mutation records", "Property tax receipts",
                     "Survey map", "Witness affidavits"],
            "opp":  ["Opponent's sale deed", "Encumbrance certificate",
                     "Possession proof of opponent"],
        },
        "Defendant": {
            "your": ["Possession proof", "Encumbrance certificate",
                     "Counter sale deed (if any)"],
            "opp":  ["Sale deed", "Mutation records", "Tax receipts"],
        },
    },
    "Cheque Bounce": {
        "Payee (money owed to you)": {
            "your": ["Original bounced cheque", "Bank return memo",
                     "Legal notice copy (sent to drawer)",
                     "Proof of delivery of notice",
                     "Loan / transaction agreement"],
            "opp":  ["Drawer's reply to notice", "Proof of payment (if claimed paid)",
                     "Bank account closure proof (if claimed)"],
        },
        "Drawer (you issued cheque)": {
            "your": ["Proof of payment made", "Bank account closure proof",
                     "Reply to legal notice",
                     "Agreement showing no liability"],
            "opp":  ["Original bounced cheque", "Bank return memo", "Legal notice"],
        },
    },
    "Tax": {
        "Taxpayer": {
            "your": ["ITR copies", "CA certificate", "Bank statements",
                     "Assessment orders (previous)", "Payment challans"],
            "opp":  ["Tax department's assessment order", "Notice of demand",
                     "Audit report (if any)"],
        },
        "Tax Department": {
            "your": ["Assessment order", "Audit report", "Notice of demand"],
            "opp":  ["ITR copies", "CA certificate", "Bank statements"],
        },
    },
}

# ── Load models (cached) ──────────────────────────────────────────────────────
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

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Nyaya Sahayak", page_icon="⚖️", layout="wide")
st.title("⚖️ Nyaya Sahayak — Court Case Outcome Predictor")
st.caption("AI-powered prediction based on 72,000+ real Indian court cases")

try:
    xgb, rf, explainer, encoders, label_map, metrics, importance = load_models()
except Exception as e:
    st.error(f"Models not found. Run `python train_model.py` first.\n\nError: {e}")
    st.stop()

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Model Performance", "📈 Feature Importance"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab1:

    # ── Step 1: Basic Details ─────────────────────────────────────────────────
    st.subheader("Step 1 — Basic Case Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        state       = st.selectbox("State",           label_map["state"])
        case_type   = st.selectbox("Case Type",       label_map["case_type"])
        court_level = st.selectbox("Court Level",     label_map["court_level"])
        complexity  = st.selectbox("Case Complexity", label_map["case_complexity"])

    with col2:
        role_options = ROLES.get(case_type, ["Plaintiff", "Defendant"])
        role         = st.selectbox("Your Role in This Case", role_options,
                                    help="Tum case mein kaunsi side ho?")
        opp_lawyer   = st.selectbox("Opposite Lawyer Experience",
                                    label_map["opposite_lawyer_experience"])
        legal_aid    = st.selectbox("Legal Aid Available?", ["Yes", "No"])
        settlement   = st.selectbox("Settlement Attempted?", ["Yes", "No"])

    with col3:
        duration    = st.slider("Case Duration (Years)", 0, 30, 3)
        witnesses   = st.slider("Number of Witnesses",   0, 20,  2)
        bench_size  = st.slider("Bench Size (Judges)",   1,  5,  1)
        cited_cases = st.slider("Cited Cases",           0, 20,  3)

    # ── Step 2: Document Checklist ────────────────────────────────────────────
    st.divider()
    st.subheader("Step 2 — Documents Checklist")
    st.caption("Tick karo jo documents hain — dono sides ke liye")

    doc_data  = DOC_CHECKLIST.get(case_type, {}).get(role, {"your": [], "opp": []})
    your_docs = doc_data["your"]
    opp_docs  = doc_data["opp"]

    opp_role = role_options[1] if role == role_options[0] else role_options[0]

    dcol1, dcol2 = st.columns(2)
    your_checked = []
    opp_checked  = []

    with dcol1:
        st.markdown(f"**✅ Tumhare Documents** — *{role}*")
        for doc in your_docs:
            if st.checkbox(doc, key=f"your_{doc}"):
                your_checked.append(doc)

    with dcol2:
        st.markdown(f"**❌ Opposite Party ke Documents** — *{opp_role}*")
        for doc in opp_docs:
            if st.checkbox(doc, key=f"opp_{doc}"):
                opp_checked.append(doc)

    # Progress bars
    your_doc_score = len(your_checked) / len(your_docs) if your_docs else 0.0
    opp_doc_score  = len(opp_checked)  / len(opp_docs)  if opp_docs  else 0.0
    has_documents  = 1.0 if your_doc_score > 0 else 0.0

    sc1, sc2 = st.columns(2)
    sc1.progress(your_doc_score, text=f"Your document strength: {your_doc_score*100:.0f}%")
    sc2.progress(opp_doc_score,  text=f"Opposite document strength: {opp_doc_score*100:.0f}%")

    # ── Step 3: Additional Evidence ───────────────────────────────────────────
    st.divider()
    st.subheader("Step 3 — Additional Evidence (Beyond Documents)")

    ecol1, ecol2 = st.columns(2)
    with ecol1:
        extra_evidence = st.selectbox("Your additional evidence",
                                      ["None", "Weak", "Medium", "Strong"],
                                      help="CCTV, expert witness, digital proof etc.")
    with ecol2:
        opp_extra = st.selectbox("Opposite party's additional evidence",
                                 ["None", "Weak", "Medium", "Strong"])

    # Net evidence score calculation
    extra_map = {"None": 0, "Weak": 0.3, "Medium": 0.6, "Strong": 1.0}
    final_your = (your_doc_score * 2) + extra_map[extra_evidence]
    final_opp  = (opp_doc_score  * 2) + extra_map[opp_extra]
    net_score  = final_your - final_opp

    if net_score >= 1.0:
        effective_evidence = "Strong"
    elif net_score >= 0:
        effective_evidence = "Medium"
    else:
        effective_evidence = "Weak"

    st.info(f"📊 **Calculated Evidence Strength:** `{effective_evidence}` "
            f"— Your score: `{final_your:.2f}` vs Opposite: `{final_opp:.2f}`")

    st.divider()

    # ── Predict Button ────────────────────────────────────────────────────────
    if st.button("🔮 Predict Win Probability", type="primary", use_container_width=True):

        row = {}
        for col, val in {
            "state": state, "case_type": case_type, "court_level": court_level,
            "evidence_strength": effective_evidence,
            "opposite_lawyer_experience": opp_lawyer,
            "case_complexity": complexity,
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
            verdict, color = "✅ Strong Case",   "green"
        elif win_prob >= 0.50:
            verdict, color = "⚠️ Moderate Case", "orange"
        else:
            verdict, color = "❌ Weak Case",     "red"

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=round(win_pct, 1),
            title={"text": "Win Probability (%)"},
            delta={"reference": 50},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": color},
                "steps": [
                    {"range": [0,  50], "color": "#ffcccc"},
                    {"range": [50, 70], "color": "#fff3cc"},
                    {"range": [70,100], "color": "#ccffcc"},
                ],
                "threshold": {"line": {"color": "black", "width": 4},
                              "thickness": 0.75, "value": win_pct},
            },
        ))
        fig.update_layout(height=300, margin=dict(t=40, b=0))

        r1, r2 = st.columns([2, 1])
        with r1:
            st.plotly_chart(fig, use_container_width=True)
        with r2:
            st.metric("Win Probability", f"{win_pct:.1f}%")
            st.metric("Verdict", verdict)
            st.metric("XGBoost",       f"{xgb_prob*100:.1f}%")
            st.metric("Random Forest", f"{rf_prob*100:.1f}%")

        # Document summary
        if your_checked or opp_checked:
            st.subheader("📄 Document Summary")
            ds1, ds2 = st.columns(2)
            with ds1:
                st.success(f"**Your docs ({len(your_checked)}/{len(your_docs)}):**")
                for d in your_checked:
                    st.write(f"✅ {d}")
            with ds2:
                st.error(f"**Opposite docs ({len(opp_checked)}/{len(opp_docs)}):**")
                for d in opp_checked:
                    st.write(f"❌ {d}")

        # SHAP chart
        shap_vals   = explainer.shap_values(X_input)[0]
        shap_dict   = {f: round(float(v), 4) for f, v in zip(FEATURES, shap_vals)}
        sorted_shap = sorted(shap_dict.items(), key=lambda x: x[1], reverse=True)

        fig2 = go.Figure(go.Bar(
            x=[v for _, v in sorted_shap],
            y=[f for f, _ in sorted_shap],
            orientation="h",
            marker_color=["#2ecc71" if v > 0 else "#e74c3c" for _, v in sorted_shap],
        ))
        fig2.update_layout(
            title="SHAP — Why this prediction? (Green = helps you, Red = hurts you)",
            height=400, margin=dict(t=50, b=20),
            xaxis_title="Impact on prediction",
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Key Factors")
        pos = [(f, v) for f, v in sorted_shap if v > 0][:3]
        neg = [(f, v) for f, v in sorted_shap if v < 0][:3]
        c1, c2 = st.columns(2)
        with c1:
            st.success("**Factors in your favor:**")
            for f, v in pos:
                st.write(f"✅ `{f}` → +{v:.3f}")
        with c2:
            st.error("**Factors against you:**")
            for f, v in neg:
                st.write(f"❌ `{f}` → {v:.3f}")

        st.warning("⚠️ Disclaimer: Ye tool sirf historical patterns pe based prediction deta hai. "
                   "Legal advice nahi hai. Final decision apne lawyer se le.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Model Evaluation Metrics")
    st.caption("Trained on 80% data (58,283 cases) | Tested on 20% data (14,571 cases)")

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
    fig3.update_layout(title="ROC-AUC Comparison",
                       yaxis=dict(range=[0.5, 1.0]), height=350)
    st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("SHAP-based Feature Importance")
    st.caption("Computed on 2,000 test samples — shows which features matter most overall")

    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    feat_names = [x[0] for x in sorted_imp]
    feat_vals  = [round(x[1], 4) for x in sorted_imp]

    fig4 = go.Figure(go.Bar(
        x=feat_vals, y=feat_names, orientation="h",
        marker_color="#3498db",
        text=feat_vals, textposition="outside",
    ))
    fig4.update_layout(
        title="Global Feature Importance (mean |SHAP|)",
        height=500, margin=dict(t=50, b=20, l=200),
        xaxis_title="Mean |SHAP value|",
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.dataframe(
        pd.DataFrame({"Feature": feat_names, "Importance": feat_vals}),
        use_container_width=True, hide_index=True,
    )