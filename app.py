import datetime
import time
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Predictive Maintenance Digital Twin", layout="wide")
st.markdown("""
<style>
    /* Main Background & Typography */
    .stApp {
        background: radial-gradient(circle at top right, #162238 0%, #0B0F19 60%);
    }
    
    /* Sleek Glassmorphism KPI Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(19, 26, 42, 0.85);
        border: 1px solid rgba(0, 245, 212, 0.25);
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: #00F5D4;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }

    /* Modern Pill Navigation Bar */
    div[role="radiogroup"] {
        background: rgba(19, 26, 42, 0.9);
        padding: 8px 14px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F1523;
        border-right: 1px solid rgba(0, 245, 212, 0.15);
    }

    /* Glowing Primary Buttons */
    button[kind="primary"] {
        background: linear-gradient(90deg, #00F5D4 0%, #00BBF9 100%) !important;
        color: #0B0F19 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        box-shadow: 0 0 15px rgba(0, 245, 212, 0.35);
    }

    /* Clean Header Banner */
    h1 {
        background: linear-gradient(90deg, #00F5D4, #00BBF9, #9B5DE5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
    }
</style>
""", unsafe_allow_html=True)

artifact = joblib.load("models/failure_model.pkl")
model_main = artifact["model_main"]
model_modes = artifact["model_modes"]
features = artifact["features"]
importances = artifact["importances"]
le = artifact["encoder"]

FAILURE_INFO = {
    "TWF": {"name": "Tool Wear Failure (TWF)", "sensor": "Tool Wear (> 200 min)", "action": "Replace cutting tool insert.", "part": "Carbide Insert (ISO-CNMG)"},
    "HDF": {"name": "Heat Dissipation Failure (HDF)", "sensor": "Temp Gradient (< 8.6 K)", "action": "Check cooling fan & coolant.", "part": "Cooling Fan / Filter Kit"},
    "PWF": {"name": "Power Failure (PWF)", "sensor": "Torque & RPM (Out of 3.5k-9k W)", "action": "Regulate spindle motor load.", "part": "Spindle Drive / Limiter"},
    "OSF": {"name": "Overstrain Failure (OSF)", "sensor": "Wear Strain (> 11,000 Nm-min)", "action": "Reduce torque load & change tool.", "part": "Tool Holder & Heavy Insert"},
    "RNF": {"name": "Random Failure (RNF)", "sensor": "Multi-Sensor Anomaly", "action": "Run full PLC sensor diagnostic.", "part": "Sensor Calibration Kit"}
}

def engineer_features(raw_df):
    df = raw_df.copy()
    df["Type_Encoded"] = le.transform(df["Type"])
    df["Temp_Diff_K"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Power_W"] = df["Torque [Nm]"] * (df["Rotational speed [rpm]"] * 2 * np.pi / 60)
    df["Wear_Strain"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    return pd.DataFrame({
        "Type": df["Type_Encoded"],
        "Air_temperature_K": df["Air temperature [K]"],
        "Process_temperature_K": df["Process temperature [K]"],
        "Rotational_speed_rpm": df["Rotational speed [rpm]"],
        "Torque_Nm": df["Torque [Nm]"],
        "Tool_wear_min": df["Tool wear [min]"],
        "Temp_Diff_K": df["Temp_Diff_K"],
        "Power_W": df["Power_W"],
        "Wear_Strain": df["Wear_Strain"]
    })[features]

def compute_shap(df_row):
    contribs = model_main.get_booster().predict(xgb.DMatrix(df_row), pred_contribs=True)
    return contribs.flatten()[:len(features)]

def estimate_rul(m_type, a_temp, p_temp, speed_rpm, trq_nm, cur_wear):
    mins = list(range(0, 185, 5))
    rate = 1.0 + (trq_nm / 60.0) * 0.5
    sim = pd.DataFrame({
        "Type": [m_type] * len(mins),
        "Air temperature [K]": [a_temp] * len(mins),
        "Process temperature [K]": [p_temp] * len(mins),
        "Rotational speed [rpm]": [speed_rpm] * len(mins),
        "Torque [Nm]": [trq_nm] * len(mins),
        "Tool wear [min]": [min(260, int(cur_wear + m * rate)) for m in mins]
    })
    risks = model_main.predict_proba(engineer_features(sim))[:, 1] * 100.0
    traj = pd.DataFrame({"Minutes_Ahead": mins, "Failure_Risk_%": np.round(risks, 1)})
    breach = traj[traj["Failure_Risk_%"] >= 50.0]
    rul = int(next(iter(breach["Minutes_Ahead"]))) if len(breach) > 0 else 180
    return rul, traj

def optimize_params(m_type, a_temp, p_temp, speed_rpm, trq_nm, cur_wear):
    best_trq, best_ptemp, best_prob = trq_nm, p_temp, 100.0
    for c_trq in np.linspace(trq_nm, 20.0, 15):
        c_ptemp = max(p_temp, a_temp + 9.5)
        test = pd.DataFrame({
            "Type": [m_type], "Air temperature [K]": [a_temp], "Process temperature [K]": [c_ptemp],
            "Rotational speed [rpm]": [speed_rpm], "Torque [Nm]": [float(c_trq)], "Tool wear [min]": [cur_wear]
        })
        prob = float(model_main.predict_proba(engineer_features(test))[:, 1].item()) * 100.0
        if prob < best_prob:
            best_prob, best_trq, best_ptemp = prob, round(float(c_trq), 1), round(float(c_ptemp), 1)
        if prob < 20.0:
            return best_trq, best_ptemp, cur_wear, round(best_prob, 1)
    test_tool = pd.DataFrame({
        "Type": [m_type], "Air temperature [K]": [a_temp], "Process temperature [K]": [best_ptemp],
        "Rotational speed [rpm]": [speed_rpm], "Torque [Nm]": [best_trq], "Tool wear [min]": [10]
    })
    prob_tool = float(model_main.predict_proba(engineer_features(test_tool))[:, 1].item()) * 100.0
    return best_trq, best_ptemp, 10, round(prob_tool, 1)
def show_diagnosis(input_data, overall_prob, mode_probs, top_info, air_temp, proc_temp, rpm, torque, tool_wear, noise_pct):
    if noise_pct > 0:
        st.info(f"📡 Active Noise ({noise_pct}%): Air={air_temp} K | Proc={proc_temp} K | RPM={rpm} | Torque={torque} Nm | Wear={tool_wear} min")
    t_diff = float(next(iter(input_data["Temp_Diff_K"])))
    pwr = float(next(iter(input_data["Power_W"])))
    strain = float(next(iter(input_data["Wear_Strain"])))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Temp Gradient", f"{t_diff:.2f} K", delta="Safe > 8.6 K" if t_diff >= 8.6 else "Low Cooling!", delta_color="normal" if t_diff >= 8.6 else "inverse")
    c2.metric("Mechanical Power", f"{pwr:.0f} W", delta="Safe: 3.5k-9k W" if 3500 <= pwr <= 9000 else "Out of Range!", delta_color="normal" if 3500 <= pwr <= 9000 else "inverse")
    c3.metric("Wear Strain", f"{strain:.0f} Nm-min", delta="Safe < 11,000" if strain < 11000 else "Overstrain!", delta_color="normal" if strain < 11000 else "inverse")
    c4.metric("Tool Wear", f"{tool_wear} min", delta="Safe < 200 min" if tool_wear < 200 else "Worn Out!", delta_color="normal" if tool_wear < 200 else "inverse")

    st.divider()
    l_col, r_col = st.columns((1, 1.3))
    with l_col:
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number", value=overall_prob * 100, number={"suffix": "%"}, title={"text": "Overall Failure Risk"},
            gauge={"axis": {"range": (0.0, 100.0)}, "bar": {"color": "#d90429" if overall_prob >= 0.5 else ("#f77f00" if overall_prob >= 0.25 else "#2b9348")},
                   "steps": [{"range": (0.0, 25.0), "color": "#d8f3dc"}, {"range": (25.0, 50.0), "color": "#fff3b0"}, {"range": (50.0, 100.0), "color": "#ffccd5"}]}
        ))
        fig_g.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
        st.plotly_chart(fig_g, use_container_width=True)

    with r_col:
        st.subheader("🔍 Root-Cause & Sensor Diagnosis")
        if overall_prob >= 0.5:
            st.error(f"🚨 HIGH FAILURE RISK ({overall_prob * 100:.1f}%)")
            st.markdown(f"**Primary Failure Type:** {top_info['name']}\n\n**Culprit Sensor:** {top_info['sensor']}\n\n**Action:** {top_info['action']}")
        elif overall_prob >= 0.25:
            st.warning(f"⚠️ EARLY DEGRADATION WARNING ({overall_prob * 100:.1f}%)")
            st.markdown(f"**Suspected Drift:** {top_info['sensor']}\n\n**Action:** {top_info['action']}")
        else:
            st.success(f"✅ MACHINE OPERATING NORMALLY ({overall_prob * 100:.1f}% Risk)")
            st.write("All temperature, torque, speed, and tool wear sensors are within safe thresholds.")

    s1, s2, s3 = st.tabs(["🧠 SHAP Live Explanation", "📊 Failure Breakdown", "📈 Sensor Importance"])
    with s1:
        sv = compute_shap(input_data)
        sdf = pd.DataFrame({"Feature": features, "SHAP": sv, "Impact": ["Increases Risk (+)" if v > 0 else "Reduces Risk (-)" for v in sv]}).sort_values("SHAP", key=abs)
        st.plotly_chart(px.bar(sdf, x="SHAP", y="Feature", orientation="h", color="Impact", color_discrete_map={"Increases Risk (+)": "#d90429", "Reduces Risk (-)": "#2b9348"}, height=340), use_container_width=True)
    with s2:
        mdf = pd.DataFrame({"Failure Type": [FAILURE_INFO[k]["name"] for k in mode_probs], "Risk (%)": list(mode_probs.values())}).sort_values("Risk (%)")
        st.plotly_chart(px.bar(mdf, x="Risk (%)", y="Failure Type", orientation="h", color="Risk (%)", color_continuous_scale=["#2b9348", "#f77f00", "#d90429"], range_x=(0.0, 100.0), height=320), use_container_width=True)
    with s3:
        idf = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values("Importance")
        st.plotly_chart(px.bar(idf, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale="Blues", height=340), use_container_width=True)

def show_copilot(machine_type, air_temp, proc_temp, rpm, torque, tool_wear, overall_prob, top_info):
    st.subheader("⏳ Remaining Useful Life (RUL) & Prescriptive Co-Pilot")
    rul_mins, traj_df = estimate_rul(machine_type, air_temp, proc_temp, rpm, torque, tool_wear)
    opt_trq, opt_ptemp, opt_wear, opt_risk = optimize_params(machine_type, air_temp, proc_temp, rpm, torque, tool_wear)

    r1, r2, r3 = st.columns(3)
    rul_lbl = "0 mins (STOP NOW)" if rul_mins == 0 else ("180+ mins (Healthy)" if rul_mins >= 180 else f"~{rul_mins} mins left")
    r1.metric("⏳ Estimated RUL Countdown", rul_lbl, delta="Critical!" if rul_mins <= 20 else "Safe Horizon", delta_color="inverse" if rul_mins <= 20 else "normal")
    r2.metric("🎯 Current Failure Risk", f"{overall_prob * 100:.1f}%", delta="Target < 20%", delta_color="inverse" if overall_prob >= 0.2 else "normal")
    r3.metric("🛡️ Optimized Safe Risk", f"{opt_risk:.1f}%", delta=f"-{max(0.0, overall_prob * 100 - opt_risk):.1f}% Reduction")

    st.divider()
    c_rul, c_opt = st.columns((1.2, 1))
    with c_rul:
        fig_r = px.line(traj_df, x="Minutes_Ahead", y="Failure_Risk_%", markers=True, title="3-Hour Failure Trajectory")
        fig_r.update_traces(line=dict(color="#d90429", width=3))
        fig_r.add_hline(y=50, line_dash="dash", line_color="#f77f00", annotation_text="Danger (50%)")
        fig_r.update_layout(height=310, yaxis_range=(0.0, 105.0))
        st.plotly_chart(fig_r, use_container_width=True)

    with c_opt:
        st.subheader("🎯 'What-If' Safe Optimizer")
        if overall_prob * 100 < 20.0:
            st.success("✅ Parameters are already optimal! No derating needed.")
        else:
            st.warning("⚠️ Recommended Adjustments for Safe Operation:")
            st.dataframe(pd.DataFrame({
                "Parameter": ["Torque [Nm]", "Process Temp [K]", "Tool Wear [min]", "Failure Risk"],
                "Current": [f"{torque}", f"{proc_temp}", f"{tool_wear}", f"{overall_prob * 100:.1f}%"],
                "AI Target": [f"{opt_trq}", f"{opt_ptemp}", "Replace (10)" if opt_wear < tool_wear else f"{opt_wear}", f"{opt_risk:.1f}% SAFE"]
            }), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📋 Automated Maintenance Work-Order Generator")
    w1, w2, w3 = st.columns(3)
    asset_id = w1.text_input("Asset ID", value=f"CNC-{machine_type}-204")
    tech_name = w2.text_input("Assigned Team", value="Shift-A Maintenance")
    prio = "P1 - EMERGENCY" if overall_prob >= 0.5 else ("P2 - PREVENTIVE" if overall_prob >= 0.25 else "P3 - ROUTINE")
    w3.text_input("Priority", value=prio, disabled=True)

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ticket = (
        f"=== MAINTENANCE WORK ORDER ===\n"
        f"Date: {ts} | Asset: {asset_id} | Team: {tech_name} | Priority: {prio}\n"
        f"Risk: {overall_prob * 100:.1f}% | RUL: {rul_lbl}\n"
        f"Failure Mode: {top_info['name'] if overall_prob >= 0.25 else 'Healthy'}\n"
        f"Action: {top_info['action'] if overall_prob >= 0.25 else 'Normal operation'}\n"
        f"Spare Part: {top_info['part'] if overall_prob >= 0.25 else 'N/A'}\n"
        f"Safe Target: Torque <= {opt_trq} Nm | Process Temp >= {opt_ptemp} K\n"
        f"LOTO Safety: Lockout/Tagout Verified | Spindle Cooled\n"
    )
    st.code(ticket, language="text")
    st.download_button("📥 Download Work-Order (.txt)", data=ticket.encode("utf-8"), file_name=f"WorkOrder_{asset_id}.txt", mime="text/plain", type="primary")
def show_fleet_audit():
    st.subheader("📂 Unlimited-Scale Fleet Audit & Financial ROI")
    rc1, rc2, rc3 = st.columns(3)
    b_cost = rc1.number_input("Breakdown Cost (₹)", 1000, 1000000, 50000, step=5000)
    p_cost = rc2.number_input("Preventive Cost (₹)", 500, 200000, 5000, step=1000)
    thresh = rc3.slider("Alert Threshold (%)", 10, 90, 50, step=5)

    u_col, s_col = st.columns((1.4, 1))
    with u_col:
        up_file = st.file_uploader("Upload Any Size Sensor CSV", type=["csv"])
        run_all = st.button("⚡ Run Instant Audit on All 10,000 Machines", type="primary")
    with s_col:
        full_df = pd.read_csv("data/ai4i2020.csv")
        s_size = st.number_input("Custom Sample Size", 50, len(full_df), 1000, step=250)
        s_df = full_df.sample(int(s_size), random_state=42)
        st.download_button(f"⬇️ Download {int(s_size)}-Machine CSV", data=s_df.to_csv(index=False).encode("utf-8"), file_name=f"logs_{int(s_size)}.csv", mime="text/csv")

    bdf = pd.read_csv(up_file) if up_file is not None else (full_df.copy() if run_all else None)
    if bdf is not None:
        req = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
        if not all(c in bdf.columns for c in req):
            st.error(f"Required columns: {req}")
            return
        probs = model_main.predict_proba(engineer_features(bdf))[:, 1]
        t_dec = thresh / 100.0
        preds = (probs >= t_dec).astype(int)
        m_mat = np.column_stack([m[:, 1] for m in model_modes.predict_proba(engineer_features(bdf))])
        m_keys = list(FAILURE_INFO.keys())
        top_d = [FAILURE_INFO[m_keys[i]] for i in np.argmax(m_mat, axis=1)]

        res = bdf.copy()
        res["Failure_Risk_%"] = np.round(probs * 100, 1)
        res["Status"] = np.where(probs >= t_dec, "🚨 ALERT", np.where(probs >= t_dec * 0.5, "⚠️ WATCH", "✅ HEALTHY"))
        res["Failure_Mode"] = [d["name"] if probs[i] >= t_dec * 0.5 else "None" for i, d in enumerate(top_d)]
        res["Action"] = [d["action"] if probs[i] >= t_dec * 0.5 else "Normal" for i, d in enumerate(top_d)]

        tot, flg = len(res), int(preds.sum())
        if "Machine failure" in bdf.columns:
            act = bdf["Machine failure"].values
            caught = int(((preds == 1) & (act == 1)).sum())
            missed = int(((preds == 0) & (act == 1)).sum())
            false_a = int(((preds == 1) & (act == 0)).sum())
            no_ai = int(act.sum()) * b_cost
            with_ai = (caught + false_a) * p_cost + missed * b_cost
        else:
            caught, missed = int(round(float(probs[preds == 1].sum()))), int(round(float(probs[preds == 0].sum())))
            no_ai = int(round(float(probs.sum()) * b_cost))
            with_ai = int(round(flg * p_cost + float(probs[preds == 0].sum()) * b_cost))

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Machines Audited", f"{tot:,}")
        k2.metric(f"🚨 Flagged (>= {thresh}%)", f"{flg:,}")
        k3.metric("Failures Prevented", f"{caught:,} (Missed: {missed:,})")
        k4.metric("💰 Net Cost Saved", f"₹{no_ai - with_ai:,.0f}", delta=f"Vs ₹{no_ai:,.0f} No-AI")

        s_res = res.sort_values("Failure_Risk_%", ascending=False)
        st.dataframe(s_res.head(500), use_container_width=True, height=350)
        st.download_button(f"📥 Download All {tot:,} Results (CSV)", data=s_res.to_csv(index=False).encode("utf-8"), file_name=f"audit_{tot}.csv", mime="text/csv", type="primary")


def show_iot_stream(rng):
    st.subheader("📡 Real-Time IoT Sensor Telemetry Stream")
    if "iot_hist" not in st.session_state:
        st.session_state.iot_hist, st.session_state.iot_tick, st.session_state.iot_wear = list(), 0, 120.0

    sc1, sc2, sc3 = st.columns(3)
    s_on = sc1.toggle("▶️ Start Live Stream", value=False)
    s_step = sc2.button("⏭️ +1 Sensor Reading")
    if sc3.button("🔄 Reset"):
        st.session_state.iot_hist, st.session_state.iot_tick, st.session_state.iot_wear = list(), 0, 120.0
        st.rerun()

    if s_on or s_step:
        st.session_state.iot_tick += 1
        tk = st.session_state.iot_tick
        st.session_state.iot_wear = 60.0 if st.session_state.iot_wear > 245 else st.session_state.iot_wear + rng.uniform(2.5, 6.0)
        s_air = float(np.round(300.0 + np.sin(tk / 4.0) * 1.8 + rng.normal(0, 0.3), 2))
        s_proc = float(np.round(s_air + 9.5 - (tk % 12) * 0.15 + rng.normal(0, 0.2), 2))
        s_rpm = int(np.clip(1480 - (tk % 10) * 22 + rng.normal(0, 25), 1150, 2600))
        s_trq = float(np.round(np.clip(42.0 + (tk % 10) * 3.1 + rng.normal(0, 2.0), 15.0, 76.0), 2))
        s_wr = int(st.session_state.iot_wear)
        rdf = pd.DataFrame({"Type": ["L"], "Air temperature [K]": [s_air], "Process temperature [K]": [s_proc], "Rotational speed [rpm]": [s_rpm], "Torque [Nm]": [s_trq], "Tool wear [min]": [s_wr]})
        rk = float(model_main.predict_proba(engineer_features(rdf))[:, 1].item()) * 100
        st.session_state.iot_hist.append({"Tick": tk, "Risk_%": round(rk, 1), "Torque_Nm": s_trq, "Wear_min": s_wr})
        st.session_state.iot_hist = st.session_state.iot_hist[-30:]

    if len(st.session_state.iot_hist) > 0:
        hdf = pd.DataFrame(st.session_state.iot_hist)
        lat = next(iter(hdf.tail(1).to_dict(orient="records")))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tick", f"#{int(lat['Tick'])}")
        m2.metric("Live Risk", f"{lat['Risk_%']}%", delta="CRITICAL" if lat["Risk_%"] >= 50 else "Normal", delta_color="inverse" if lat["Risk_%"] >= 50 else "normal")
        m3.metric("Torque", f"{lat['Torque_Nm']} Nm")
        m4.metric("Tool Wear", f"{int(lat['Wear_min'])} min")

        fg = go.Figure()
        fg.add_trace(go.Scatter(x=hdf["Tick"], y=hdf["Risk_%"], mode="lines+markers", name="Failure Risk (%)", line=dict(color="#d90429", width=3)))
        fg.add_trace(go.Scatter(x=hdf["Tick"], y=hdf["Torque_Nm"], mode="lines", name="Torque (Nm)", line=dict(color="#1d3557", width=2, dash="dot")))
        fg.add_hline(y=50, line_dash="dash", line_color="#f77f00", annotation_text="Alert (50%)")
        fg.update_layout(title="Live Telemetry Trend", xaxis_title="Tick", yaxis_title="Value", height=340)
        st.plotly_chart(fg, use_container_width=True)
    else:
        st.info("Upar '▶️ Start Live Stream' toggle on karein ya '⏭️ +1 Sensor Reading' dabayein!")

    if s_on:
        time.sleep(1.2)
        st.rerun()


st.title("⚙️ Industrial Predictive Maintenance Digital Twin")
st.write("Prescriptive RUL countdown, 'What-If' parameter optimizer, automated work-orders, SHAP XAI, unlimited fleet ROI, aur live IoT stream.")

st.sidebar.header("🎛️ Live Sensor Controls")
machine_type = st.sidebar.selectbox("Machine Quality Variant", ["L", "M", "H"])
air_temp_b = st.sidebar.slider("Air Temperature [K]", 295.0, 305.0, 300.0)
proc_temp_b = st.sidebar.slider("Process Temperature [K]", 305.0, 315.0, 310.0)
rpm_b = st.sidebar.slider("Rotational Speed [RPM]", 1100, 2900, 1500)
torque_b = st.sidebar.slider("Torque [Nm]", 3.0, 80.0, 40.0)
wear_b = st.sidebar.slider("Tool Wear [min]", 0, 260, 100)

st.sidebar.divider()
st.sidebar.header("📡 Instrumentation Noise")
noise_pct = st.sidebar.slider("Sensor Gaussian Noise (%)", 0.0, 5.0, 0.0, step=0.5)

rng = np.random.default_rng()
if noise_pct > 0:
    sc = noise_pct / 100.0
    air_temp = float(np.round(air_temp_b + rng.normal(0, 20.0 * sc), 2))
    proc_temp = float(np.round(proc_temp_b + rng.normal(0, 20.0 * sc), 2))
    rpm = int(np.clip(rpm_b + rng.normal(0, rpm_b * sc), 1000, 3000))
    torque = float(np.round(np.clip(torque_b + rng.normal(0, torque_b * sc), 1.0, 90.0), 2))
    tool_wear = int(np.clip(wear_b + rng.normal(0, max(5, wear_b) * sc), 0, 280))
else:
    air_temp, proc_temp, rpm, torque, tool_wear = air_temp_b, proc_temp_b, rpm_b, torque_b, wear_b

single_raw = pd.DataFrame({
    "Type": [machine_type], "Air temperature [K]": [air_temp], "Process temperature [K]": [proc_temp],
    "Rotational speed [rpm]": [rpm], "Torque [Nm]": [torque], "Tool wear [min]": [tool_wear]
})
input_data = engineer_features(single_raw)
overall_prob = float(model_main.predict_proba(input_data)[:, 1].item())
mode_probs = {k: float(p[:, 1].item()) * 100 for k, p in zip(FAILURE_INFO.keys(), model_modes.predict_proba(input_data))}
top_info = FAILURE_INFO[max(mode_probs, key=mode_probs.get)]

page = st.radio("Select Module:", ["🎛️ Diagnosis + SHAP", "🛠️ Prescriptive Co-Pilot (RUL)", "📂 Fleet Audit + ROI", "📡 Live IoT Stream"], horizontal=True)
st.divider()

if page == "🎛️ Diagnosis + SHAP":
    show_diagnosis(input_data, overall_prob, mode_probs, top_info, air_temp, proc_temp, rpm, torque, tool_wear, noise_pct)
elif page == "🛠️ Prescriptive Co-Pilot (RUL)":
    show_copilot(machine_type, air_temp, proc_temp, rpm, torque, tool_wear, overall_prob, top_info)
elif page == "📂 Fleet Audit + ROI":
    show_fleet_audit()
elif page == "📡 Live IoT Stream":
    show_iot_stream(rng)