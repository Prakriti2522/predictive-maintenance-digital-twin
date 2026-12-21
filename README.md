# ⚙️ Predictive Maintenance Digital Twin

An interactive Machine Learning web application and Digital Twin dashboard built with **Python** and **Streamlit** to monitor equipment health, analyze sensor telemetry, and predict potential failures before they occur.

---

## 🚀 Live Demo
👉 **Try the live interactive dashboard here:** [Click Here to Open Live App](https://predictive-maintenance-digital-twin-mtguuskvohbclbqizah6dx.streamlit.app/)

## ✨ Key Features
* **Digital Twin Simulation:** Real-time interactive controls to simulate machine operating conditions and sensor readings.
* **Predictive Failure Analysis:** Uses a trained Machine Learning model (`train.py`) to detect anomalies and predict maintenance needs early.
* **Interactive Visualizations:** Dynamic charts and health indicators built for quick operational insights.

## 🛠️ Tech Stack
* **Language:** Python
* **Web Framework:** Streamlit
* **Data & ML:** Pandas, NumPy, Scikit-learn
* **Visualization:** Matplotlib / Plotly

## 📂 Project Structure
```text
├── data/               # Dataset used for training and simulation
├── models/             # Saved trained ML models
├── app.py              # Main Streamlit web application
├── train.py            # Model training and evaluation script
└── requirements.txt    # Project dependencies
```

## 💻 How to Run Locally
1. **Clone this repository:**
   ```bash
   git clone https://github.com
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
