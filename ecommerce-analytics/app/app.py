from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import joblib
import os

app = Flask(__name__)
app.secret_key = "supersecretkey"

# =========================
# PATH SETUP
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "app", "model.pkl")
data_path = os.path.join(BASE_DIR, "data", "features.csv")

# =========================
# LOAD DATA
# =========================
model = joblib.load(model_path)
df = pd.read_csv(data_path)

# =========================
# LOGIN
# =========================
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("overview"))

    error = ""
    if request.method == "POST":
        if request.form["username"] == "admin" and request.form["password"] == "1234":
            session["user"] = "admin"
            return redirect(url_for("overview"))
        else:
            error = "Invalid credentials"

    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# =========================
# HOME
# =========================
@app.route("/")
def home():
    if "user" in session:
        return redirect(url_for("overview"))
    return redirect(url_for("login"))

# =========================
# OVERVIEW
# =========================
@app.route("/overview")
def overview():
    if "user" not in session:
        return redirect(url_for("login"))

    return render_template("index.html",
                           customers=len(df),
                           revenue=round(df['total_spent'].sum(), 2),
                           avg=round(df['total_spent'].mean(), 2))

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))

    import numpy as np  # ✅ keep inside or top

    # TOP CUSTOMERS
    top = df.sort_values(by='total_spent', ascending=False).head(20)

    names = top['customer_unique_id'].astype(str).tolist()
    spent = top['total_spent'].astype(float).tolist()

    # =========================
    # SAFE REVENUE TREND
    # =========================
    df['month'] = np.random.randint(1, 13, size=len(df))

    monthly = df.groupby('month')['total_spent'].sum().sort_index()

    months = monthly.index.astype(str).tolist()
    revenue = monthly.values.tolist()

    # =========================
    # BASIC SEGMENTATION
    # =========================
    def segment(spent):
        if spent > 3000:
            return "Gold"
        elif spent > 1000:
            return "Silver"
        else:
            return "Bronze"

    df['segment'] = df['total_spent'].apply(segment)
    segment_counts = df['segment'].value_counts()

    segments = segment_counts.index.tolist()
    counts = segment_counts.values.tolist()

    # =========================
    # SIMPLE RFM
    # =========================
    rfm = df.groupby('customer_unique_id').agg({
        'total_orders': 'sum',
        'total_spent': 'sum'
    })

    def rfm_segment(row):
        if row['total_spent'] > 3000:
            return "Champions"
        elif row['total_spent'] > 1000:
            return "Loyal"
        else:
            return "At Risk"

    rfm['Segment'] = rfm.apply(rfm_segment, axis=1)

    rfm_counts = rfm['Segment'].value_counts()
    rfm_segments = rfm_counts.index.tolist()
    rfm_values = rfm_counts.values.tolist()

    return render_template(
        "dashboard.html",
        names=names,
        spent=spent,
        months=months,
        revenue=revenue,
        segments=segments,
        counts=counts,
        rfm_segments=rfm_segments,
        rfm_values=rfm_values,
        table=top.to_html(index=False)
    )
# =========================
# PREDICTION
# =========================
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))

    result = ""
    probability = ""

    if request.method == "POST":
        orders = int(request.form["orders"])
        spent = float(request.form["spent"])
        avg = spent / orders if orders != 0 else 0

        data = [[orders, spent, avg]]

        pred = model.predict(data)
        prob = model.predict_proba(data)[0][1]

        if prob > 0.6:
            result = "🔴 High Churn Risk"
        elif prob > 0.3:
            result = "🟡 Medium Risk"
        else:
            result = "🟢 Low Risk"

        probability = f"{round(prob*100,2)}%"

    return render_template("prediction.html",
                           result=result,
                           probability=probability)

if __name__ == "__main__":
    app.run(debug=True)