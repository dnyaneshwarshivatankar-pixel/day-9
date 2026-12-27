"""Weather pattern classification for Khanapur using K-means.

Run:  pip install streamlit requests pandas scikit-learn plotly
      streamlit run app.py
API key: https://www.weatherapi.com/my/
"""
from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

API = "https://api.weatherapi.com/v1"
KHANAPUR = "15.64,74.51"  # Khanapur, Belagavi district, Karnataka
FEATURES = ["temp_c", "humidity"]


def call_api(endpoint, key, **params):
    r = requests.get(f"{API}/{endpoint}.json", params={"key": key, **params}, timeout=20)
    if not r.ok:
        try:
            message = r.json()["error"]["message"]
        except (ValueError, KeyError):
            message = f"HTTP {r.status_code}"
        raise RuntimeError(message)
    return r.json()


def hourly_rows(payload):
    return [
        {"time": h["time"], "temp_c": h["temp_c"], "humidity": h["humidity"]}
        for day in payload["forecast"]["forecastday"]
        for h in day["hour"]
    ]


@st.cache_data(ttl=1800, show_spinner="Fetching weather data...")
def load_data(key, location, history_days):
    forecast = call_api("forecast", key, q=location, days=3)
    rows = hourly_rows(forecast)
    skipped = 0
    for back in range(1, history_days + 1):
        day = (date.today() - timedelta(days=back)).isoformat()
        try:
            rows += hourly_rows(call_api("history", key, q=location, dt=day))
        except RuntimeError:  # date not included in your plan
            skipped += 1

    df = pd.DataFrame(rows).drop_duplicates("time")
    df["time"] = pd.to_datetime(df["time"])
    now = pd.to_datetime(forecast["location"]["localtime"])
    df["source"] = df["time"].le(now).map({True: "Observed", False: "Forecast"})
    return df.sort_values("time").reset_index(drop=True), forecast["location"], forecast["current"], skipped


def describe(temp, humidity):
    t = "Cool" if temp < 22 else "Mild" if temp < 28 else "Warm" if temp < 34 else "Hot"
    h = "dry" if humidity < 45 else "comfortable" if humidity < 65 else "humid" if humidity < 85 else "very humid"
    return f"{t} and {h}"


def cluster(df, k):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])
    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    centres = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)

    names = [describe(r.temp_c, r.humidity) for r in centres.itertuples()]
    # Number any clusters that fall in the same band
    names = [f"{n} {names[:i].count(n) + 1}" if names.count(n) > 1 else n for i, n in enumerate(names)]

    out = df.assign(pattern=[names[i] for i in model.labels_])
    centres.insert(0, "pattern", names)
    return out, centres, scaler, model, names, X


# ---------- UI ----------
st.set_page_config(page_title="Khanapur weather patterns", page_icon="🌦️", layout="wide")
st.title("Khanapur weather patterns")
st.caption("Hourly temperature and humidity, grouped with K-means")

try:
    saved_key = st.secrets.get("WEATHERAPI_KEY", "")
except FileNotFoundError:
    saved_key = ""

with st.sidebar:
    api_key = st.text_input("WeatherAPI key", value=saved_key, type="password")
    location = st.text_input("Location (lat,lon)", value=KHANAPUR)
    history_days = st.slider("Past days to request", 0, 7, 7, help="Your plan limits how many are returned.")
    k = st.slider("Number of patterns (k)", 2, 6, 3)

if not api_key:
    st.info("Enter your key from https://www.weatherapi.com/my/ in the sidebar.")
    st.stop()

try:
    data, place, current, skipped = load_data(api_key, location, history_days)
except (RuntimeError, requests.RequestException) as e:
    # Don't print the raw request error: its URL contains the API key
    st.error(str(e) if isinstance(e, RuntimeError) else "Could not reach WeatherAPI. Check your connection.")
    st.stop()

st.write(f"**{place['name']}, {place['region']}**: {len(data)} hourly readings, "
         f"{data.time.min():%d %b} to {data.time.max():%d %b %Y}")
if skipped:
    st.warning(f"{skipped} past day(s) were not returned, probably because of your plan's history limit.")

df, centres, scaler, model, names, X = cluster(data, k)

now_X = scaler.transform(pd.DataFrame([current])[FEATURES])
c1, c2, c3 = st.columns(3)
c1.metric("Temperature now", f"{current['temp_c']} °C")
c2.metric("Humidity now", f"{current['humidity']} %")
c3.metric("Current pattern", names[model.predict(now_X)[0]])

labels = {"temp_c": "Temperature (°C)", "humidity": "Humidity (%)", "time": "Time", "pattern": "Pattern"}
tab1, tab2, tab3, tab4 = st.tabs(["Clusters", "Timeline", "Choosing k", "Data"])

with tab1:
    fig = px.scatter(df, x="temp_c", y="humidity", color="pattern", symbol="source",
                     hover_data=["time"], labels=labels)
    fig.add_scatter(x=centres.temp_c, y=centres.humidity, mode="markers", name="Centres",
                    marker=dict(symbol="x", size=14, color="gray"))
    st.plotly_chart(fig, use_container_width=True)
    summary = centres.assign(hours=centres.pattern.map(df.pattern.value_counts()))
    st.dataframe(summary.round(1), hide_index=True, use_container_width=True)

with tab2:
    st.plotly_chart(px.scatter(df, x="time", y="temp_c", color="pattern", labels=labels),
                    use_container_width=True)
    st.plotly_chart(px.scatter(df, x="time", y="humidity", color="pattern", labels=labels),
                    use_container_width=True)

with tab3:
    scores = []
    for n in range(2, 9):
        m = KMeans(n_clusters=n, n_init=10, random_state=42).fit(X)
        scores.append({"k": n, "Inertia": m.inertia_, "Silhouette": silhouette_score(X, m.labels_)})
    scores = pd.DataFrame(scores)
    left, right = st.columns(2)
    left.plotly_chart(px.line(scores, x="k", y="Inertia", markers=True, title="Elbow method"),
                      use_container_width=True)
    right.plotly_chart(px.line(scores, x="k", y="Silhouette", markers=True, title="Silhouette score"),
                       use_container_width=True)
    st.write("Pick k near the bend in the elbow curve or where the silhouette score is highest.")

with tab4:
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("Download CSV", df.to_csv(index=False), "khanapur_clusters.csv", "text/csv")