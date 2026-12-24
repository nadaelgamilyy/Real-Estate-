import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
# Look for the folder that holds src/preprocessing.py, starting next to this file
ROOT = next((p for p in [HERE, *HERE.parents, HERE / "Real-Estate--main", Path.cwd()]
             if (p / "src" / "preprocessing.py").exists()), None)
if ROOT is None:
    st.error(f"Can't find src/preprocessing.py near {HERE}. Put this file in the project's app folder.")
    st.stop()
sys.path.insert(0, str(ROOT))
from src.preprocessing import transform_new_data  # noqa: E402

DATA = ROOT / "Data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
PINKS = ["#D6336C", "#F783AC", "#862E9C", "#E599F7"]

st.set_page_config(page_title="Melbourne property segments", page_icon="🏡", layout="wide")


def find(*paths):
    return next((p for p in paths if p.exists()), None)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA / "cleaned_data (2).csv")
    path = find(RESULTS / "final_labels.csv", FIGURES / "final_labels.csv")
    if path is None:
        st.error("final_labels.csv is missing. Run notebook 07 to create it.")
        st.stop()
    df["cluster"] = pd.read_csv(path).sort_values("row_id")["Cluster"].to_numpy()
    order = df.groupby("cluster")["Price"].median().sort_values().index
    names = dict(zip(order, ["Compact homes and units", "Larger family houses"]))
    df["segment"] = df["cluster"].map(names)
    return df, names


@st.cache_resource
def load_predictor():
    path = ROOT / "models" / "final_model.joblib"
    if path.exists():
        model = joblib.load(path)
        return lambda X: int(model.predict(X.to_numpy())[0]), "saved model"
    # Fallback: K-Means assigns to the nearest cluster mean, rebuilt from the labels
    X_train = pd.read_csv(DATA / "features_scaled.csv")
    df, _ = load_data()
    cols = list(transform_new_data(df.head(1)).columns)
    centres = X_train[cols].groupby(df["cluster"]).mean()
    return (lambda X: int(((centres - X.iloc[0]) ** 2).sum(axis=1).idxmin()),
            "centres rebuilt from saved labels")


df, names = load_data()

st.title("🌸 Melbourne property segments")
predict_tab, market_tab, models_tab = st.tabs(["Find a segment", "Explore the market", "Compare models"])

with predict_tab:
    suburb = st.selectbox("Suburb", sorted(df["Suburb"].unique()))
    area = df[df["Suburb"] == suburb]
    a, b, c = st.columns(3)
    kind = a.selectbox("Type", ["h", "t", "u"],
                       format_func={"h": "House", "t": "Townhouse", "u": "Unit"}.get)
    price = b.number_input("Price (AUD)", 50_000, 10_000_000, int(area["Price"].median()), 10_000)
    rooms = c.number_input("Rooms", 1, 12, 3)
    bath = a.number_input("Bathrooms", 0, 8, 1)
    car = b.number_input("Car spaces", 0, 10, 1)
    land = c.number_input("Land size (m²)", 0, 100_000, 300)
    building = a.number_input("Building area (m²)", 1, 5_000, 120)

    if st.button("Find segment", type="primary"):
        row = pd.DataFrame([{
            "Type": kind, "Regionname": area["Regionname"].mode()[0], "Rooms": rooms,
            "Bathroom": bath, "Car": car, "Price": price, "Landsize": land,
            "BuildingArea": building,
            **{k: area[k].median() for k in ["Distance", "Lattitude", "Longtitude", "Propertycount"]},
        }])
        predict, source = load_predictor()
        segment = names[predict(transform_new_data(row))]
        st.success(f"This property belongs to **{segment}**.")
        typical = df[df["segment"] == segment][["Price", "Rooms", "Bathroom", "Distance"]].median()
        st.dataframe(pd.DataFrame({"Your property": [price, rooms, bath, row["Distance"][0]],
                                   "Segment median": typical.values},
                                  index=["Price", "Rooms", "Bathrooms", "Distance (km)"]))
        st.caption(f"Location values are {suburb} medians. Method: {source}. "
                   "The segments overlap, so read this as a broad market group.")

with market_tab:
    chosen = st.multiselect("Segments", list(names.values()), list(names.values()))
    view = df[df["segment"].isin(chosen)]
    if view.empty:
        st.info("Choose at least one segment.")
    else:
        a, b, c = st.columns(3)
        a.metric("Properties", f"{len(view):,}")
        b.metric("Median price", f"${view['Price'].median():,.0f}")
        c.metric("Median distance to city", f"{view['Distance'].median():.1f} km")
        colors = dict(zip(names.values(), PINKS[:2]))
        points = view.rename(columns={"Lattitude": "lat", "Longtitude": "lon"}).copy()
        points["color"] = points["segment"].map(colors)
        st.map(points, color="color", size=20)
        st.caption("Dark pink: compact homes and units. Light pink: larger family houses.")
        st.bar_chart(view.groupby("Regionname")["Price"].median(), color=PINKS[0], horizontal=True)

with models_tab:
    for title, path in [("Model comparison", FIGURES / "comparison_table.csv"),
                        ("Two segments (K-Means)", RESULTS / "cluster_profile.csv"),
                        ("Four segments (PCA K-Means)", RESULTS / "cluster_profile_pca_kmeans.csv")]:
        st.subheader(title)
        if path.exists():
            st.dataframe(pd.read_csv(path), hide_index=True)
        else:
            st.info(f"{path.name} is missing.")
    images = sorted(FIGURES.glob("*.png"))
    if images:
        pick = st.selectbox("Figure", images, format_func=lambda p: p.stem.replace("_", " "))
        st.image(str(pick))
