# Run with:  streamlit run app.py
import os

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="ESOL solubility", layout="wide")
st.title("ESOL: water solubility of molecules")


# 1. Load the data (cached, so it is only read once)
@st.cache_data
def load_data():
    df = pd.read_csv("data/delaney-processed.csv")
    df = df.rename(columns={
        "Compound ID": "name",
        "measured log solubility in mols per litre": "logS",
        "ESOL predicted log solubility in mols per litre": "logS_esol",
        "Molecular Weight": "mol_weight",
        "Number of H-Bond Donors": "h_donors",
        "Number of Rings": "rings",
        "Number of Rotatable Bonds": "rot_bonds",
        "Polar Surface Area": "psa",
    })
    df["smiles"] = df["smiles"].str.strip()
    return df


df = load_data()

# 2. A few headline numbers
col1, col2, col3 = st.columns(3)
col1.metric("Molecules", len(df))
col2.metric("Mean log S", round(df["logS"].mean(), 2))
col3.metric("Range of log S", f"{df['logS'].min():.1f} to {df['logS'].max():.1f}")

# 3. Two charts side by side
left, right = st.columns(2)

with left:
    st.subheader("Distribution of measured log S")
    fig = px.histogram(df, x="logS", nbins=40)
    st.plotly_chart(fig)

with right:
    st.subheader("log S against a molecular property")
    prop = st.selectbox("Property", ["mol_weight", "h_donors", "rings", "rot_bonds", "psa"])
    fig = px.scatter(df, x=prop, y="logS", hover_name="name", hover_data=["smiles"], opacity=0.6)
    st.plotly_chart(fig)

# 4. Model comparison (results saved by task1_training.ipynb; nothing is trained here)
st.header("Model comparison")

if os.path.exists("results/summary.csv") and os.path.exists("results/curves.csv"):
    summary = pd.read_csv("results/summary.csv")
    curves = pd.read_csv("results/curves.csv")

    best = summary.loc[summary["val_rmse"].idxmin()]
    st.write(f"Lowest validation RMSE: **{best['model']}** ({best['val_rmse']:.3f} log S)")

    left, right = st.columns(2)

    with left:
        st.subheader("Learning curves")
        which = st.radio("Show", ["val_rmse", "train_rmse"], horizontal=True,
                         format_func={"val_rmse": "Validation", "train_rmse": "Train"}.get)
        fig = px.line(curves, x="epoch", y=which, color="model",
                      labels={which: "RMSE (log S)", "epoch": "Epoch", "model": "Model"})
        st.plotly_chart(fig)

    with right:
        st.subheader("Final test error (lower is better)")
        fig = px.bar(summary, x="model", y="test_rmse", text_auto=".3f",
                     labels={"test_rmse": "Test RMSE (log S)", "model": "Model"})
        st.plotly_chart(fig)

    st.dataframe(summary.round(3), hide_index=True)
else:
    st.info("No results yet. Run task1_training.ipynb to create the results folder.")
