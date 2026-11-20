# Run with:  streamlit run app.py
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

# 4. The table
st.subheader("Data")
st.dataframe(df)
