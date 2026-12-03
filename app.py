# Run with:  streamlit run app.py
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="ESOL solubility", layout="wide")
st.title("ESOL: water solubility of molecules")

PROPS = ["mol_weight", "h_donors", "rings", "rot_bonds", "psa"]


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


@st.cache_data
def _read_predictions(path, mtime):
    return pd.read_csv(path)


def load_predictions():
    path = "results/predictions.csv"
    if not os.path.exists(path):
        return None
    # mtime in the cache key so a re-run of the notebook is picked up
    return _read_predictions(path, os.path.getmtime(path))


def selected_names_from_event(event) -> list[str]:
    if event is None:
        return []
    selection = getattr(event, "selection", None)
    if selection is None:
        return []
    if hasattr(selection, "get"):
        points = selection.get("points", []) or []
    else:
        points = getattr(selection, "points", []) or []
    names = []
    for pt in points:
        cd = pt.get("customdata") if isinstance(pt, dict) else None
        if isinstance(cd, (list, tuple)) and cd:
            names.append(cd[0])
        elif isinstance(pt, dict) and pt.get("hovertext"):
            names.append(pt["hovertext"])
    return names


df = load_data()
predictions = load_predictions()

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
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("log S against a molecular property")
    prop = st.selectbox("Property", PROPS, key="eda_prop")
    fig = px.scatter(df, x=prop, y="logS", hover_name="name", hover_data=["smiles"], opacity=0.6)
    st.plotly_chart(fig, width="stretch")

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
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Final test error (lower is better)")
        fig = px.bar(summary, x="model", y="test_rmse", text_auto=".3f",
                     labels={"test_rmse": "Test RMSE (log S)", "model": "Model"})
        st.plotly_chart(fig, width="stretch")

    st.dataframe(summary.round(3), hide_index=True)
else:
    st.info("No results yet. Run task1_training.ipynb to create the results folder.")

# 5. Prediction errors (Milestone 2)
st.header("Prediction errors")

if predictions is None:
    st.info(
        "No per-molecule predictions yet. Re-run the improved section of "
        "`task1_training.ipynb` (through the save cell) to create "
        "`results/predictions.csv`."
    )
else:
    model_label = predictions["model"].iloc[0]
    if "seed" in predictions.columns:
        model_label = f"{model_label} (seed {int(predictions['seed'].iloc[0])})"
    st.caption(f"Predictions from best validation run: **{model_label}**")

    split_choice = st.multiselect(
        "Split",
        options=["train", "val", "test"],
        default=["test"],
        help="Test molecules are shown by default (held-out score).",
    )
    view = predictions[predictions["split"].isin(split_choice)].copy() if split_choice else predictions.iloc[0:0].copy()

    if view.empty:
        st.warning("No molecules in the selected split(s).")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Molecules shown", len(view))
        m2.metric("RMSE", f"{(view['error'] ** 2).mean() ** 0.5:.3f}")
        m3.metric("Mean |error|", f"{view['abs_error'].mean():.3f}")

        err_prop = st.selectbox("Colour / x-axis property for error plots", PROPS, key="err_prop")

        # Shared selection: click a point on any chart to focus that molecule
        if "selected_name" not in st.session_state:
            st.session_state.selected_name = None

        def scatter_with_selection(frame, x, y, title, key, color="abs_error", color_label="|error|"):
            fig = px.scatter(
                frame,
                x=x,
                y=y,
                color=color,
                color_continuous_scale="Turbo",
                hover_name="name",
                custom_data=["name", "smiles", "split", "error", "abs_error"],
                labels={color: color_label},
                opacity=0.75,
                title=title,
            )
            fig.update_traces(
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    + f"{x}=%{{x:.3f}}<br>{y}=%{{y:.3f}}<br>"
                    + "split=%{customdata[2]}<br>"
                    + "error=%{customdata[3]:.3f}<br>"
                    + "|error|=%{customdata[4]:.3f}<extra></extra>"
                )
            )
            # Identity line for predicted vs measured (shape = not selectable)
            if x == "measured" and y == "predicted":
                lo = min(frame["measured"].min(), frame["predicted"].min())
                hi = max(frame["measured"].max(), frame["predicted"].max())
                fig.add_shape(
                    type="line", x0=lo, y0=lo, x1=hi, y1=hi,
                    line=dict(color="gray", dash="dash"),
                )
            # Highlight the linked selection
            sel = st.session_state.selected_name
            if sel and sel in set(frame["name"]):
                row = frame.loc[frame["name"] == sel].iloc[0]
                fig.add_trace(go.Scatter(
                    x=[row[x]], y=[row[y]], mode="markers",
                    marker=dict(size=14, color="black", symbol="circle-open", line=dict(width=2)),
                    name="selected", hoverinfo="skip",
                    customdata=[[row["name"], row["smiles"], row["split"],
                                 row["error"], row["abs_error"]]],
                ))
            event = st.plotly_chart(
                fig,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key=key,
            )
            names = selected_names_from_event(event)
            if names:
                st.session_state.selected_name = names[0]
            return event

        c1, c2, c3 = st.columns(3)
        with c1:
            scatter_with_selection(
                view, "measured", "predicted",
                "Predicted vs measured (coloured by |error|)",
                key="scatter_pred_meas",
            )
        with c2:
            scatter_with_selection(
                view, "measured", "error",
                "Error against measured log S",
                key="scatter_err_logs",
                color="abs_error",
                color_label="|error|",
            )
        with c3:
            scatter_with_selection(
                view, err_prop, "error",
                f"Error against {err_prop}",
                key="scatter_err_prop",
                color="abs_error",
                color_label="|error|",
            )

        st.subheader("Selected molecule")
        sel_name = st.session_state.selected_name
        # If nothing clicked yet, default to the largest |error| in the current view
        if sel_name not in set(view["name"]):
            sel_name = view.loc[view["abs_error"].idxmax(), "name"]
            st.session_state.selected_name = sel_name

        selected = view.loc[view["name"] == sel_name]
        if selected.empty:
            selected = view.loc[[view["abs_error"].idxmax()]]
            st.session_state.selected_name = selected.iloc[0]["name"]

        row = selected.iloc[0]
        detail_l, detail_r = st.columns([1, 2])
        with detail_l:
            st.markdown(f"**{row['name']}**")
            st.write(f"Split: `{row['split']}`")
            st.write(f"Measured log S: **{row['measured']:.3f}**")
            st.write(f"Predicted log S: **{row['predicted']:.3f}**")
            st.write(f"Error: **{row['error']:.3f}**  (|error| = {row['abs_error']:.3f})")
            st.code(row["smiles"], language=None)
        with detail_r:
            show_cols = [
                "name", "split", "measured", "predicted", "error", "abs_error",
                "mol_weight", "h_donors", "rings", "rot_bonds", "psa", "smiles",
            ]
            table = view[show_cols].sort_values("abs_error", ascending=False)
            st.dataframe(
                table.round(3),
                hide_index=True,
                width="stretch",
                height=360,
            )
            pick = st.selectbox(
                "Or pick a molecule from the table",
                options=table["name"].tolist(),
                index=table["name"].tolist().index(st.session_state.selected_name)
                if st.session_state.selected_name in table["name"].tolist() else 0,
            )
            if pick != st.session_state.selected_name:
                st.session_state.selected_name = pick
                st.rerun()
