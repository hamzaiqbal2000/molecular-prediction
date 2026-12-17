# Run with:  streamlit run app.py
import glob
import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="ESOL solubility", layout="wide")
st.title("ESOL: water solubility of molecules")

PROPS = ["mol_weight", "h_donors", "rings", "rot_bonds", "psa"]
EXPLAIN_DIR = "results/explain"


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


@st.cache_data
def _read_json(path, mtime):
    with open(path) as handle:
        return json.load(handle)


def available_explainers():
    # every explainer saves <prefix>_molecules.csv, <prefix>_atoms.csv and <prefix>_settings.json
    found = {}
    for path in sorted(glob.glob(f"{EXPLAIN_DIR}/*_molecules.csv")):
        prefix = os.path.basename(path)[: -len("_molecules.csv")]
        needed = [f"{EXPLAIN_DIR}/{prefix}_atoms.csv", f"{EXPLAIN_DIR}/{prefix}_settings.json"]
        if all(os.path.exists(p) for p in needed):
            settings = _read_json(needed[1], os.path.getmtime(needed[1]))
            found[prefix] = settings.get("explainer", prefix)
    return found


def load_explanations(prefix):
    paths = [f"{EXPLAIN_DIR}/{prefix}_{name}" for name in ("molecules.csv", "atoms.csv", "settings.json")]
    molecules = _read_predictions(paths[0], os.path.getmtime(paths[0]))
    atoms = _read_predictions(paths[1], os.path.getmtime(paths[1]))
    settings = _read_json(paths[2], os.path.getmtime(paths[2]))
    return molecules, atoms, settings


def load_stability(prefix):
    # optional: written by the second-criterion section of the notebook
    path = f"{EXPLAIN_DIR}/{prefix}_stability.csv"
    if not os.path.exists(path):
        return None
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


def clicked_row(key):
    # row index of the point that is selected in the chart with this key (None if nothing is selected)
    try:
        points = st.session_state[key]["selection"]["points"]
        return int(points[0]["customdata"][0])
    except (KeyError, IndexError, TypeError):
        return None


def render_predictions():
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


def render_explainers():
    found = available_explainers()
    if not found:
        st.info("No explanations yet. Run `task2_gnnexplainer.ipynb` to create `results/explain/`.")
        return

    prefix = next(iter(found))
    molecules, atoms, settings = load_explanations(prefix)
    stability = load_stability(prefix)

    split = settings["split"]
    fid = settings["fidelity"]
    percent = round(100 * fid["fraction"])
    min_atoms = fid["min_atoms"]
    residual_warning = settings.get("residual_warning", 0.1)
    seeds = settings.get("stability", {}).get("seeds", [])

    split_choice = st.multiselect(
        "Split",
        options=list(split["sizes"]),
        default=["test"],
        help="Test molecules are shown by default.",
        key="explain_split",
    )
    view = molecules[molecules["split"].isin(split_choice)].copy()
    scored = view[(view["n_atoms"] >= min_atoms) & view["fid_plus"].notna()]
    if stability is not None:
        # the stability run only covers part of the molecules, so the columns can be empty
        scored = scored.merge(stability.drop(columns="n_atoms"), on="row_index", how="left")

    if scored.empty:
        st.warning("No molecules in the selected split(s).")
        return

    left_out = len(view) - len(scored)

    m1, m2, m3 = st.columns(3)
    m1.metric("Molecules shown", len(scored),
              help=f"{left_out} left out (fewer than {min_atoms} atoms)" if left_out else None)
    m2.metric("Mean Fidelity+", f"{scored['fid_plus'].mean():.3f}",
              delta=f"{scored['fid_plus'].mean() - scored['fid_plus_random'].mean():+.3f} vs random",
              help="Larger is better.")
    m3.metric("Mean Fidelity−", f"{scored['fid_minus'].mean():.3f}",
              delta=f"{scored['fid_minus'].mean() - scored['fid_minus_random'].mean():+.3f} vs random",
              delta_color="inverse", help="Smaller is better.")

    not_kept = int((scored["mask_residual"] > residual_warning).sum())
    if not_kept:
        st.caption(f"For {not_kept} of the molecules shown the mask does not keep the prediction "
                   f"(mask residual above {residual_warning} log S). Their atom scores should not be read.")

    # Shared selection, kept in the select box below (key "explain_pick", value = row index).
    # Clicks are read here, before the charts are drawn: the black ring moves with the selection,
    # which makes Streamlit treat the chart as a new one and forget the click.
    table = scored.sort_values("abs_error", ascending=False)
    names = {int(i): name for i, name in zip(table["row_index"], table["name"])}
    if st.session_state.get("explain_pick") not in names:
        st.session_state["explain_pick"] = next(iter(names))   # largest |error| in the view
    seen = st.session_state.setdefault("explain_seen", {})
    for chart_key in ("explain_fid_plus", "explain_fid_minus", "explain_err", "explain_stability"):
        clicked = clicked_row(chart_key)
        if clicked is not None and clicked != seen.get(chart_key) and clicked in names:
            st.session_state["explain_pick"] = clicked
        seen[chart_key] = clicked
    selected_row = st.session_state["explain_pick"]

    def scatter_with_selection(frame, x, y, title, key, labels, diagonal=False, guides=None):
        fig = px.scatter(
            frame, x=x, y=y,
            color="abs_error",
            color_continuous_scale="Turbo",
            custom_data=["row_index", "name", "split", "abs_error"],
            labels={"abs_error": "|error|", **labels},
            opacity=0.75,
            title=title,
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                + f"{labels[x]}=%{{x:.3f}}<br>{labels[y]}=%{{y:.3f}}<br>"
                + "split=%{customdata[2]}<br>"
                + "|error|=%{customdata[3]:.3f}<extra></extra>"
            )
        )
        if diagonal:
            hi = max(frame[x].max(), frame[y].max())
            fig.add_shape(type="line", x0=0, y0=0, x1=hi, y1=hi, line=dict(color="gray", dash="dash"))
        for axis, value in (guides or {}).items():
            # drawn in data coordinates on purpose: add_vline / add_hline place the line against the
            # paper, and Streamlit then redraws the whole chart on every rerun instead of reusing it
            span = (dict(x0=value, x1=value, y0=frame[y].min(), y1=frame[y].max()) if axis == "x"
                    else dict(x0=frame[x].min(), x1=frame[x].max(), y0=value, y1=value))
            fig.add_shape(type="line", line=dict(color="gray", dash="dash"), **span)
        if selected_row in set(frame["row_index"]):
            row = frame.loc[frame["row_index"] == selected_row].iloc[0]
            fig.add_trace(go.Scatter(
                x=[row[x]], y=[row[y]], mode="markers",
                marker=dict(size=14, color="black", symbol="circle-open", line=dict(width=2)),
                name="selected", hoverinfo="skip", showlegend=False,
                customdata=[[row["row_index"], row["name"], row["split"], row["abs_error"]]],
            ))
        st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key=key)

    st.subheader("Fidelity against random atoms")
    c1, c2 = st.columns(2)
    with c1:
        scatter_with_selection(
            scored, "fid_plus_random", "fid_plus",
            "Fidelity+ (above the line = better than random)",
            key="explain_fid_plus",
            labels={"fid_plus_random": "random atoms", "fid_plus": "Fidelity+"},
            diagonal=True,
        )
    with c2:
        scatter_with_selection(
            scored, "fid_minus_random", "fid_minus",
            "Fidelity− (below the line = better than random)",
            key="explain_fid_minus",
            labels={"fid_minus_random": "random atoms", "fid_minus": "Fidelity−"},
            diagonal=True,
        )

    if stability is not None and scored["rank_agreement"].notna().any():
        stab = scored[scored["rank_agreement"].notna()]
        rank_chance = stab["rank_chance"].mean()
        overlap_chance = stab["top_overlap_chance"].mean()

        st.subheader("Repeated-run stability", help=f"""
GNNExplainer **learns** its mask from random starting values, so two runs need not agree.
The masks of {len(stab)} molecules were learned again with the seeds {seeds}, everything else unchanged.

- **Rank agreement** asks whether the runs put the atoms in the same order.
- **Overlap** asks whether the runs would hand the same atoms to the fidelity test.
- The dashed lines are what uniform random scores give, so they mark agreement by chance.

Points far above the horizontal line but left of the vertical one are molecules where the
broad ranking is reproducible while the exact selection of top atoms is not.
""")
        s1, s2, s3 = st.columns(3)
        s1.metric("Rank agreement", f"{stab['rank_agreement'].mean():.3f}",
                  delta=f"{stab['rank_agreement'].mean() - rank_chance:+.3f} vs chance",
                  help="Mean rank correlation of the atom scores between two runs. Larger is better.")
        s2.metric(f"Overlap of the top {percent}% atoms", f"{stab['top_overlap'].mean():.3f}",
                  delta=f"{stab['top_overlap'].mean() - overlap_chance:+.3f} vs chance",
                  help="How often two runs select the same atoms for the fidelity test. Larger is better.")
        s3.metric("Fidelity+ spread over the seeds", f"{stab['fid_plus_sd'].mean():.3f}",
                  help="Standard deviation of Fidelity+ across the seeds, in log S. Smaller is better.")

        stab_l, _ = st.columns([1, 1])
        with stab_l:
            scatter_with_selection(
                stab, "top_overlap", "rank_agreement",
                "Agreement between two runs (dashed = unrelated scores)",
                key="explain_stability",
                labels={"top_overlap": f"overlap of the top {percent}% atoms",
                        "rank_agreement": "rank agreement"},
                guides={"x": overlap_chance, "y": rank_chance},
            )

    st.subheader("Prediction error against the explanation")
    y_names = {"fid_plus": "Fidelity+", "fid_minus": "Fidelity−"}
    left, right = st.columns([1, 1])
    with left:
        y_choice = st.radio("Compare the error with", list(y_names), format_func=y_names.get,
                            horizontal=True, key="explain_y")
        scatter_with_selection(
            scored, "abs_error", y_choice,
            f"{y_names[y_choice]} against |error| (click a point to select)",
            key="explain_err",
            labels={"abs_error": "|error|", y_choice: y_names[y_choice]},
        )
    with right:
        show_cols = ["name", "split", "n_atoms", "measured", "predicted", "error", "abs_error",
                     "fid_plus", "fid_plus_random", "fid_minus", "fid_minus_random", "mask_residual"]
        if stability is not None:
            show_cols += ["rank_agreement", "top_overlap"]
        st.dataframe(table[show_cols].round(3), hide_index=True, width="stretch", height=420)

    st.selectbox("Or pick an explained molecule from the table", options=list(names),
                 format_func=names.get, key="explain_pick")

    st.subheader("Selected molecule")
    row = scored.loc[scored["row_index"] == selected_row].iloc[0]
    detail_l, detail_r = st.columns([1, 2])
    with detail_l:
        st.markdown(f"**{row['name']}**")
        svg_path = f"{EXPLAIN_DIR}/svg/{prefix}_{int(row['row_index'])}.svg"
        if os.path.exists(svg_path):
            st.image(svg_path)
            st.caption("Colour = atom score, from light yellow (0) to dark red (1), same scale for all "
                       "molecules. The small numbers are the atom indices from the table.")
        else:
            st.caption("No drawing saved for this molecule (only validation and test molecules are drawn).")
        st.code(row["smiles"], language=None)
    with detail_r:
        st.write(f"Split: `{row['split']}`, {int(row['n_atoms'])} atoms, "
                 f"top {percent}% = {int(row['n_selected'])} atom(s)")
        st.write(f"Measured log S: **{row['measured']:.3f}**, predicted: **{row['predicted']:.3f}**, "
                 f"error: **{row['error']:+.3f}**")
        if row["mask_residual"] > residual_warning:
            st.warning(f"The mask does not keep the prediction of this molecule (it is {row['mask_residual']:.2f} "
                       "log S away), so the atom scores below should not be read.")
        st.write(f"Fidelity+: **{row['fid_plus']:.3f}** (random atoms: {row['fid_plus_random']:.3f}), "
                 f"prediction changes by {row['fid_plus_signed']:+.3f} when the top atoms are masked")
        st.write(f"Fidelity−: **{row['fid_minus']:.3f}** (random atoms: {row['fid_minus_random']:.3f}), "
                 f"prediction changes by {row['fid_minus_signed']:+.3f} when only the top atoms are kept")
        if stability is not None and pd.notna(row.get("rank_agreement")):
            st.write(f"Over the seeds {seeds}: rank agreement **{row['rank_agreement']:.3f}** "
                     f"(chance {row['rank_chance']:+.3f}), overlap of the top atoms "
                     f"**{row['top_overlap']:.3f}** (chance {row['top_overlap_chance']:.3f}), "
                     f"Fidelity+ {row['fid_plus_mean']:.3f} ± {row['fid_plus_sd']:.3f} log S")

        atom_cols = ["atom_idx", "element", "n_hydrogens", "formal_charge", "score", "in_top20",
                     "element_score", "hydrogen_score", "charge_score"]
        atom_table = atoms.loc[atoms["row_index"] == row["row_index"], atom_cols]
        atom_table = atom_table.dropna(axis=1, how="all").sort_values("score", ascending=False)
        st.dataframe(
            atom_table.round(3),
            hide_index=True,
            width="stretch",
            height=360,
            column_config={
                "score": st.column_config.ProgressColumn("score", min_value=0.0, max_value=1.0, format="%.3f"),
                "in_top20": st.column_config.CheckboxColumn(f"top {percent}%"),
            },
        )


tab_predictions, tab_explainers = st.tabs(["Predictions", "Explainers"])
with tab_predictions:
    render_predictions()
with tab_explainers:
    render_explainers()
