import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import streamlit as st

BASE = Path(__file__).resolve().parent
ASSETS = BASE / "assets"
GALLERY = ASSETS / "gallery"

st.set_page_config(
    page_title="BAI1033 Group 3 · Waste Sorting Demo",
    page_icon="♻️",
    layout="wide",
)

BLUE, GREEN, GOLD = "#305C96", "#06776F", "#C35829"
plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#12364A",
    "axes.labelcolor": "#234455",
})


def rgb_image(image: Image.Image) -> Image.Image:
    """Match Notebook Section 2.2: EXIF orientation + composite alpha onto white."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, "white")
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return image.convert("RGB")


def preprocess_features(image: Image.Image, side: int = 24) -> np.ndarray:
    """Match Notebook Sections 2.2 & 3.1: BILINEAR 24x24 -> [0,1] -> [-1,1]."""
    rgb = rgb_image(image)
    arr = np.asarray(rgb.resize((side, side), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    x = (2.0 * arr - 1.0).reshape(1, -1)
    return np.ascontiguousarray(x, dtype=np.float32)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def forward_logistic(x: np.ndarray, w: dict) -> np.ndarray:
    return softmax_np(x @ w["w"].T + w["b"])


def forward_mlp(x: np.ndarray, w: dict) -> np.ndarray:
    h = np.maximum(0.0, x @ w["w1"].T + w["b1"])
    return softmax_np(h @ w["w2"].T + w["b2"])


@st.cache_data(show_spinner=False)
def load_assets_bundle(assets_dir: str):
    root = Path(assets_dir)
    notes = []
    meta_path = root / "metadata.json"
    if not meta_path.exists():
        return None, [f"Missing {meta_path}"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    tables = {}
    for name in [
        "baseline_folds.csv",
        "curves.csv",
        "validation.csv",
        "test.csv",
        "recall.csv",
        "test_predictions.csv",
        "cutoffs.csv",
        "clusters.csv",
        "scatter.csv",
    ]:
        p = root / name
        if p.exists():
            tables[name] = pd.read_csv(p)
        else:
            notes.append(f"Missing CSV: {name}")

    weights = {}
    for key, fname in [("logistic", "logistic.npz"), ("network", "network.npz")]:
        p = root / fname
        if not p.exists():
            notes.append(f"Missing {fname}")
            continue
        with np.load(p, allow_pickle=False) as npz:
            weights[key] = {k: npz[k] for k in npz.files}

    return {"meta": meta, "tables": tables, "weights": weights}, notes


bundle, load_notes = load_assets_bundle(str(ASSETS))
if bundle is None:
    st.error("Cannot find assets/metadata.json. Please keep this app in the same folder as assets/.")
    st.stop()

meta = bundle["meta"]
tables = bundle["tables"]
weights = bundle["weights"]
classes = meta["classes"]
winner_name = meta.get("winner", "Dense 128")
baseline_name = meta.get("baseline", "Multinomial logistic regression")

# Sidebar controls
st.sidebar.header("Demo Controls")
cutoff = st.sidebar.slider("Confidence cutoff (human review gate)", 0.0, 0.95, 0.80, 0.05)
st.sidebar.caption("Higher cutoff = fewer auto guesses, more staff checks.")
show_notes = st.sidebar.checkbox("Show asset load diagnostics", value=False)
if show_notes and load_notes:
    st.sidebar.caption("\n".join(load_notes))

# Top KPIs synced to assets
st.title("Can a waste photo guide a sorting decision?")
st.caption("BAI1033 Foundations of Machine Learning · Group 3 (Rubbish Collectors) · Offline Streamlit Audit App")

test_df = tables.get("test.csv")
recall_df = tables.get("recall.csv")
if recall_df is not None and recall_df.columns[0].startswith("Unnamed"):
    recall_df = recall_df.set_index(recall_df.columns[0])

if test_df is not None and {"model", "accuracy", "macro_f1"}.issubset(test_df.columns):
    t_idx = test_df.set_index("model")
    # Guard against KeyError if metadata model names differ from test.csv
    if winner_name in t_idx.index and baseline_name in t_idx.index:
        nn_acc = float(t_idx.loc[winner_name, "accuracy"])
        lr_acc = float(t_idx.loc[baseline_name, "accuracy"])
        nn_f1 = float(t_idx.loc[winner_name, "macro_f1"])
        n_test = int(meta.get("n_test", 3953))
        nn_correct = int(round(nn_acc * n_test))
        lr_correct = int(round(lr_acc * n_test))
        ci_low, ci_high = meta.get("ci_pp", [0.0, 0.0])
        m_nn = np.array(meta["matrices"][winner_name])
        bat_idx = classes.index("battery")
        bat_tp = int(m_nn[bat_idx, bat_idx])
        bat_total = int(m_nn[bat_idx].sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Dense 128 Test Acc", f"{nn_acc:.2%}", f"{(nn_acc - lr_acc) * 100:+.2f} pp vs LR")
        k2.metric("Correct Predictions", f"{nn_correct:,} / {n_test:,}", f"+{nn_correct - lr_correct} vs LR")
        k3.metric("Macro-F1 (Test)", f"{nn_f1:.4f}", f"95% CI: [{ci_low:.2f}, {ci_high:.2f}] pp")
        k4.metric("Battery Recall", f"{bat_tp}/{bat_total}", f"{bat_tp / max(bat_total, 1):.2%} (miss {bat_total - bat_tp})")
    else:
        st.warning("Model names in metadata.json do not match test.csv; skipping top KPI cards.")

tabs = st.tabs([
    "1. Problem & Stakeholder",
    "2. Data",
    "3. Models",
    "4. Diagnosis",
    "5. Insights",
    "6. Recommendation",
])

# 1. Problem & Stakeholder
with tabs[0]:
    st.subheader("1. Problem & Stakeholder")
    st.write(
        "Recycling staff need to decide where an item goes from a photo. Should the camera decide on its own, "
        "suggest a label for a worker to verify, or leave sorting to staff?"
    )
    st.write("Simple takeaway: A photo can help, but it should not replace human checking.")
    st.success(
        "**Stakeholder — SWM Environment's KITARecycle:** A wrong label on **batteries** or mixed waste carries "
        "safety and contamination risks, so overall accuracy alone is not enough to approve automation."
    )
    with st.expander("Why it matters"):
        st.write(
            f"At confidence cutoff `{cutoff:.2f}`, suggestions only appear when the neural network is sufficiently "
            "sure; lower-confidence or high-risk items still require human review."
        )

# 2. Data
with tabs[1]:
    st.subheader("2. Data — Classes & Sample Gallery")
    st.write("Our dataset is not balanced. Clothes have many photos, while batteries have fewer.")
    counts = meta.get("counts", [])
    n_dev = int(meta.get("n_dev", 0))
    n_test = int(meta.get("n_test", 0))
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Images", f"{n_dev + n_test:,}")
    c2.metric("Development Set", f"{n_dev:,}")
    c3.metric("Held-out Test Set", f"{n_test:,}")

    if counts and len(counts) == len(classes):
        fig, ax = plt.subplots(figsize=(8.5, 3.0))
        order = np.argsort(counts)
        ax.barh(np.array(classes)[order], np.array(counts)[order], color=GREEN)
        ax.set(xlabel="Images", title="Class Distribution Across Dataset")
        st.pyplot(fig, width="stretch")

    pick_cls = st.selectbox("Select a class to inspect sample images", classes, index=0, key="data_cls")
    st.caption("We resize photos to 24x24, so small words on labels can get lost.")
    samples_map = meta.get("samples", {})
    sample_files = samples_map.get(pick_cls, [])
    if sample_files:
        cols = st.columns(min(len(sample_files), 6))
        rendered = 0
        for col, fname in zip(cols, sample_files[:6]):
            p = GALLERY / fname
            if p.exists():
                col.image(str(p), caption=pick_cls, width="stretch")
                rendered += 1
        # Surface missing gallery files instead of failing silently
        if rendered == 0:
            st.warning(f"No sample gallery files found for {pick_cls}.")
    else:
        demo_file = GALLERY / meta.get("demo", {}).get(pick_cls, f"demo-{pick_cls}.png")
        if demo_file.exists():
            st.image(str(demo_file), caption=f"Demo: {pick_cls}", width=240)
        else:
            st.warning(f"Missing demo image for {pick_cls}: {demo_file.name}")

# 3. Models
with tabs[2]:
    st.subheader("3. Models — Validation Comparison & Error Audit")
    st.write("Dense 128 beats logistic regression overall, but it still makes mistakes on hard classes like battery and trash.")
    if "validation.csv" in tables:
        st.markdown("**10-Fold Stratified Validation Summary (Mean ± SD)**")
        st.dataframe(tables["validation.csv"], width="stretch")

    chosen_model = st.selectbox(
        "Select a model to inspect confusion matrix and errors",
        [baseline_name, winner_name],
        index=1,
        key="model_pick",
    )

    col_cm, col_rec = st.columns(2)
    with col_cm:
        mat = np.array(meta["matrices"][chosen_model], dtype=float)
        rates = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.5, 4.4))
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        ax.set(
            xticks=range(len(classes)),
            yticks=range(len(classes)),
            xticklabels=classes,
            yticklabels=classes,
            xlabel="Predicted",
            ylabel="Actual",
            title=f"Confusion Matrix · {chosen_model}",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(
                j, i, str(int(v)), ha="center", va="center", fontsize=7,
                color="white" if rates[i, j] > 0.55 else "#12364A",
            )
        st.pyplot(fig, width="stretch")

    with col_rec:
        if recall_df is not None and {baseline_name, winner_name}.issubset(recall_df.columns):
            ordered = recall_df.sort_values(winner_name)
            y_pos = np.arange(len(ordered))
            fig, ax = plt.subplots(figsize=(5.5, 4.4))
            ax.plot([ordered[baseline_name], ordered[winner_name]], [y_pos, y_pos], color="#AFBFCE", lw=2)
            ax.scatter(ordered[baseline_name], y_pos, color=GOLD, marker="D", s=50, label=baseline_name)
            ax.scatter(ordered[winner_name], y_pos, color=GREEN, marker="o", s=50, label=winner_name)
            ax.set_yticks(y_pos)
            ax.set_yticklabels([c.title() for c in ordered.index])
            ax.set(xlim=(0, 1), xlabel="Recall", title="Recall by Category")
            ax.legend(loc="lower right", frameon=False, fontsize=8)
            st.pyplot(fig, width="stretch")

    errors_meta = meta.get("errors", {}).get(chosen_model, {})
    if errors_meta:
        err_cls = st.selectbox("Inspect misclassified examples for actual class", classes, key="err_cls")
        items = errors_meta.get(err_cls, [])
        if items:
            cols = st.columns(len(items))
            for col, (fname, pred_lbl, score) in zip(cols, items):
                p = GALLERY / fname
                if p.exists():
                    col.image(str(p), caption=f"Pred: {pred_lbl} ({score:.2f})", width="stretch")

# 4. Diagnosis
with tabs[3]:
    st.subheader("4. Diagnosis — Training Curves, Regularisation & Cutoffs")
    st.write("Without dropout, training loss drops faster than validation loss, which shows some overfitting. We picked Dense 128 without dropout at epoch 15.")
    curves = tables.get("curves.csv")
    if curves is not None and {"model", "epoch", "val_loss", "val_acc"}.issubset(curves.columns):
        available_models = sorted(curves["model"].unique().tolist())
        selected_models = st.multiselect(
            "Toggle precomputed MLP settings to compare",
            available_models,
            default=[m for m in ["Dense 128", "Dense 128 + dropout"] if m in available_models] or available_models[:2],
        )
        max_ep = int(curves["epoch"].max())
        ep_limit = st.slider("Show up to epoch", 1, max_ep, max_ep)

        sub = curves[(curves["model"].isin(selected_models)) & (curves["epoch"] <= ep_limit)]
        agg = sub.groupby(["model", "epoch"], as_index=False)[["train_loss", "val_loss", "train_acc", "val_acc", "val_f1"]].mean()

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6.2, 3.6))
            for m, df_m in agg.groupby("model"):
                ax.plot(df_m["epoch"], df_m["train_loss"], linestyle="--", alpha=0.65, label=f"{m} (train)")
                ax.plot(df_m["epoch"], df_m["val_loss"], linewidth=2.0, label=f"{m} (val)")
            ax.set(title="Loss Curves", xlabel="Epoch", ylabel="Cross-entropy")
            ax.legend(fontsize=7.5, ncol=2)
            st.pyplot(fig, width="stretch")
        with c2:
            fig, ax = plt.subplots(figsize=(6.2, 3.6))
            for m, df_m in agg.groupby("model"):
                ax.plot(df_m["epoch"], df_m["val_acc"], linewidth=2.0, label=f"{m} (val acc)")
            ax.set(title="Validation Accuracy Curves", xlabel="Epoch", ylabel="Accuracy")
            ax.legend(fontsize=8)
            st.pyplot(fig, width="stretch")

    if "cutoffs.csv" in tables:
        st.markdown("**Score Cutoff Trade-offs (Dense 128)**")
        st.caption("Even at 0.80 cutoff, some wrong battery guesses still pass.")
        st.dataframe(tables["cutoffs.csv"].round(4), hide_index=True, width="stretch")

# 5. Insights
with tabs[4]:
    st.subheader("5. Insights — Exploratory PCA & K-Means Clusters")
    st.write("PCA groups photos mostly by brightness (light vs dark), not by waste type. So clustering alone cannot sort waste.")
    c_ctrl1, c_ctrl2 = st.columns(2)
    selected_k = c_ctrl1.selectbox("Choose number of clusters (k)", ["2", "3", "4", "5"], index=1, key="k_sel")
    space_view = c_ctrl2.radio("Feature space note", ["Raw pixel PCA (15 PCs)", "Hidden-layer sensitivity (reported)"], horizontal=True)

    # Sync reported sensitivity metrics with Notebook Section 4.4
    if space_view == "Hidden-layer sensitivity (reported)":
        st.info("In the notebook sensitivity check, 15 PCs of MLP ReLU hidden features explained 78.39% variance (k=3 ARI 0.0558, purity 0.3296).")

    if "clusters.csv" in tables:
        st.dataframe(tables["clusters.csv"], hide_index=True, width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        scatter_df = tables.get("scatter.csv")
        if scatter_df is not None and {"PC1", "PC2", selected_k}.issubset(scatter_df.columns):
            fig, ax = plt.subplots(figsize=(6.0, 3.8))
            for g, grp in scatter_df.groupby(selected_k):
                ax.scatter(grp["PC1"], grp["PC2"], s=6, alpha=0.45, label=f"Group {int(g) + 1}")
            ax.set(xlabel="PC1", ylabel="PC2", title=f"PC1 vs PC2 (k={selected_k})")
            ax.legend(markerscale=3, fontsize=8)
            st.pyplot(fig, width="stretch")
    with c_right:
        explained = meta.get("explained", [])
        if explained:
            fig, ax = plt.subplots(figsize=(6.0, 3.8))
            ax.bar(range(1, len(explained) + 1), 100 * np.array(explained), color=GREEN)
            ax.set(xlabel="Principal component", ylabel="Variance explained (%)", title="Scree Plot (15 PCs)")
            st.pyplot(fig, width="stretch")

    cluster_items = meta.get("clusters", {}).get(selected_k, [])
    if cluster_items:
        st.markdown(f"**Representative Images Nearest to Each Cluster Centre (k={selected_k})**")
        for g_idx, g_info in enumerate(cluster_items):
            st.caption(f"Group {g_idx + 1} · n={g_info.get('n', '?')} · mean brightness={g_info.get('light', 0.0):.3f}")
            ex_list = g_info.get("examples", [])
            if ex_list:
                cols = st.columns(len(ex_list))
                for col, (fname, lbl) in zip(cols, ex_list):
                    p = GALLERY / fname
                    if p.exists():
                        col.image(str(p), caption=f"Actual: {lbl}", width="stretch")

# 6. Recommendation & Try It
with tabs[5]:
    st.subheader("6. Recommendation & Try It")
    st.success(
        "**Recommendation:** Keep human-in-the-loop review. Use Dense 128 as a suggestion aid with confidence "
        "gating, and do not automate routing for batteries or mixed/unfamiliar items without local trials."
    )
    st.write("Test a demo photo or upload your own below to see how the model scores it.")

    st.markdown("### Try It — Predict Class & Confidence")
    demo_map = meta.get("demo", {})
    source_mode = st.radio("Input source", ["Dataset demo photo", "Upload custom photo"], horizontal=True, key="try_src")

    img_obj = None
    true_label = None
    if source_mode == "Dataset demo photo":
        pick_cls = st.selectbox("Choose demo class", classes, index=0, key="try_cls")
        true_label = pick_cls
        demo_file = GALLERY / demo_map.get(pick_cls, f"demo-{pick_cls}.png")
        if demo_file.exists():
            img_obj = Image.open(demo_file)
        else:
            st.warning(f"Missing demo image for {pick_cls}: {demo_file.name}")
    else:
        uploaded = st.file_uploader("Upload JPG/JPEG/PNG", type=["jpg", "jpeg", "png"], key="try_upload")
        if uploaded is not None:
            img_obj = Image.open(uploaded)

    if img_obj is not None:
        left, right = st.columns([1, 2])
        with left:
            st.image(rgb_image(img_obj), caption=f"Input (true: {true_label})" if true_label else "Input", width=260)
        with right:
            x = preprocess_features(img_obj)
            has_lr = "logistic" in weights and {"w", "b"}.issubset(weights["logistic"].keys())
            has_nn = "network" in weights and {"w1", "b1", "w2", "b2"}.issubset(weights["network"].keys())

            c_lr, c_nn = st.columns(2)
            if has_lr:
                p_lr = forward_logistic(x, weights["logistic"])[0]
                i_lr = int(np.argmax(p_lr))
                c_lr.markdown(f"**{baseline_name}**")
                c_lr.write(f"Top-1: `{classes[i_lr]}` ({p_lr[i_lr]:.2%})")
                c_lr.dataframe(
                    pd.DataFrame({"class": classes, "prob": p_lr}).sort_values("prob", ascending=False).head(5),
                    hide_index=True,
                    width="stretch",
                )
            if has_nn:
                p_nn = forward_mlp(x, weights["network"])[0]
                i_nn = int(np.argmax(p_nn))
                c_nn.markdown(f"**{winner_name}**")
                c_nn.write(f"Top-1: `{classes[i_nn]}` ({p_nn[i_nn]:.2%})")
                if p_nn[i_nn] >= cutoff:
                    st.success(f"Above cutoff ({cutoff:.2f}): suggest `{classes[i_nn]}` — staff still verify.")
                else:
                    st.warning(f"Below cutoff ({cutoff:.2f}): route to manual staff check.")
                c_nn.dataframe(
                    pd.DataFrame({"class": classes, "prob": p_nn}).sort_values("prob", ascending=False).head(5),
                    hide_index=True,
                    width="stretch",
                )

    with st.expander("Weight Integrity Audit"):
        checks = []
        for k, req in [("logistic", {"w", "b", "classes"}), ("network", {"w1", "b1", "w2", "b2", "classes"})]:
            present = k in weights
            keys_ok = present and req.issubset(weights[k].keys())
            finite_ok = keys_ok and all(
                np.isfinite(weights[k][arr_k]).all() for arr_k in req if arr_k != "classes"
            )
            # Compare as string arrays to avoid list vs ndarray/bytes mismatches
            cls_ok = keys_ok and np.array_equal(
                np.asarray(weights[k]["classes"]).astype(str),
                np.asarray(classes).astype(str),
            )
            checks.append({
                "artifact": f"{k}.npz",
                "present": present,
                "keys_ok": keys_ok,
                "finite_ok": finite_ok,
                "classes_match_metadata": cls_ok,
            })
        st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
        st.caption(f"Gallery files present: {len(list(GALLERY.glob('*'))) if GALLERY.exists() else 0}")