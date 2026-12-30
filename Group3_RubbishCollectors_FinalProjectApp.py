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
    logits = x @ w["w"].T + w["b"]
    return softmax_np(logits)


def forward_mlp(x: np.ndarray, w: dict) -> np.ndarray:
    h = np.maximum(0.0, x @ w["w1"].T + w["b1"])
    logits = h @ w["w2"].T + w["b2"]
    return softmax_np(logits)


@st.cache_data(show_spinner=False)
def load_assets_bundle(assets_dir: str):
    root = Path(assets_dir)
    errors = []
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
            errors.append(f"Optional/missing CSV: {name}")

    weights = {}
    for key, fname in [("logistic", "logistic.npz"), ("network", "network.npz")]:
        p = root / fname
        if not p.exists():
            errors.append(f"Missing {fname}")
            continue
        with np.load(p, allow_pickle=False) as npz:
            weights[key] = {k: npz[k] for k in npz.files}

    return {"meta": meta, "tables": tables, "weights": weights}, errors


bundle, load_notes = load_assets_bundle(str(ASSETS))
if bundle is None:
    st.error("找不到 `assets/metadata.json`，请确认 App 与 `assets/` 在同一目录。")
    st.stop()

meta = bundle["meta"]
tables = bundle["tables"]
weights = bundle["weights"]
classes = meta["classes"]
winner_name = meta.get("winner", "Dense 128")
baseline_name = meta.get("baseline", "Multinomial logistic regression")

# Sidebar controls
st.sidebar.header("Rubric & Demo Controls")
cutoff = st.sidebar.slider("Confidence cutoff (human review gate)", 0.0, 0.95, 0.80, 0.05)
selected_k = st.sidebar.selectbox("PCA K-means clusters (k)", ["2", "3", "4", "5"], index=1)
show_notes = st.sidebar.checkbox("Show asset load diagnostics", value=False)
if show_notes and load_notes:
    st.sidebar.caption("\n".join(load_notes))

# Header KPIs synced strictly to generated assets
st.title("Can a waste photo guide a sorting decision?")
st.caption("BAI1033 Foundations of Machine Learning · Group 3 (Rubbish Collectors) · Offline Streamlit Audit App")

test_df = tables.get("test.csv")
recall_df = tables.get("recall.csv")
if recall_df is not None and recall_df.columns[0].startswith("Unnamed"):
    recall_df = recall_df.set_index(recall_df.columns[0])

if test_df is not None and {"model", "accuracy", "macro_f1"}.issubset(test_df.columns):
    t_idx = test_df.set_index("model")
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

tabs = st.tabs([
    "1. Problem",
    "2. Data",
    "3. Models",
    "4. Diagnosis",
    "5. Insights",
    "6. Recommendation",
])

# Tab 1: Problem & Stakeholder
with tabs[0]:
    st.subheader("1. Problem & Stakeholder — Can a Waste Photo Guide a Sorting Decision?")
    st.write(
        "Manual waste sorting is slow and prone to human fatigue, while missing hazardous items such as "
        "**batteries** creates safety and environmental risks. This project evaluates whether a lightweight "
        "photo classifier can assist sorting teams in real time."
    )
    st.success(
        "**Prospective Stakeholder — SWM Environment's KITARecycle:** "
        "A recycling programme in Malaysia used here as our classroom context to frame who benefits "
        "from automated sorting and how misclassifications affect real-world recycling decisions."
    )
    st.info(
        f"**How to read this demo:** Use the **Confidence cutoff** slider on the left (currently `{cutoff:.2f}`) "
        "to control when the system suggests a class versus routing an item for manual verification."
    )

    test_count = (
        int(np.sum(meta["matrices"][winner_name]))
        if "matrices" in meta and winner_name in meta["matrices"]
        else int(meta.get("n_test", 3953))
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Held-out Test Images", f"{test_count:,}")
    c2.metric("Waste Classes", len(classes))
    c3.metric("Current Review Cutoff", f"{cutoff:.2f}")

# Tab 2: Data
with tabs[1]:
    st.subheader("2. Data — Classes, Gallery & Sample Inspection")
    st.write(
        "We inspect the waste image dataset across all target categories, including EXIF orientation handling "
        "and alpha-channel compositing before resizing to 24x24 RGB features for local inference."
    )

    demo_map = meta.get("demo", {})
    source_mode = st.radio("Image source", ["Dataset demo photo", "Upload custom photo"], horizontal=True, key="data_src")

    img_obj = None
    true_label = None
    if source_mode == "Dataset demo photo":
        pick_cls = st.selectbox("Choose ground-truth class", classes, index=0, key="data_cls")
        true_label = pick_cls
        demo_file = GALLERY / demo_map.get(pick_cls, f"demo-{pick_cls}.png")
        if demo_file.exists():
            img_obj = Image.open(demo_file)
        else:
            st.warning(f"Demo image not found: {demo_file}")
    else:
        uploaded = st.file_uploader("Upload JPG/JPEG/PNG", type=["jpg", "jpeg", "png"], key="data_upload")
        if uploaded is not None:
            img_obj = Image.open(uploaded)

    if img_obj is not None:
        left, right = st.columns([1, 2])
        with left:
            st.image(rgb_image(img_obj), caption=f"Input (true: {true_label})" if true_label else "Input", width=280)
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
                    use_container_width=True,
                )
            if has_nn:
                p_nn = forward_mlp(x, weights["network"])[0]
                i_nn = int(np.argmax(p_nn))
                c_nn.markdown(f"**{winner_name}**")
                c_nn.write(f"Top-1: `{classes[i_nn]}` ({p_nn[i_nn]:.2%})")
                if p_nn[i_nn] >= cutoff:
                    st.success(f"Above cutoff ({cutoff:.2f}): show suggestion `{classes[i_nn]}` — still verify before sorting.")
                else:
                    st.warning(f"Below cutoff ({cutoff:.2f}): route to manual staff check.")
                c_nn.dataframe(
                    pd.DataFrame({"class": classes, "prob": p_nn}).sort_values("prob", ascending=False).head(5),
                    hide_index=True,
                    use_container_width=True,
                )

# Tab 3: Models
with tabs[2]:
    st.subheader("3. Models — 10-Fold Stratified Validation & MLP Tuning")
    st.write(
        "We compare the linear baseline (**Multinomial logistic regression**) against tuned neural architectures "
        "using 10-fold stratified cross-validation before locking the final weights."
    )
    if "validation.csv" in tables:
        st.markdown("**Table 1 · Validation Summary**")
        st.dataframe(tables["validation.csv"], use_container_width=True)

    curves = tables.get("curves.csv")
    if curves is not None and {"model", "fold", "epoch", "val_loss", "val_f1"}.issubset(curves.columns):
        agg = curves.groupby(["model", "epoch"], as_index=False)[["train_loss", "val_loss", "train_acc", "val_acc", "val_f1"]].mean()
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            for m, df_m in agg.groupby("model"):
                ax.plot(df_m["epoch"], df_m["val_loss"], marker="o", markersize=3, label=m)
            ax.set(title="Mean Validation Loss by Epoch", xlabel="Epoch", ylabel="Cross-entropy")
            ax.legend(fontsize=8)
            st.pyplot(fig, clear_figure=True)
        with c2:
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            for m, df_m in agg.groupby("model"):
                ax.plot(df_m["epoch"], df_m["val_f1"], marker="o", markersize=3, label=m)
            ax.set(title="Mean Validation Macro-F1 by Epoch", xlabel="Epoch", ylabel="Macro-F1")
            ax.legend(fontsize=8)
            st.pyplot(fig, clear_figure=True)

    if "baseline_folds.csv" in tables:
        with st.expander("Logistic Regression 10-Fold Log"):
            st.dataframe(tables["baseline_folds.csv"], use_container_width=True)

# Tab 4: Diagnosis
with tabs[3]:
    st.subheader("4. Diagnosis — Held-Out Test Evaluation, Cutoffs & Error Audit")
    st.write(
        "Overall accuracy alone hides category risks. Here we audit per-class recall, confidence cutoff trade-offs, "
        "confusion matrices, and concrete misclassified examples."
    )
    col_a, col_b = st.columns(2)
    with col_a:
        if recall_df is not None and {baseline_name, winner_name}.issubset(recall_df.columns):
            ordered = recall_df.sort_values(winner_name)
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            y_pos = np.arange(len(ordered))
            ax.plot([ordered[baseline_name], ordered[winner_name]], [y_pos, y_pos], color="#AFBFCE", lw=2)
            ax.scatter(ordered[baseline_name], y_pos, color=GOLD, marker="D", s=55, label="Logistic regression")
            ax.scatter(ordered[winner_name], y_pos, color=GREEN, marker="o", s=55, label=winner_name)
            ax.set_yticks(y_pos)
            ax.set_yticklabels([c.title() for c in ordered.index])
            ax.set(xlim=(0, 1), xlabel="Recall", title="Category Recall Dumbbell")
            ax.legend(loc="lower right", frameon=False, fontsize=8)
            st.pyplot(fig, clear_figure=True)
    with col_b:
        if "cutoffs.csv" in tables:
            st.markdown("**Score Cutoff Trade-offs (Dense 128)**")
            st.dataframe(tables["cutoffs.csv"].round(4), hide_index=True, use_container_width=True)

    m_cols = st.columns(2)
    for ax_col, m_name in zip(m_cols, [baseline_name, winner_name]):
        mat = np.array(meta["matrices"][m_name], dtype=float)
        rates = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(3.0, 2.4))
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        ax.set(xticks=range(len(classes)), yticks=range(len(classes)),
               xticklabels=classes, yticklabels=classes,
               xlabel="Predicted", ylabel="Actual", title=f"Confusion: {m_name}")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7.5)
        ax.tick_params(axis="y", labelsize=7.5)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, str(int(v)), ha="center", va="center", fontsize=6.5,
                    color="white" if rates[i, j] > 0.55 else "#12364A")
        ax_col.pyplot(fig, clear_figure=True)

    errors_meta = meta.get("errors", {}).get(winner_name, {})
    if errors_meta:
        err_cls = st.selectbox("Inspect Dense 128 misclassified examples for actual class", classes, key="err_cls")
        items = errors_meta.get(err_cls, [])
        if items:
            cols = st.columns(len(items))
            for col, (fname, pred_lbl, score) in zip(cols, items):
                p = GALLERY / fname
                if p.exists():
                    col.image(str(p), caption=f"Pred: {pred_lbl} ({score:.2f})", use_container_width=True)

# Tab 5: Insights
with tabs[4]:
    st.subheader("5. Insights — Exploratory PCA (15 PCs) & K-Means Clustering")
    st.write(
        "PCA shows that raw pixel brightness and coarse structure dominate early components, so visually similar "
        "materials overlap across clusters rather than separating cleanly by waste category."
    )
    if "clusters.csv" in tables:
        st.dataframe(tables["clusters.csv"], hide_index=True, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        scatter_df = tables.get("scatter.csv")
        if scatter_df is not None and {"PC1", "PC2", selected_k}.issubset(scatter_df.columns):
            fig, ax = plt.subplots(figsize=(6.2, 4.0))
            for g, grp in scatter_df.groupby(selected_k):
                ax.scatter(grp["PC1"], grp["PC2"], s=6, alpha=0.45, label=f"Group {int(g) + 1}")
            ax.set(xlabel="PC1", ylabel="PC2", title=f"PC1 vs PC2 (k={selected_k})")
            ax.legend(markerscale=3, fontsize=8)
            st.pyplot(fig, clear_figure=True)
    with c_right:
        explained = meta.get("explained", [])
        if explained:
            fig, ax = plt.subplots(figsize=(6.2, 4.0))
            ax.bar(range(1, len(explained) + 1), 100 * np.array(explained), color=GREEN)
            ax.set(xlabel="Principal component", ylabel="Variance explained (%)", title="Scree Plot (15 PCs)")
            st.pyplot(fig, clear_figure=True)

# Tab 6: Recommendation
with tabs[5]:
    st.subheader("6. Recommendation & Weight Integrity Audit")
    st.success(
        "**Deployment recommendation:** Keep human-in-the-loop review active. Use Dense 128 as a triage aid "
        "paired with a confidence cutoff and mandatory manual checks for high-risk items like batteries."
    )

    checks = []
    for k, req in [("logistic", {"w", "b", "classes"}), ("network", {"w1", "b1", "w2", "b2", "classes"})]:
        present = k in weights
        keys_ok = present and req.issubset(weights[k].keys())
        finite_ok = keys_ok and all(
            np.isfinite(weights[k][arr_k]).all() for arr_k in req if arr_k != "classes"
        )
        cls_ok = keys_ok and list(weights[k]["classes"]) == classes
        checks.append({
            "artifact": f"{k}.npz",
            "present": present,
            "keys_ok": keys_ok,
            "finite_ok": finite_ok,
            "classes_match_metadata": cls_ok,
        })
    st.dataframe(pd.DataFrame(checks), hide_index=True, use_container_width=True)
    st.caption(f"Gallery files present: {len(list(GALLERY.glob('*'))) if GALLERY.exists() else 0}")