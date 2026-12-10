"""FridgeChef: fridge photo -> ingredients -> recipes, weekly plan, shopping list.

Run: streamlit run app.py
Models: CLIP (openai/clip-vit-base-patch32) via Hugging Face transformers.
Optional LLM chef tips: set HF_TOKEN (Hugging Face Inference API).
"""
import os

import pandas as pd
import streamlit as st
from PIL import Image
from transformers import pipeline

INGREDIENTS = [
    "tomato", "onion", "garlic", "potato", "carrot", "bell pepper", "cucumber",
    "lettuce", "spinach", "broccoli", "zucchini", "mushroom", "lemon", "apple",
    "banana", "egg", "milk", "cheese", "butter", "yogurt", "chicken", "beef",
    "fish", "rice", "pasta", "bread", "tofu", "chickpeas", "beans", "corn",
    "eggplant", "cauliflower", "orange", "avocado", "olives",
]
STAPLES = {"salt", "pepper", "oil", "water", "sugar", "flour"}  # assumed at home
CLIP_MODEL = "openai/clip-vit-base-patch32"
LLM_MODEL = os.getenv("LLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")


@st.cache_resource(show_spinner="Loading vision model (first run only)...")
def load_clip():
    return pipeline("zero-shot-image-classification", model=CLIP_MODEL)


from pathlib import Path

@st.cache_data
def load_recipes(path="recipes.csv"):
    csv_path = next(
        (p for p in [Path(path), Path("recipes.csv"), Path("data/recipes.csv")] if p.exists()),
        None,
    )
    if csv_path is None:
        raise FileNotFoundError(
            f"Could not find recipes.csv. Files in repo root: {[p.name for p in Path('.').iterdir()]}"
        )

    df = pd.read_csv(
        csv_path,
        sep=None,
        engine="python",
        on_bad_lines="skip",
    )
    df["ingredient_set"] = df["ingredients"].fillna("").apply(
        lambda s: {i.strip().lower() for i in str(s).split(";")} - STAPLES
    )
    return df


def tiles(img, n=3):
    """Yield the full image plus an n x n grid of crops (fridge = many items)."""
    w, h = img.size
    yield img
    for i in range(n):
        for j in range(n):
            yield img.crop((j * w // n, i * h // n, (j + 1) * w // n, (i + 1) * h // n))


def detect_ingredients(img, threshold):
    clf = load_clip()
    labels = [f"a photo of {x}" for x in INGREDIENTS]
    found = {}
    for t in tiles(img):
        top = clf(t, candidate_labels=labels)[0]
        if top["score"] >= threshold:
            name = top["label"].replace("a photo of ", "")
            found[name] = max(found.get(name, 0), top["score"])
    return found


def rank_recipes(df, have, diet):
    rows = []
    for _, r in df.iterrows():
        if diet == "Vegetarian" and not r["vegetarian"]:
            continue
        need = r["ingredient_set"]
        used = need & have
        missing = need - have
        rows.append({
            "title": r["title"], "minutes": r["minutes"],
            "coverage": len(used) / len(need), "used": sorted(used),
            "missing": sorted(missing), "steps": r["steps"],
        })
    return sorted(rows, key=lambda x: (-x["coverage"], x["minutes"]))


def chef_tip(title, have):
    token = os.getenv("HF_TOKEN")
    if not token:
        return None
    try:
        from huggingface_hub import InferenceClient
        client = InferenceClient(model=LLM_MODEL, token=token)
        out = client.chat_completion(
            messages=[{"role": "user", "content":
                       f"In 2 short sentences, give a chef tip to make '{title}' "
                       f"tastier using only: {', '.join(sorted(have))}."}],
            max_tokens=120,
        )
        return out.choices[0].message.content
    except Exception as e:  # network / quota: app must still work
        return f"(LLM unavailable: {e})"


st.set_page_config(page_title="FridgeChef", page_icon="🥗", layout="wide")
st.title("🥗 FridgeChef")
st.caption("Snap your fridge. Cook tonight. Waste nothing.")

with st.sidebar:
    diet = st.radio("Diet", ["Any", "Vegetarian"])
    threshold = st.slider("Detection confidence", 0.10, 0.80, 0.30, 0.05)
    days = st.slider("Days to plan", 1, 7, 5)

photo = st.file_uploader("Fridge photo", type=["jpg", "jpeg", "png"])
typed = st.text_input("Or add ingredients manually (comma-separated)", "")

have = set()
if photo:
    img = Image.open(photo).convert("RGB")
    st.image(img, width=360)
    with st.spinner("Detecting ingredients..."):
        detected = detect_ingredients(img, threshold)
    have |= set(detected)
if typed:
    have |= {x.strip().lower() for x in typed.split(",") if x.strip()}

if have:
    have = set(st.multiselect("Detected ingredients (edit if needed)",
                              sorted(set(INGREDIENTS) | have), default=sorted(have)))
    ranked = rank_recipes(load_recipes(), have, diet)

    st.subheader("Top recipes")
    for r in ranked[:3]:
        with st.expander(f"{r['title']} - {r['coverage']:.0%} in your fridge, {r['minutes']} min"):
            st.write("**Uses:**", ", ".join(r["used"]) or "-")
            st.write("**To buy:**", ", ".join(r["missing"]) or "nothing!")
            st.write(r["steps"])
            tip = chef_tip(r["title"], have)
            if tip:
                st.info(tip)

    st.subheader(f"{days}-day plan")
    plan = ranked[:days]
    st.table(pd.DataFrame({
        "Day": [f"Day {i + 1}" for i in range(len(plan))],
        "Dinner": [p["title"] for p in plan],
        "Ingredients to buy": [", ".join(p["missing"]) or "-" for p in plan],
    }))

    shopping = sorted({m for p in plan for m in p["missing"]})
    st.subheader("Shopping list")
    st.write(", ".join(shopping) if shopping else "You have everything!")
    st.download_button("Download list", "\n".join(shopping), "shopping_list.txt")
else:
    st.info("Upload a photo or type some ingredients to start.")
