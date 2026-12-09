---
title: FridgeChef
emoji: 🥗
colorFrom: green
colorTo: yellow
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
---

# 🥗 FridgeChef

Snap your fridge. Cook tonight. Waste nothing.

## Purpose
FridgeChef detects the ingredients in a fridge photo (or typed list), ranks recipes by how much you already own, builds a multi-day dinner plan, and outputs a shopping list for only what is missing.

**Value if widespread:** less household food waste, fewer grocery trips, lower food spending, less daily "what do we eat?" mental load.

## Setup (reproducible)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
First run downloads the CLIP model (~600 MB).

Optional LLM chef tips: create a free token at huggingface.co/settings/tokens, then
`export HF_TOKEN=hf_xxx` (the app works without it).

## User guide
1. Upload a fridge photo and/or type ingredients.
2. Correct the detected list in the multiselect (vision is imperfect).
3. Open the top recipes, check what to buy.
4. Pick diet and number of days in the sidebar; download the shopping list.

If detection misses items, lower the confidence slider or add them manually.

## How it works
- **Vision:** CLIP zero-shot classification on the full image plus a 3x3 grid of crops, one label per crop above a confidence threshold.
- **Recipes:** ingredient-overlap ranking over `data/recipes.csv` (staples like salt/oil assumed owned).
- **LLM (optional):** Mistral-7B-Instruct via Hugging Face Inference API for chef tips.

## Data
`data/recipes.csv` is a small hand-written sample so the demo runs out of the box. To scale up, replace it with a Kaggle recipe dataset (e.g. Food.com Recipes and Reviews) mapped to the same columns: `title, ingredients (;-separated), minutes, vegetarian, steps`.

## Citations
- Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision* (CLIP); model `openai/clip-vit-base-patch32` on Hugging Face.
- Hugging Face `transformers`, `huggingface_hub`; Streamlit; PyTorch; pandas; Pillow.
- Mistral AI, `mistralai/Mistral-7B-Instruct-v0.3` (optional).
- Kaggle recipe dataset (if used): add exact title, author and URL here.

## Prompt log (fill in as you go)
| # | Tool | Prompt | What I used it for |
|---|------|--------|--------------------|
| 1 | Claude | "App for daily use, not work" | Chose the idea FridgeChef |
| 2 | Claude | "Fridge chef" | Generated first app skeleton |
