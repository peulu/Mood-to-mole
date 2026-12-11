import numpy as np
import pandas as pd
import joblib
import random
from itertools import combinations
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Molecular Flavor & Netflix Mood API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

bundle = joblib.load("flavor_mood_bundle.joblib")
clf = bundle["clf"]
active_ingrs = bundle["active_ingrs"]
ingr_to_idx = bundle["ingr_to_idx"]
chem_lookup = bundle["chem_lookup"]
chem_neighbors = bundle["chem_neighbors"]
ingr_indian_share = bundle["ingr_indian_share"]
ingr_total_recipes = bundle["ingr_total_recipes"]
G_train = bundle["G_train"]
spectral_normed = bundle["spectral_normed"]
recipes = bundle.get("recipes", [])

df_netflix = pd.read_csv("netflix_titles.csv").dropna(subset=["title", "listed_in", "description"])

GENRE_VECTORS = {
    "thriller": (-0.6, 0.9, -0.7), "horror": (-0.8, 0.95, -0.9), "action": (0.1, 0.9, -0.3),
    "crime": (-0.5, 0.7, -0.5), "mystery": (-0.2, 0.6, -0.1), "sci-fi": (0.1, 0.7, 0.0),
    "comed": (0.9, 0.5, 0.8), "romantic": (0.85, 0.3, 0.9), "family": (0.9, 0.3, 0.95),
    "drama": (-0.2, 0.4, 0.3), "documentar": (0.2, 0.2, 0.4), "anime": (0.4, 0.7, 0.5)
}

USER_MOODS = {
    "Cozy & Comforting": (0.7, 0.2, 0.95),
    "Adrenaline & Thrill": (-0.3, 0.95, -0.5),
    "Bright & Uplifting": (0.95, 0.6, 0.7),
    "Dark & Brooding": (-0.7, 0.65, -0.4),
    "Chill & Nostalgic": (0.6, 0.25, 0.85),
    "Adventurous & Bold": (0.4, 0.85, 0.1)
}

FLAVOR_PROFILES = {
    "Spicy & Fiery": ["chili", "cayenne", "pepper", "timur", "tirphal", "garlic", "ginger", "mustard", "wasabi", "jalapeno", "paprika", "horseradish"],
    "Creamy & Rich": ["butter", "cream", "cheese", "milk", "coconut", "yogurt", "avocado", "egg", "cashew", "olive_oil", "mayonnaise"],
    "Citrusy & Bright": ["lemon", "lime", "orange", "vinegar", "tomato", "kokum", "raw_mango", "tamarind", "mint", "coriander", "basil", "apple"],
    "Smoky & Umami": ["soy_sauce", "mushroom", "bacon", "smoked", "garlic", "onion", "beef", "roasted", "sesame", "cumin", "black_pepper", "worcestershire"],
    "Sweet & Aromatic": ["honey", "sugar", "jaggery", "vanilla", "cinnamon", "cardamom", "chocolate", "pandan_leaf", "saffron", "almond", "berry", "maple"],
    "Herbal & Earthy": ["rosemary", "thyme", "oregano", "kasuri_methi", "parsley", "sage", "turmeric", "lentil", "chickpea", "potato", "spinach", "fennel"]
}

def extract_pair_features(a, b):
    pair = tuple(sorted((a, b)))
    shared_voc = chem_lookup.get(pair, 0.0)
    log_voc = np.log1p(shared_voc)
    ca, cb = chem_neighbors[a], chem_neighbors[b]
    chem_union = len(ca | cb)
    chem_jacc = len(ca & cb) / chem_union if chem_union > 0 else 0.0
    ind_a = ingr_indian_share.get(a, 0) / (ingr_total_recipes.get(a, 0) + 1e-6)
    ind_b = ingr_indian_share.get(b, 0) / (ingr_total_recipes.get(b, 0) + 1e-6)
    indian_synergy = ind_a * ind_b
    na, nb = set(G_train.neighbors(a)), set(G_train.neighbors(b))
    g_union = len(na | nb)
    g_jacc = len(na & nb) / g_union if g_union > 0 else 0.0
    adamic_adar = sum(1.0 / np.log(G_train.degree(z) + 1.1) for z in (na & nb))
    ia, ib = ingr_to_idx[a], ingr_to_idx[b]
    spec_cos = float(np.dot(spectral_normed[ia], spectral_normed[ib]))
    log_freq_prod = np.log1p(ingr_total_recipes.get(a, 0)) + np.log1p(ingr_total_recipes.get(b, 0))
    log_freq_diff = abs(np.log1p(ingr_total_recipes.get(a, 0)) - np.log1p(ingr_total_recipes.get(b, 0)))
    return [shared_voc, log_voc, chem_jacc, indian_synergy, g_jacc, adamic_adar, spec_cos, log_freq_prod, log_freq_diff]

def ingr_to_sensory_vector(ingr):
    sharp_kw = ["chili", "cayenne", "pepper", "timur", "tirphal", "garlic", "mustard", "ginger", "vinegar", "lime", "lemon", "kokum", "chukh", "ajwain"]
    comfort_kw = ["butter", "cream", "cheese", "milk", "coconut", "jaggery", "chocolate", "vanilla", "cardamom", "kasuri_methi", "rice", "potato", "makhana", "honey"]
    bright_kw = ["mango", "berry", "mint", "coriander", "basil", "pandan", "rose", "kewra", "saffron", "orange", "apple", "fennel", "lemon", "lime"]
    arousal = 0.85 if any(k in ingr for k in sharp_kw) else -0.1
    comfort = 0.85 if any(k in ingr for k in comfort_kw) else 0.0
    valence = 0.85 if any(k in ingr for k in bright_kw) else (0.4 if comfort > 0 else -0.2)
    return np.array([valence, arousal, comfort])

INGR_SENSORY = {ing: ingr_to_sensory_vector(ing) for ing in active_ingrs}

CLEAN_RECIPES = [
    (cuisine, [i for i in ingrs if i in ingr_to_idx])
    for cuisine, ingrs in recipes
    if 4 <= len([i for i in ingrs if i in ingr_to_idx]) <= 10
]

def build_steps(sig, flavor_profile, user_mood, novel_pair=None):
    aromatics = [i for i in sig if i in {"garlic", "ginger", "onion", "shallot", "scallion", "celery", "curry_leaf", "leek"}]
    proteins_bases = [i for i in sig if i in {"chicken", "beef", "pork", "shrimp", "fish", "salmon", "tofu", "egg", "rice", "pasta", "noodle", "potato", "lentil", "chickpea", "mushroom", "bread"}]
    finishers = [i for i in sig if i not in aromatics and i not in proteins_bases]
    steps = []
    if aromatics:
        steps.append(f"Build the aromatic foundation by gently sautéing {', '.join(aromatics)} in oil or butter until fragrant.")
    if proteins_bases:
        steps.append(f"Fold in {', '.join(proteins_bases)} and cook over medium heat to absorb the base aromatics.")
    if novel_pair:
        steps.append(f"Experimental Bridge: Introduce the uncharted pairing of {novel_pair[0]} and {novel_pair[1]} together so their shared volatile compounds fuse.")
    if finishers:
        steps.append(f"Finish with {', '.join(finishers)} to dial in the {flavor_profile.lower()} profile for a {user_mood.lower()} vibe.")
    return steps

@app.get("/meta")
def get_meta():
    cuisines = sorted(list({c.title() for c, _ in CLEAN_RECIPES}))
    return {
        "moods": list(USER_MOODS.keys()),
        "flavor_profiles": list(FLAVOR_PROFILES.keys()),
        "cuisines": ["All Global Cuisines"] + cuisines,
        "shows": df_netflix[["title", "listed_in", "description"]].head(600).to_dict(orient="records")
    }

@app.get("/recommend")
def recommend(
    user_mood: str = "Cozy & Comforting",
    show_title: str = "Stranger Things",
    flavor_profile: str = "Spicy & Fiery",
    cuisine_filter: str = "All Global Cuisines",
    surprise_me: bool = False,
    top_k: int = 6
):
    matches = df_netflix[df_netflix["title"].str.contains(show_title, case=False, na=False)]
    show = matches.iloc[0] if len(matches) > 0 else df_netflix.iloc[0]

    text = (show["listed_in"] + " " + show["description"]).lower()
    show_vec = np.zeros(3)
    hits = 0
    for kw, coords in GENRE_VECTORS.items():
        if kw in text:
            show_vec += np.array(coords)
            hits += 1
    show_vec /= max(hits, 1)

    explicit_vec = np.array(USER_MOODS.get(user_mood, (0.5, 0.5, 0.5)))
    target_mood_vec = 0.5 * explicit_vec + 0.5 * show_vec

    target_flavors = FLAVOR_PROFILES.get(flavor_profile, [])
    ingr_scores = {}
    for ing in active_ingrs:
        s_vec = INGR_SENSORY[ing]
        cos_sim = float(np.dot(target_mood_vec, s_vec) / ((np.linalg.norm(target_mood_vec) * np.linalg.norm(s_vec)) + 1e-8))
        mood_align = (cos_sim + 1) / 2
        flavor_bonus = 0.35 if any(k in ing for k in target_flavors) else 0.0
        ingr_scores[ing] = mood_align + flavor_bonus

    # SURPRISE ME MODE: Mine high-probability False Positive pairs (never seen together in 56k recipes)
    if surprise_me:
        top_mood_ingrs = sorted(active_ingrs, key=lambda x: ingr_scores[x], reverse=True)[:45]
        anchor_ingrs = [i for i in top_mood_ingrs if any(k in i for k in target_flavors)][:12] or top_mood_ingrs[:10]

        fp_candidates = []
        for a in anchor_ingrs:
            for b in top_mood_ingrs:
                if a >= b or G_train.has_edge(a, b):
                    continue
                feats = extract_pair_features(a, b)
                if feats[0] < 1:  # Must share at least 1 real volatile chemical compound
                    continue
                fp_candidates.append((a, b, feats))

        if fp_candidates:
            X_fp = np.array([x[2] for x in fp_candidates], dtype=np.float32)
            fp_probs = clf.predict_proba(X_fp)[:, 1]
            scored_fps = [
                (prob, a, b, int(feats[0]))
                for (a, b, feats), prob in zip(fp_candidates, fp_probs)
                if prob >= 0.65
            ]
            scored_fps.sort(key=lambda x: x[0], reverse=True)
            random.shuffle(scored_fps[:15])  # Add fresh variety on every Surprise Me click

            fusion_dishes = []
            for prob, a, b, shared_vocs in scored_fps[:top_k]:
                # Anchor into a real corpus dish containing ingredient 'a', and inject novel partner 'b'
                base_matches = [
                    (c, ingrs) for c, ingrs in CLEAN_RECIPES
                    if a in ingrs and b not in ingrs and (cuisine_filter == "All Global Cuisines" or c.title() == cuisine_filter)
                ]
                if base_matches:
                    cuisine, base_ingrs = random.choice(base_matches[:20])
                    fused_ingrs = sorted(list(set(base_ingrs[:5] + [a, b])))
                else:
                    cuisine = "Experimental Molecular"
                    bridge_ingrs = [x for x in top_mood_ingrs if x not in (a, b)][:3]
                    fused_ingrs = sorted([a, b] + bridge_ingrs)

                mood_pct = min(1.0, float(np.mean([ingr_scores[i] for i in fused_ingrs])) / 1.15)
                overall_match = round(0.50 * float(prob) + 0.50 * mood_pct, 3)

                fusion_dishes.append({
                    "dish_title": f"Experimental {a.replace('_', ' ').title()} × {b.replace('_', ' ').title()} Fusion",
                    "cuisine": f"{cuisine.title()} · Novel Fusion",
                    "is_experimental_fp": True,
                    "overall_match": overall_match,
                    "ml_cohesion": round(float(prob), 3),
                    "mood_alignment": round(mood_pct, 3),
                    "total_shared_vocs": shared_vocs,
                    "strongest_molecular_pair": f"UNCHARTED PAIR: {a} + {b} ({prob:.2f} ML prob, {shared_vocs} shared VOCs, 0 historical recipes)",
                    "ingredients": fused_ingrs,
                    "key_flavor_notes": [a, b],
                    "steps": build_steps(fused_ingrs, flavor_profile, user_mood, novel_pair=(a, b))
                })

            fusion_dishes.sort(key=lambda x: x["overall_match"], reverse=True)
            return {
                "mode": "surprise_me_false_positives",
                "user_mood": user_mood,
                "flavor_profile": flavor_profile,
                "show": {"title": show["title"], "genres": show["listed_in"], "description": show["description"]},
                "blended_mood_vector": {
                    "valence": round(float(target_mood_vec[0]), 2),
                    "arousal": round(float(target_mood_vec[1]), 2),
                    "comfort": round(float(target_mood_vec[2]), 2)
                },
                "recommended_recipes": fusion_dishes
            }

    # STANDARD MODE: Classic Global Corpus Recipes
    candidate_recipes = [
        (c, ingrs) for c, ingrs in CLEAN_RECIPES
        if cuisine_filter == "All Global Cuisines" or c.title() == cuisine_filter
    ]

    prelim = []
    for cuisine, ingrs in candidate_recipes:
        flavor_hits = [i for i in ingrs if any(k in i for k in target_flavors)]
        if not flavor_hits:
            continue
        avg_mood_flavor = float(np.mean([ingr_scores[i] for i in ingrs]))
        prelim.append((avg_mood_flavor, cuisine, ingrs, flavor_hits))

    prelim.sort(key=lambda x: x[0], reverse=True)

    final_dishes = []
    seen_sets = set()
    for base_score, cuisine, ingrs, flavor_hits in prelim[:120]:
        sig = tuple(sorted(ingrs))
        if sig in seen_sets:
            continue
        seen_sets.add(sig)

        pairs = list(combinations(sig, 2))
        feats = np.array([extract_pair_features(a, b) for a, b in pairs], dtype=np.float32)
        probs = clf.predict_proba(feats)[:, 1]
        vocs = [int(f[0]) for f in feats]

        ml_cohesion = float(np.mean(probs))
        best_pair_idx = int(np.argmax(probs))
        best_pair = pairs[best_pair_idx]
        total_vocs = int(sum(vocs))

        mood_pct = min(1.0, base_score / 1.15)
        overall_match = round(0.45 * ml_cohesion + 0.55 * mood_pct, 3)

        dish_title = f"{cuisine.title()} {' & '.join([x.replace('_', ' ').title() for x in flavor_hits[:2]])} Bowl" if len(flavor_hits) >= 2 else f"{cuisine.title()} {flavor_hits[0].replace('_', ' ').title()} Special"

        final_dishes.append({
            "dish_title": dish_title,
            "cuisine": cuisine.title(),
            "is_experimental_fp": False,
            "overall_match": overall_match,
            "ml_cohesion": round(ml_cohesion, 3),
            "mood_alignment": round(mood_pct, 3),
            "total_shared_vocs": total_vocs,
            "strongest_molecular_pair": f"{best_pair[0]} + {best_pair[1]} ({probs[best_pair_idx]:.2f} prob, {vocs[best_pair_idx]} VOCs)",
            "ingredients": list(sig),
            "key_flavor_notes": flavor_hits,
            "steps": build_steps(sig, flavor_profile, user_mood)
        })

    final_dishes.sort(key=lambda x: x["overall_match"], reverse=True)
    return {
        "mode": "classic_corpus",
        "user_mood": user_mood,
        "flavor_profile": flavor_profile,
        "show": {"title": show["title"], "genres": show["listed_in"], "description": show["description"]},
        "blended_mood_vector": {
            "valence": round(float(target_mood_vec[0]), 2),
            "arousal": round(float(target_mood_vec[1]), 2),
            "comfort": round(float(target_mood_vec[2]), 2)
        },
        "recommended_recipes": final_dishes[:top_k]
    }
