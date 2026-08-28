"""Core RAG system: document loading, embedding, and retrieval."""

files = {
    # Model 1 — Nutrient Deficiency
    "nitrogen.txt":           "Nitrogen",
    "potassium.txt":          "Potassium",
    "phosphorus.txt":         "Phosphorus",
    "iron.txt":               "Iron_Deficiency",
    "nitrogen_potassium.txt": "Nitrogen_Potassium",
    "healthy.txt":            "Healthy",

    # Model 2 — Fruit Disease
    "anthracnose.txt":        "Anthracnose",
    "bacterial_spot.txt":     "Bacterial_Spot",
    "blossom_end_rot.txt":    "Blossom_end_rot",
    "spotted_wilt_virus.txt": "Spotted_wilt_Virus",
    "healthy_tomato.txt":     "Healthy_Tomato",
}
