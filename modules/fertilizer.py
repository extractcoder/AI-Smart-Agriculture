
def fertilizer_guidance(crop, n, p, k):
    """Educational nutrient-gap rules; not a dose calculator or lab prescription."""
    targets = {
        "rice": (80, 40, 40), "maize": (100, 50, 50), "wheat": (90, 45, 40),
        "cotton": (80, 40, 40), "sugarcane": (120, 60, 60), "potato": (100, 60, 100),
        "tomato": (100, 50, 80), "chickpea": (20, 40, 20), "banana": (100, 50, 100),
        "mungbean": (20, 40, 20), "groundnut": (20, 40, 40), "mustard": (60, 40, 20),
    }
    target = targets.get(crop.lower(), (60, 40, 40))
    names = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"]
    current = [n, p, k]
    gaps = [max(0, t-v) for t, v in zip(target, current)]
    low = [names[i] for i,g in enumerate(gaps) if g > 0]
    if not low:
        message = "Entered N-P-K values meet or exceed this illustrative reference profile. Do not add fertilizer solely from this screen."
    else:
        message = "Potential nutrient gaps to discuss with a local agriculture officer: " + ", ".join(low) + "."
    return {"reference": dict(zip(names, target)), "entered": dict(zip(names, current)),
            "potential_gaps": low, "message": message,
            "caution": "Illustrative screening only. Values are not fertilizer rates. Confirm with a soil test and local crop-specific recommendations."}
