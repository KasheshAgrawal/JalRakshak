"""
JalRakshak - AI Water Complaint Classifier & Conservation Advisor
Uses TF-IDF and Logistic Regression (scikit-learn) on a small,
readable classroom dataset aligned with UN SDG 6 (Clean Water and Sanitation).
"""

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

# Expanded sample dataset for a classroom/demo prototype (12 examples per category).
examples = [
    # Leakage
    ("water is leaking from a broken pipe", "Leakage"),
    ("pipe burst and water is flowing onto the road", "Leakage"),
    ("tap is dripping continuously", "Leakage"),
    ("pipeline has a crack and water is wasted", "Leakage"),
    ("underground water main is leaking near the gate", "Leakage"),
    ("overhead tank is overflowing since morning", "Leakage"),
    ("public standpost tap is broken and gushing water", "Leakage"),
    ("water meter joint is leaking heavily in our building", "Leakage"),
    ("continuous leakage from the street valve wastes clean water", "Leakage"),
    ("hose pipe and supply line burst near the park", "Leakage"),
    ("clean drinking water is leaking into the roadside gutter", "Leakage"),
    ("toilet flush valve is leaking water all day", "Leakage"),

    # Water Quality
    ("brown dirty water is coming from the tap", "Water Quality"),
    ("drinking water has a bad smell", "Water Quality"),
    ("water looks muddy and has particles", "Water Quality"),
    ("water tastes strange and is discoloured", "Water Quality"),
    ("tap water smells strongly of chlorine and chemicals", "Water Quality"),
    ("yellowish oily film is floating on drinking water", "Water Quality"),
    ("cloudy white water coming from kitchen faucet", "Water Quality"),
    ("rusty contaminated water after pipe repair work", "Water Quality"),
    ("people fell sick after drinking local tap water", "Water Quality"),
    ("worms and debris seen in municipal water supply", "Water Quality"),
    ("water smells like sewage and is unsafe to drink", "Water Quality"),
    ("algae and foul odour in the storage tank water", "Water Quality"),

    # Water Shortage
    ("there is no water supply in our area", "Water Shortage"),
    ("our building has not received water for two days", "Water Shortage"),
    ("water pressure is very low", "Water Shortage"),
    ("the water tanker has not arrived", "Water Shortage"),
    ("no drinking water supply since yesterday morning", "Water Shortage"),
    ("water comes for only ten minutes in our locality", "Water Shortage"),
    ("dry taps on upper floors due to low pressure", "Water Shortage"),
    ("severe water scarcity in our colony for three days", "Water Shortage"),
    ("scheduled morning water supply was skipped again", "Water Shortage"),
    ("hand pump has dried up and groundwater level dropped", "Water Shortage"),
    ("residents waiting for emergency water tanker", "Water Shortage"),
    ("irregular water timing makes it hard to store water", "Water Shortage"),

    # Drainage
    ("sewage is overflowing on the street", "Drainage"),
    ("drain is blocked and dirty water is flooding the road", "Drainage"),
    ("wastewater is collecting near houses", "Drainage"),
    ("rainwater is flooding the street", "Drainage"),
    ("open manhole is overflowing with foul sewage", "Drainage"),
    ("storm drain is clogged with plastic and garbage", "Drainage"),
    ("gutter is choked and stagnant water breeds mosquitoes", "Drainage"),
    ("bad smell from blocked drainage line behind school", "Drainage"),
    ("drainage water is backing up into ground floor homes", "Drainage"),
    ("waterlogging outside hospital after heavy rain", "Drainage"),
    ("broken drain cover causing dirty water spill", "Drainage"),
    ("stagnant greywater pooling in the lane", "Drainage"),
]

CATEGORIES = ["Leakage", "Water Quality", "Water Shortage", "Drainage"]

texts = [item[0] for item in examples]
labels = [item[1] for item in examples]

# Core AI pipeline: TF-IDF vectorization + Logistic Regression classifier
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
    ("classifier", LogisticRegression(max_iter=1000, C=2.0)),
])
model.fit(texts, labels)

# Practical corrective actions by category
ACTIONS = {
    "Leakage": "Send a maintenance team to inspect the pipe, isolate the valve, and stop water loss.",
    "Water Quality": "Advise residents not to drink unusual water and request an official water-quality test.",
    "Water Shortage": "Verify the local supply schedule, inspect valves/pressure, and arrange a water tanker if needed.",
    "Drainage": "Notify the sanitation department to clear the blockage, disinfect the area, and prevent waterlogging.",
}

# Short, practical AI water conservation recommendations per category
CONSERVATION_TIPS = {
    "Leakage": [
        "Turn off the nearest shut-off valve temporarily if safe to reduce water loss.",
        "Check taps, flush tanks, and pipe joints regularly for slow drips.",
        "Place a bucket under dripping taps and reuse the collected water for cleaning or plants.",
    ],
    "Water Quality": [
        "Boil or filter drinking water until authorities confirm it is safe.",
        "Keep storage tanks covered and clean them every 3–6 months.",
        "Reuse settled, non-drinking water for mopping or gardening instead of pouring it down the drain.",
    ],
    "Water Shortage": [
        "Use a bucket and mug instead of running taps or showers to cut daily use.",
        "Run washing machines and dishwashers only with full loads.",
        "Store clean water in clean, covered containers and avoid throwing away stored water unnecessarily.",
    ],
    "Drainage": [
        "Avoid dumping plastic, cooking oil, or solid waste into sinks and street drains.",
        "Keep drain grates free of leaves and garbage so rainwater can flow freely.",
        "Consider simple rainwater harvesting to reduce street runoff and recharge groundwater.",
    ],
}

# Keyword-specific extra tips for more tailored recommendations
CONTEXT_TIPS = [
    (["tank", "overhead"], "Install a simple float valve or overflow alarm to stop tank wastage."),
    (["drip", "dripping", "faucet", "tap"], "Replacing a worn tap washer can save dozens of litres every day."),
    (["garden", "plant", "car", "wash"], "Use leftover rinsed water or a bucket instead of a garden hose."),
    (["rain", "rainwater", "waterlog"], "Channel clean roof rainwater into a storage drum or recharge pit."),
    (["plastic", "garbage", "choked", "clogged"], "Organize a quick community sweep around drain inlets before heavy rain."),
    (["flush", "toilet"], "Report running toilet flushes immediately—they waste water silently all day."),
    (["smell", "chemical", "dirty", "muddy", "brown"], "Flush taps briefly only after repair notice, and capture that water for non-drinking use."),
]

# Simple, transparent priority rules (for demonstration; not a certified emergency system)
HIGH_PRIORITY_KEYWORDS = [
    "burst", "gushing", "major leak", "sewage", "manhole", "flood", "flooding",
    "waterlog", "waterlogging", "sick", "illness", "disease", "hospital", "school",
    "chemical", "toxic", "contaminated", "worms", "unsafe", "emergency",
    "no water", "three days", "3 days", "four days", "4 days", "two days", "2 days",
]

MEDIUM_PRIORITY_KEYWORDS = [
    "leak", "leaking", "dripping", "crack", "broken", "overflow", "overflowing",
    "dirty", "muddy", "brown", "smell", "odour", "odor", "discoloured", "discolored",
    "rusty", "low pressure", "tanker", "blocked", "clogged", "choked", "stagnant",
    "mosquito", "wastewater", "scarcity", "dry tap",
]

# Pre-loaded sample complaints so the dashboard immediately demonstrates analytics
SAMPLE_COMPLAINTS = [
    {
        "Date": "24-12-2026 09:15",
        "Area": "Kothrud, Pune",
        "Complaint": "Main water pipe burst near the bus stop and clean water is flooding the road.",
        "Status": "Pending",
    },
    {
        "Date": "24-12-2026 14:40",
        "Area": "Shivajinagar, Pune",
        "Complaint": "Brown muddy water with a bad smell is coming from the kitchen tap.",
        "Status": "In Progress",
    },
    {
        "Date": "25-12-2026 08:20",
        "Area": "Wakad, Pune",
        "Complaint": "Our apartment has had no water supply for two days and the tanker has not arrived.",
        "Status": "Pending",
    },
    {
        "Date": "25-12-2026 16:05",
        "Area": "Hadapsar, Pune",
        "Complaint": "Storm drain is clogged with plastic garbage and dirty water is pooling near houses.",
        "Status": "Resolved",
    },
    {
        "Date": "26-12-2026 10:30",
        "Area": "Baner, Pune",
        "Complaint": "Public standpost tap is dripping continuously outside the park gate.",
        "Status": "Resolved",
    },
    {
        "Date": "26-12-2026 18:10",
        "Area": "Pimpri, Pune",
        "Complaint": "Sewage is overflowing from an open manhole behind the school.",
        "Status": "In Progress",
    },
]


def _find_matched_keywords(text, keywords):
    """Return keywords that appear in the lowercased complaint text."""
    lower = text.lower()
    matched = []
    for kw in keywords:
        if " " in kw:
            if kw in lower:
                matched.append(kw)
        else:
            if re.search(rf"\b{re.escape(kw)}\b", lower):
                matched.append(kw)
    return matched


def detect_priority(text):
    """Assign High, Medium, or Normal priority with a short human-readable reason."""
    high_hits = _find_matched_keywords(text, HIGH_PRIORITY_KEYWORDS)
    if high_hits:
        shown = ", ".join(high_hits[:3])
        return "High", f"Urgent indicator(s) detected: {shown}."

    medium_hits = _find_matched_keywords(text, MEDIUM_PRIORITY_KEYWORDS)
    if medium_hits:
        shown = ", ".join(medium_hits[:3])
        return "Medium", f"Needs timely attention ({shown})."

    return "Normal", "No urgent risk keywords detected; routine inspection recommended."


def get_conservation_tips(category, text):
    """Return short, practical water-saving tips tailored to the complaint."""
    tips = list(CONSERVATION_TIPS.get(category, []))
    lower = text.lower()
    for keywords, extra_tip in CONTEXT_TIPS:
        if any(kw in lower for kw in keywords) and extra_tip not in tips:
            tips.append(extra_tip)
            if len(tips) >= 4:
                break
    return tips


FILLER_WORDS = {
    "a", "an", "and", "are", "at", "be", "been", "by", "for", "from", "has", "have",
    "in", "is", "it", "near", "of", "on", "or", "our", "since", "that", "the", "there",
    "this", "to", "very", "was", "with", "coming", "going", "looks",
}


def _get_influential_terms(text, predicted_category, top_n=4):
    """Return the top words/phrases in the input that pushed the model toward its prediction."""
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    class_idx = list(classifier.classes_).index(predicted_category)
    feature_names = vectorizer.get_feature_names_out()
    tfidf_vector = vectorizer.transform([text])

    contributions = []
    for col_idx in tfidf_vector.indices:
        term = str(feature_names[col_idx])
        words = term.split()
        # Skip single filler words or bigrams made entirely of filler words
        if all(w in FILLER_WORDS for w in words):
            continue
        weight = tfidf_vector[0, col_idx] * classifier.coef_[class_idx, col_idx]
        if weight > 0:
            contributions.append((term, float(weight)))

    contributions.sort(key=lambda item: item[1], reverse=True)
    return [term for term, _ in contributions[:top_n]]


def classify_complaint(text):
    """Classify a water complaint and return category, confidence, priority, action, and tips."""
    probs = model.predict_proba([text])[0]
    classes = list(model.classes_)
    prob_dict = {
        cls: round(float(prob) * 100, 1)
        for cls, prob in sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
    }

    category = next(iter(prob_dict))
    confidence = prob_dict[category]
    priority, priority_reason = detect_priority(text)
    key_terms = _get_influential_terms(text, category)
    conservation_tips = get_conservation_tips(category, text)

    return {
        "category": category,
        "confidence": confidence,
        "probabilities": prob_dict,
        "priority": priority,
        "priority_reason": priority_reason,
        "action": ACTIONS[category],
        "conservation_tips": conservation_tips,
        "key_terms": key_terms,
    }


def find_similar_complaints(text, existing_reports, threshold=0.45):
    """Use TF-IDF cosine similarity to flag potentially duplicate complaints."""
    if not existing_reports or not text.strip():
        return []

    corpus = [report["Complaint"] for report in existing_reports] + [text]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(matrix[-1], matrix[:-1])[0]

    matches = []
    for report, score in zip(existing_reports, similarities):
        if score >= threshold:
            matches.append({
                "Area": report.get("Area", "Not specified"),
                "Complaint": report["Complaint"],
                "Category": report.get("Category", ""),
                "Status": report.get("Status", "Pending"),
                "Similarity": round(float(score) * 100, 1),
            })

    matches.sort(key=lambda item: item["Similarity"], reverse=True)
    return matches[:2]


def build_sample_reports():
    """Return pre-classified sample reports so the dashboard works out of the box."""
    reports = []
    for item in SAMPLE_COMPLAINTS:
        analysis = classify_complaint(item["Complaint"])
        reports.append({
            "Date": item["Date"],
            "Area": item["Area"],
            "Complaint": item["Complaint"],
            "Category": analysis["category"],
            "Confidence (%)": analysis["confidence"],
            "Priority": analysis["priority"],
            "Status": item["Status"],
        })
    return reports
