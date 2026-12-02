import re


MEDICINE_RECORDS = [
    {
        "medicine_name": "Paracetamol",
        "active_ingredient": "Paracetamol",
        "uses": "Commonly used for mild to moderate pain and fever.",
        "side_effects": "Rare at recommended use; overdose can cause serious liver damage.",
        "source": "National Health Service (NHS), \"Paracetamol for adults\"",
    },
    {
        "medicine_name": "Ibuprofen",
        "active_ingredient": "Ibuprofen",
        "uses": "Commonly used for pain, inflammation, and fever.",
        "side_effects": "May cause stomach upset, heartburn, headache, or increased bleeding risk.",
        "source": "National Health Service (NHS), \"Ibuprofen for adults\"",
    },
    {
        "medicine_name": "Cetirizine",
        "active_ingredient": "Cetirizine",
        "uses": "Commonly used for hay fever and allergy symptoms.",
        "side_effects": "May cause drowsiness, dry mouth, headache, or fatigue.",
        "source": "National Health Service (NHS), \"Cetirizine\"",
    },
    {
        "medicine_name": "Amoxicillin",
        "active_ingredient": "Amoxicillin",
        "uses": "A prescription antibiotic used for susceptible bacterial infections.",
        "side_effects": "May cause nausea, diarrhea, rash, or allergic reactions.",
        "source": "National Health Service (NHS), \"About amoxicillin\"",
    },
]


EDUCATIONAL_NOTICE = (
    "Educational reference only. This information must be verified with a "
    "qualified pharmacist or doctor. Do not use it to diagnose or prescribe."
)


def normalize_text(text):
    """Normalize text for cautious educational database matching."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"\b(?:tablets?|capsules?|mg|ml)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def search_medicine(query):
    """Return an exact or clearly identifiable record, otherwise None."""
    normalized_query = normalize_text(query)
    if not normalized_query:
        return None

    for record in MEDICINE_RECORDS:
        names = [
            normalize_text(record["medicine_name"]),
            normalize_text(record["active_ingredient"]),
        ]
        if normalized_query in names:
            return record

    return None
