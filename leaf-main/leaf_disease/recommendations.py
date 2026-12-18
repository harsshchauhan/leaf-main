from __future__ import annotations

from typing import Dict, List


Recommendation = Dict[str, List[str] | str]


RECOMMENDATION_DB: Dict[str, Recommendation] = {
    "Tomato___Late_blight": {
        "summary": "Fungal-like disease that spreads quickly in humid conditions and can damage foliage and fruit fast.",
        "physical": [
            "Remove badly infected leaves and avoid overhead irrigation.",
            "Improve plant spacing for better airflow.",
        ],
        "chemical": [
            "Use a recommended fungicide based on local agricultural guidance.",
            "Apply preventive sprays early when humid conditions persist.",
        ],
        "homemade": [
            "Spray a mild baking soda solution with a few drops of liquid soap on early symptoms.",
            "Use neem-based spray as supportive control in mild infection stages.",
        ],
    },
    "Tomato___Healthy": {
        "summary": "No visible disease symptoms detected on the leaf.",
        "physical": [
            "Continue balanced irrigation and nutrient management.",
            "Monitor leaves weekly for early symptom changes.",
        ],
        "chemical": [
            "No chemical treatment is needed when the plant is healthy.",
        ],
        "homemade": [
            "Use compost tea or diluted organic growth boosters only for routine plant health support.",
        ],
    },
    "Potato___Early_blight": {
        "summary": "Common foliar disease with brown concentric lesions that can reduce plant vigor.",
        "physical": [
            "Remove infected debris from the field.",
            "Rotate crops and avoid planting potatoes repeatedly in the same plot.",
            "Use disease-resistant varieties when available.",
        ],
        "chemical": [
            "Use a protective fungicide labeled for early blight under local guidance.",
        ],
        "homemade": [
            "Apply diluted neem spray in early-stage infection as a supportive measure.",
        ],
    },
    "Potato___Late_blight": {
        "summary": "Aggressive disease that causes dark water-soaked lesions and spreads rapidly in wet weather.",
        "physical": [
            "Destroy infected plant debris and avoid water staying on leaves for long periods.",
            "Use certified disease-free seed tubers.",
        ],
        "chemical": [
            "Apply locally recommended protectant or systemic fungicides.",
        ],
        "homemade": [
            "Use neem-based spray only as a mild supportive treatment in very early infection.",
        ],
    },
    "Pepper__bell___Bacterial_spot": {
        "summary": "Bacterial disease causing dark leaf spots and yellow halos that spread during warm wet conditions.",
        "physical": [
            "Remove infected leaves and avoid handling plants while wet.",
            "Use clean seed and sanitize tools regularly.",
        ],
        "chemical": [
            "Follow local extension advice for copper-based bactericide use.",
        ],
        "homemade": [
            "Use diluted neem oil as a supportive spray and improve sanitation around the plant.",
        ],
    },
    "Corn___Common_rust": {
        "summary": "Rust disease marked by cinnamon-brown pustules on leaves, especially in humid weather.",
        "physical": [
            "Monitor disease spread during humid weather.",
            "Prefer resistant hybrids in future planting cycles.",
        ],
        "chemical": [
            "Use fungicide only when disease pressure and growth stage justify it.",
        ],
        "homemade": [
            "Use a diluted compost or seaweed spray only as supportive plant care, not a full cure.",
        ],
    },
    "Grape___Black_rot": {
        "summary": "Fungal disease causing brown lesions on leaves and black shriveled fruit if unmanaged.",
        "physical": [
            "Prune infected leaves, tendrils, and fruit mummies.",
            "Open the canopy for airflow and sunlight penetration.",
        ],
        "chemical": [
            "Use a recommended fungicide schedule during vulnerable growth stages.",
        ],
        "homemade": [
            "Use neem spray or diluted baking soda spray in early infection as a supportive measure.",
        ],
    },
    "Apple___Apple_scab": {
        "summary": "Fungal disease that creates olive-green to dark scab-like lesions on leaves and fruit.",
        "physical": [
            "Collect and destroy fallen infected leaves.",
            "Prune to improve air circulation inside the canopy.",
        ],
        "chemical": [
            "Apply preventive fungicides when weather favors disease development.",
        ],
        "homemade": [
            "Use diluted neem or baking soda spray on mild early-stage symptoms as supportive treatment.",
        ],
    },
}


def split_class_name(class_name: str) -> tuple[str, str]:
    parts = class_name.split("___", maxsplit=1)
    plant = parts[0] if parts else class_name
    disease = parts[1] if len(parts) > 1 else "Unknown"
    return prettify_class_name(plant), prettify_class_name(disease)


def _keyword_recommendations(plant_name: str, disease_name: str) -> Recommendation:
    disease_lower = disease_name.lower()

    if "healthy" in disease_lower:
        return {
            "summary": f"The uploaded {plant_name} leaf appears healthy with no major visible disease symptoms.",
            "physical": [
                "Continue regular monitoring and remove any damaged or aging leaves.",
                "Maintain balanced watering, airflow, and clean field conditions.",
            ],
            "chemical": [
                "No chemical treatment is required at this stage.",
            ],
            "homemade": [
                "Use compost tea, diluted seaweed tonic, or neem spray only for preventive care if needed.",
            ],
        }

    if any(term in disease_lower for term in ["blight", "rot", "mold", "scab", "spot", "lesion"]):
        return {
            "summary": f"The {plant_name} leaf shows symptoms consistent with {disease_name}. Fast sanitation and early treatment are important.",
            "physical": [
                "Remove infected leaves and dispose of them away from healthy plants.",
                "Reduce excess leaf moisture and improve sunlight and airflow around the crop.",
            ],
            "chemical": [
                "Use a fungicide or bactericide suitable for this crop and disease under local agricultural guidance.",
                "Follow label dose, interval, and safety instructions carefully.",
            ],
            "homemade": [
                "Use neem oil spray or a mild baking soda spray for early-stage supportive care.",
                "Avoid overusing homemade sprays on hot afternoons to prevent leaf burn.",
            ],
        }

    if any(term in disease_lower for term in ["rust", "mildew"]):
        return {
            "summary": f"The {plant_name} leaf likely has {disease_name}, which often spreads in humid and poorly ventilated conditions.",
            "physical": [
                "Prune infected leaves and keep plant spacing open for airflow.",
                "Avoid overhead irrigation and remove fallen infected debris.",
            ],
            "chemical": [
                "Use a crop-safe fungicide recommended for rust or mildew under local guidance.",
            ],
            "homemade": [
                "Use neem spray or diluted milk-baking soda spray in early symptoms as supportive treatment.",
            ],
        }

    return {
        "summary": f"The system predicts {disease_name} on {plant_name} leaf, but disease-specific treatment text is not yet stored for this exact class.",
        "physical": [
            "Remove the visibly affected leaves and keep the plant isolated if possible.",
            "Improve sanitation, airflow, and watering practices around the plant.",
        ],
        "chemical": [
            "Consult a local agronomist or agricultural extension guideline for crop-specific chemical treatment.",
        ],
        "homemade": [
            "Use neem-based spray as a mild supportive option until the diagnosis is confirmed.",
        ],
    }


def get_recommendations(class_name: str) -> Recommendation:
    if class_name in RECOMMENDATION_DB:
        return RECOMMENDATION_DB[class_name]

    plant_name, disease_name = split_class_name(class_name)
    return _keyword_recommendations(plant_name, disease_name)


def prettify_class_name(class_name: str) -> str:
    clean = class_name.replace("___", " - ").replace("__", " ").replace("_", " ")
    return " ".join(part.capitalize() for part in clean.split())
