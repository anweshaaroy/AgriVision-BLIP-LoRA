"""Vocabulary shared by QA generation, training and evaluation."""

# The nine annotation types of the Agriculture-Vision 2021 supervised release
# (folder names under <split>/labels/).
CLASSES = [
    "double_plant",
    "drydown",
    "endrow",
    "nutrient_deficiency",
    "planter_skip",
    "storm_damage",
    "water",
    "waterway",
    "weed_cluster",
]

# name  : canonical answer string (identification answers, caption mentions)
# np    : noun phrase that fits "is there {np} in this field?"
# noun  : bare noun used in "how much of the field is affected by {noun}?"
CLASS_INFO = {
    "double_plant": dict(name="double planting", np="double planting", noun="double planting"),
    "drydown": dict(name="drydown", np="drydown", noun="drydown"),
    "endrow": dict(name="end row stress", np="end row stress", noun="end row stress"),
    "nutrient_deficiency": dict(name="nutrient deficiency", np="nutrient deficiency", noun="nutrient deficiency"),
    "planter_skip": dict(name="planter skip", np="a planter skip", noun="planter skips"),
    "storm_damage": dict(name="storm damage", np="storm damage", noun="storm damage"),
    "water": dict(name="standing water", np="standing water", noun="standing water"),
    "waterway": dict(name="waterway", np="a waterway", noun="a waterway"),
    "weed_cluster": dict(name="weed cluster", np="a weed cluster", noun="weed clusters"),
}
NAME2CLASS = {v["name"]: k for k, v in CLASS_INFO.items()}

# Lexicon used (i) to credit lenient zero-shot answers and (ii) to detect which
# anomalies a generated caption mentions.  Longer phrases are matched first.
SYNONYMS = {
    "double_plant": ["double planting", "double plant", "double planted", "double rows", "overlapping rows"],
    "drydown": ["drydown", "dry down", "dried", "drying", "dry", "drought", "brown"],
    "endrow": ["end row", "endrow", "end rows", "headland", "turn rows"],
    "nutrient_deficiency": ["nutrient deficiency", "nutrient deficient", "nutrient", "deficiency", "yellowing",
                            "yellow", "chlorosis", "nitrogen"],
    "planter_skip": ["planter skip", "planter skips", "skip", "skips", "skipped", "missing rows", "gap", "gaps"],
    "storm_damage": ["storm damage", "storm", "wind damage", "hail", "lodging", "flattened"],
    "water": ["standing water", "water", "flood", "flooded", "flooding", "puddle", "pond", "wet"],
    "waterway": ["waterway", "water way", "drainage", "ditch", "creek", "stream", "river", "channel"],
    "weed_cluster": ["weed cluster", "weed clusters", "weeds", "weed", "weedy"],
}

SEVERITIES = ["none", "mild", "moderate", "severe"]
HEDGED_SEVERITIES = {("mild", "moderate"): "mild or moderate", ("moderate", "severe"): "moderate or severe"}
SEVERITY_SYNONYMS = {
    "none": ["none", "no", "not at all", "0", "zero", "nothing", "not"],
    "mild": ["mild", "low", "little", "slight", "slightly", "minor", "small", "light", "not very", "not much", "some"],
    "moderate": ["moderate", "medium", "moderately", "average", "fair", "half", "partially"],
    "severe": ["severe", "high", "very", "heavy", "large", "lot", "lots", "extensive", "bad", "very bad", "extreme",
               "all", "completely", "most", "much"],
}

REGIONS = ["top left", "top", "top right", "left", "center", "right",
           "bottom left", "bottom", "bottom right", "throughout"]
REGION_SYNONYMS = {
    "center": ["center", "middle", "centre", "central"],
    "throughout": ["throughout", "everywhere", "all over", "whole field", "entire field", "across"],
    "top left": ["top left", "upper left", "top left corner", "upper left corner"],
    "top right": ["top right", "upper right", "top right corner", "upper right corner"],
    "bottom left": ["bottom left", "lower left", "bottom left corner", "lower left corner"],
    "bottom right": ["bottom right", "lower right", "bottom right corner", "lower right corner"],
    "top": ["top", "upper", "north", "above"],
    "bottom": ["bottom", "lower", "south", "below"],
    "left": ["left", "west"],
    "right": ["right", "east"],
}

QTYPES = ["presence", "identification", "severity", "location"]

# Words that mark an answer or caption as hedged.
HEDGE_MARKERS = [" or ", " to ", "possibly", "maybe", "uncertain", "unclear", "likely", "borderline"]

# CLIP/BLIP image normalisation.
BLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
BLIP_STD = (0.26862954, 0.26130258, 0.27577711)
