
DIRECT_ENDPOINTS = ["Molecular weight", "Heavy Atom Count"]
DATABASE_ENDPOINTS = ["Molar volume", "Enthalpy of vaporization", "Boiling Point",
                      "Flash Point", "Molar refractivity", "Polarizability", "Complexity", "Surface tension"]
PRESENTATION_ORDER = DIRECT_ENDPOINTS + DATABASE_ENDPOINTS
ABBREVIATIONS = dict(zip(PRESENTATION_ORDER, ["MW", "HAC", "MV", "EV", "BP", "FP", "MR", "POL", "CX", "ST"]))
PALETTE = {"blue": "#0066A1", "orange": "#B54400", "teal": "#007F62",
           "violet": "#75418C", "gray": "#555555", "ink": "#1A1A1A", "grid": "#DCE1E5"}


def part(endpoint):
    return "A" if endpoint in DIRECT_ENDPOINTS else "B"


def label(endpoint):
    return ABBREVIATIONS[endpoint]
