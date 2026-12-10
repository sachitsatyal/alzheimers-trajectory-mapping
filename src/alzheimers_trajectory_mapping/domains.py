"""Which inputs belong to which ABC domain (shared by the scramble test and the
domain-separated encoder).

ABC-history inputs are matched to a domain by name prefix:
  A function   past PSMS/IADL, independence, CDR community affairs / home & hobbies / personal care
  B behavior   past NPI-Q, GDS-30
  C cognition  past MMSE, CDR memory / orientation / judgment, neuropsych tests, clock, CERAD,
               animal fluency, too-impaired, decline reports
CDR global (mixes domains) and literacy stay unassigned.
"""

DOMAIN_INPUTS = {
    "A": ["OUT_PSMS", "OUT_IADL", "A1_INDEPEND", "C1_CDRCA", "C1_CDRHOB", "C1_CDRPER"],
    "B": ["OUT_NPIQ", "C1_GDS"],
    "C": ["OUT_MMSE", "C1_CDRMEM", "C1_CDROR", "C1_CDRJU", "C1_SS_", "C1_ANIMAL", "C1_CLOCK",
          "C1_CERAD", "C1_TRAIL", "C1_BOSTON", "C1_COWAT", "C1_TOOIMPAIRED", "X1_DECLINE"],
}
# Robustness variants of the assignment:
#   no_cdr       CDR boxes unassigned (clinician ratings that mix domains)
#   scores_only  only the five outcome scores themselves
DOMAIN_INPUT_VARIANTS = {
    "main": DOMAIN_INPUTS,
    "no_cdr": {D: [p for p in prefixes if not p.startswith("C1_CDR")] for D, prefixes in DOMAIN_INPUTS.items()},
    "scores_only": {"A": ["OUT_PSMS", "OUT_IADL"], "B": ["OUT_NPIQ"], "C": ["OUT_MMSE"]},
}


def domain_history_columns(meta: dict, domain_inputs: dict = None) -> tuple:
    """Indices of each domain's ABC-history inputs, plus the unassigned column names."""
    domain_inputs = domain_inputs or DOMAIN_INPUTS
    a, b = meta["category_blocks"]["ABC_HISTORY"]
    columns = meta["feature_columns"]
    assigned, unassigned = {D: [] for D in domain_inputs}, []
    for i in range(a, b):
        name = columns[i].upper()
        owner = [D for D, prefixes in domain_inputs.items() if any(name.startswith(p) for p in prefixes)]
        if owner:
            assigned[owner[0]].append(i)
        else:
            unassigned.append(columns[i])
    return assigned, unassigned
