"""
dataset_builder.py  --  Q&A Training Corpus Generator  (EXPANDED v2)

Generates Q&A pairs from the MySQL `states` table, focusing only on name, capital, and population.
More phrasing variety per fact type = better model generalisation.

Special tokens (shared with tokenizer + transformer):
  [SEP]  = separates question from answer in training string
  [BOS]  = begin of answer sequence
  [EOS]  = end of answer sequence
"""
import random
from typing import List, Dict

SEP = "[SEP]"
BOS = "[BOS]"
EOS = "[EOS]"


# ─────────────────────────────────────────────────────────────────────────────
# Per-state fact Q&A — many phrasing variations for each fact
# ─────────────────────────────────────────────────────────────────────────────

def capital_qa(row: dict) -> List[Dict]:
    s, c = row["state_name"], row["capital"]
    return [
        # Standard questions
        {"q": f"What is the capital of {s}?",              "a": f"The capital of {s} is {c}."},
        {"q": f"What is the capital city of {s}?",         "a": f"The capital city of {s} is {c}."},
        {"q": f"Capital of {s}?",                          "a": f"The capital of {s} is {c}."},
        {"q": f"Name the capital of {s}.",                  "a": f"The capital of {s} is {c}."},
        {"q": f"Tell me the capital of {s}.",              "a": f"The capital of {s} is {c}."},
        {"q": f"Which city is the capital of {s}?",        "a": f"{c} is the capital of {s}."},
        {"q": f"Which city serves as capital of {s}?",     "a": f"{c} serves as the capital of {s}."},
        {"q": f"What city is the capital of {s}?",         "a": f"{c} is the capital city of {s}."},
        {"q": f"Where is the capital of {s}?",             "a": f"The capital of {s} is located at {c}."},
        {"q": f"What is {s}'s capital?",                   "a": f"{s}'s capital is {c}."},
        {"q": f"Identify the capital of {s}.",             "a": f"The capital of {s} is {c}."},
        # Reverse: given capital → find state
        {"q": f"{c} is the capital of which state?",       "a": f"{c} is the capital of {s}."},
        {"q": f"Which state has {c} as its capital?",      "a": f"{s} has {c} as its capital."},
        {"q": f"In which state is {c} the capital?",       "a": f"{c} is the capital of {s}."},
        {"q": f"{c} belongs to which state?",              "a": f"{c} is the capital city of {s}."},
        {"q": f"Which state's capital is {c}?",            "a": f"{s}'s capital is {c}."},
        {"q": f"The capital {c} belongs to which state?",  "a": f"{c} is the capital of {s}."},
        {"q": f"To which state does {c} serve as capital?","a": f"{c} serves as the capital of {s}."},
    ]


def population_qa(row: dict) -> List[Dict]:
    s        = row["state_name"]
    pop      = row["population"]
    pop_fmt  = f"{pop:,}"
    pop_m    = round(pop / 1_000_000, 1)
    return [
        {"q": f"What is the population of {s}?",
         "a": f"The population of {s} is {pop_fmt}."},
        {"q": f"Population of {s}?",
         "a": f"The population of {s} is {pop_fmt}."},
        {"q": f"How many people live in {s}?",
         "a": f"Approximately {pop_fmt} people live in {s}."},
        {"q": f"How populated is {s}?",
         "a": f"{s} has a population of {pop_fmt} (about {pop_m} million)."},
        {"q": f"What is the total population of {s}?",
         "a": f"The total population of {s} is {pop_fmt}."},
        {"q": f"Tell me the population of {s}.",
         "a": f"The population of {s} is {pop_fmt}."},
        {"q": f"What was the population of {s} in 2011?",
         "a": f"As per the 2011 census, the population of {s} is {pop_fmt}."},
        {"q": f"How many residents does {s} have?",
         "a": f"{s} has {pop_fmt} residents."},
        {"q": f"State the population of {s}.",
         "a": f"The population of {s} is {pop_fmt}."},
        {"q": f"Give me the population of {s}.",
         "a": f"The population of {s} is {pop_fmt}."},
        {"q": f"Population figure for {s}?",
         "a": f"{s} has a population of {pop_fmt}."},
        {"q": f"How big is the population of {s}?",
         "a": f"The population of {s} is {pop_fmt} ({pop_m} million)."},
    ]


def full_info_qa(row: dict) -> List[Dict]:
    s    = row["state_name"]
    c    = row["capital"]
    pop  = f"{row['population']:,}"

    summary = f"{s} has its capital at {c} and a population of {pop}."
    
    return [
        {"q": f"Tell me about {s}.",           "a": summary},
        {"q": f"Give me details about {s}.",   "a": summary},
        {"q": f"What do you know about {s}?",  "a": summary},
        {"q": f"Provide information about {s}.","a": summary},
        {"q": f"Describe {s}.",                "a": summary},
        {"q": f"Give information on {s}.",     "a": summary},
        {"q": f"Facts about {s}?",             "a": summary},
        {"q": f"Tell me everything about {s}.","a": summary},
        # Bare state name → full info (critical for handling short queries)
        {"q": f"{s}",                          "a": summary},
        {"q": f"{s}?",                         "a": summary},
        {"q": f"What about {s}?",              "a": summary},
        {"q": f"Info about {s}?",              "a": summary},
        {"q": f"Details of {s}?",              "a": summary},
        {"q": f"Overview of {s}?",             "a": summary},
    ]


def combined_qa(row: dict) -> List[Dict]:
    """Questions that ask for multiple facts at once."""
    s    = row["state_name"]
    c    = row["capital"]
    pop  = f"{row['population']:,}"

    return [
        {"q": f"What is the capital and population of {s}?",
         "a": f"The capital of {s} is {c} and its population is {pop}."},
        {"q": f"Population and capital of {s}?",
         "a": f"The population of {s} is {pop} and its capital is {c}."},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Cross-state comparison Q&A
# ─────────────────────────────────────────────────────────────────────────────

def comparison_qa(rows: List[dict]) -> List[Dict]:
    qa = []
    by_pop  = sorted(rows, key=lambda r: r["population"])

    mp = by_pop[-1];  lp = by_pop[0]

    # ── Basic superlatives ────────────────────────────────────────────
    base = [
        ("Which is the most populated state in India?",
         f"{mp['state_name']} is the most populated state with {mp['population']:,} people."),
        ("What is the most populous state of India?",
         f"{mp['state_name']} is the most populous state with {mp['population']:,} people."),
        ("Which state has the highest population in India?",
         f"{mp['state_name']} has the highest population of {mp['population']:,}."),
        ("Name the most populated state of India.",
         f"The most populated state of India is {mp['state_name']} with {mp['population']:,} people."),
        ("Which is the least populated state in India?",
         f"{lp['state_name']} is the least populated with {lp['population']:,} people."),
        ("Which state has the lowest population in India?",
         f"{lp['state_name']} has the lowest population of {lp['population']:,}."),
        ("Name the least populated state of India.",
         f"The least populated state is {lp['state_name']} with {lp['population']:,} people."),
        # Count questions
        ("How many states does India have?",
         "India has 28 states and 8 Union Territories, totalling 36 administrative units."),
        ("How many states are there in India?",
         "India has 28 states."),
        ("How many union territories are there in India?",
         "India has 8 Union Territories."),
        ("How many states and union territories does India have?",
         "India has 28 states and 8 Union Territories, totalling 36 administrative units."),
        ("What are all the states of India?",
         "India has 28 states: Andhra Pradesh, Arunachal Pradesh, Assam, Bihar, "
         "Chhattisgarh, Goa, Gujarat, Haryana, Himachal Pradesh, Jharkhand, Karnataka, "
         "Kerala, Madhya Pradesh, Maharashtra, Manipur, Meghalaya, Mizoram, Nagaland, "
         "Odisha, Punjab, Rajasthan, Sikkim, Tamil Nadu, Telangana, Tripura, "
         "Uttar Pradesh, Uttarakhand, and West Bengal."),
        ("List all union territories of India.",
         "India has 8 Union Territories: Andaman and Nicobar Islands, Chandigarh, "
         "Dadra and Nagar Haveli and Daman and Diu, Delhi, Jammu and Kashmir, "
         "Ladakh, Lakshadweep, and Puducherry."),
    ]
    qa.extend([{"q": q, "a": a} for q, a in base])

    # ── Population thresholds ─────────────────────────────────────────
    for thresh_m in [1, 2, 5, 10, 20, 30, 50, 100]:
        thresh = thresh_m * 1_000_000
        above = sorted([r for r in rows if r["population"] > thresh],
                       key=lambda x: x["population"], reverse=True)
        below = sorted([r for r in rows if r["population"] < thresh],
                       key=lambda x: x["population"])
        if above:
            names = ", ".join(r["state_name"] for r in above)
            qa.extend([
                {"q": f"Which states have population greater than {thresh_m} million?",
                 "a": f"{len(above)} states have population above {thresh:,}: {names}."},
                {"q": f"States with population more than {thresh_m} million?",
                 "a": f"States with population over {thresh:,}: {names}."},
                {"q": f"Which states have more than {thresh_m} million people?",
                 "a": f"States with population above {thresh_m} million: {names}."},
            ])
        if below:
            names = ", ".join(r["state_name"] for r in below)
            qa.extend([
                {"q": f"Which states have population less than {thresh_m} million?",
                 "a": f"{len(below)} states have population below {thresh:,}: {names}."},
                {"q": f"States with population under {thresh_m} million?",
                 "a": f"States with population below {thresh:,}: {names}."},
            ])

    return qa


# ─────────────────────────────────────────────────────────────────────────────
# Public interface
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset(rows: List[dict]) -> List[Dict]:
    """Generate all Q&A pairs from state rows."""
    all_qa = []
    for row in rows:
        all_qa.extend(capital_qa(row))
        all_qa.extend(population_qa(row))
        all_qa.extend(full_info_qa(row))
        all_qa.extend(combined_qa(row))

    all_qa.extend(comparison_qa(rows))

    for qa in all_qa:
        qa["q"] = qa["q"].lower()
        qa["a"] = qa["a"].lower()

    random.seed(42)
    random.shuffle(all_qa)
    return all_qa


def format_for_training(qa: Dict) -> str:
    """Build a single training string: QUESTION [SEP] [BOS] ANSWER [EOS]"""
    return f"{qa['q']} {SEP} {BOS} {qa['a']} {EOS}"


def get_text_corpus(rows: List[dict]) -> List[str]:
    """Flat list of raw text strings used to train the BPE tokenizer."""
    corpus = []
    for qa in build_dataset(rows):
        corpus.append(qa["q"])
        corpus.append(qa["a"])
    return corpus


if __name__ == "__main__":
    sample = [{
        "state_name": "Gujarat", "capital": "Gandhinagar",
        "population": 60439692
    }]
    pairs = build_dataset(sample)
    print(f"Generated {len(pairs)} Q&A pairs for 1 state")
    for p in pairs[:5]:
        print(f"  Q: {p['q']}")
        print(f"  A: {p['a']}")
        print()
