import ast
import json
import pandas as pd

df = pd.read_csv("./production_data/lax_corpus_1k_trials_cogsci22.csv",
                 dtype=str, low_memory=False)

picks = {
    "1274-34e7d27a-bc95-4ab0-bf0f-46460d325f24": ("nuts-bolts", "150"),
    "5333-1a2f3962-0141-4226-b034-3902fd87d391": ("dials", "111"),
    "8213-cb7f022b-a37c-42d8-8de3-91ce3eb2dea2": ("wheels", "071"),
    "6617-1ff777d3-10bd-4ca9-b725-aa3fb7670c3f": ("furniture", "079"),
    "6973-0ff26b44-423b-46f0-902e-4f1a09ec47b7": ("nuts-bolts", "102"),
}

for game, (sub, stim) in picks.items():
    obj_info = {
        "instructions": [],
        "object": sub,
        "id": stim,
    }
    row = df[(df.domain == "drawing") & (df.subdomain == sub)
             & (df.stimId == stim) & (df.gameID == game)].iloc[0]
    whats, wheres = ast.literal_eval(row.whats), ast.literal_eval(row.wheres)
    print(sub, stim, row.s3_stimuli)
    for w, h in zip(whats, wheres):
        print("  -", w, "|", h)
        obj_info["instructions"].append(
            f"WHAT: {w} | WHERE: {h}"
        )
    print("  ", row.dreamcoder_program_dsl_0)
    with open(f"./inputs/{sub}-{stim}.json", "w") as f:
        json.dump(obj_info, f, indent=4)