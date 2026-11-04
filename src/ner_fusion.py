"""Small experimental fusion rule for department predictions only."""


def add_candidate_departments(neural, candidate):
    if neural["text"] != candidate["text"]:
        raise ValueError("两种模型的输入文本不一致")
    text = neural["text"]
    seen = {(e["type"], e["start"], e["end"]) for e in neural["entities"]}
    combined = list(neural["entities"])
    for entity in candidate["entities"]:
        if entity["type"] != "dep":
            continue
        key = (entity["type"], entity["start"], entity["end"])
        if key not in seen:
            seen.add(key)
            combined.append(entity)
    combined.sort(key=lambda e: (e["start"], e["end"], e["type"]))
    return {"text": text, "entities": combined}
