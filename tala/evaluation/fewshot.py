"""Result-free demonstration selection for the LAMBADA OpenAI comparison."""

import unicodedata


def _canonical(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text).casefold()
    return "".join(character for character in normalized if character.isalnum())


def lambada_validation_demos(validation, test):
    """Keep validation order and exclude all canonical test matches and repeats."""
    seen = {_canonical(row["text"]) for row in test}
    pool = []
    for row in validation:
        normalized = _canonical(row["text"])
        if normalized not in seen:
            seen.add(normalized)
            pool.append({"text": row["text"]})
    return pool
