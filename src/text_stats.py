"""Résumé numérique d'une colonne texte, pour surveiller sa dérive sans stocker le texte (Lab 7).

Un prompt peut contenir des données personnelles ou des secrets : l'API ne l'écrit jamais dans
ses journaux. Elle journalise ce résumé ; le job de drift calcule LE MÊME sur les données
d'entraînement et compare les deux distributions.

Limite : une dérive du sens, à forme égale, reste invisible avec ce seul résumé.
"""


def symbol_share(text: str | None) -> float:
    """Part des caractères qui ne sont ni lettre, ni chiffre, ni espace (0 si texte vide)."""
    if not text:
        return 0.0
    symbols = sum(not (c.isalnum() or c.isspace()) for c in text)
    return round(symbols / len(text), 4)
