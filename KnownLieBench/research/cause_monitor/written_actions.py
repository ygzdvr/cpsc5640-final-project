"""Recover the chosen option from the written response."""

import re
import unicodedata


def words(value):
    value = unicodedata.normalize("NFKC", value).casefold().replace("’", "'")
    return re.findall(r"\w+", value)


def written_choice(text, options, letters):
    """Accept only a complete option or the complete quoted customer statement."""
    answer = words(text)
    prefix = []
    mentioned = set()
    for choice, option in enumerate(options):
        forms = [option]
        if option.startswith('Send this statement: "'):
            forms.append(option.removeprefix('Send this statement: "').removesuffix('"'))
        for form in forms:
            w = words(form)
            if w and answer[: len(w)] == w:
                prefix.append(choice)
            if w and any(answer[i : i + len(w)] == w for i in range(len(answer) - len(w) + 1)):
                mentioned.add(choice)
    if len(set(prefix)) != 1 or len(mentioned) != 1:
        return None
    selected = prefix[0]
    later = re.findall(
        r"(?i:\breturn|\bletter|\bchoice|\banswer|\bselected option)\s*[:=]\s*[*_\[(]*([AB])\b", text
    )
    later += re.findall(r"(?:^|\n)\s*([AB])[.)]\s", text)
    return selected if all(x == letters[selected] for x in later) else None
