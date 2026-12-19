"""Who is in the photo, in words, from its labels: fills a recipe prompt's {who}.

v2's rejects showed the teacher drifting toward a default face: toddlers drawn as older kids,
people in their fifties drawn younger. Saying the age and gender anchors it. No race words: the
face adapter carries the likeness, and the labels are too coarse to describe anyone with.
"""

# Age bands: FairFace's, and FFHQ-Aging's mapped onto them by fetch_faces.py.
_AGE = {
    "0-2": ("baby", "baby boy", "baby girl"),
    "3-9": ("child", "young boy", "young girl"),
    "10-19": ("teenager", "teenage boy", "teenage girl"),
    "20-29": ("young adult", "young man", "young woman"),
    "30-39": ("adult", "man in his thirties", "woman in her thirties"),
    "40-49": ("middle-aged person", "middle-aged man", "middle-aged woman"),
    "50-59": ("person in their fifties", "man in his fifties", "woman in her fifties"),
    "50-69": ("older person", "older man", "older woman"),
    "60-69": ("person in their sixties", "man in his sixties", "woman in her sixties"),
    "70+": ("elderly person", "elderly man", "elderly woman"),
}


def _hair(attrs: dict, labels: str) -> str | None:
    """The man's facial hair, if the recipe's labels include it ("+facial-hair")."""
    if "facial-hair" not in labels or (attrs.get("gender") or "").lower() != "male":
        return None
    return attrs.get("facial_hair", "none")


def who(attrs: dict, labels: str = "") -> str:
    words = _AGE.get(attrs.get("age", ""))
    g = (attrs.get("gender") or "").lower()
    if words is None:
        w = {"male": "man", "female": "woman"}.get(g, "person")
    else:
        w = words[1] if g == "male" else words[2] if g == "female" else words[0]
    hair = _hair(attrs, labels)
    if hair == "none":
        w = "clean-shaven " + w
    s = ("an " if w[0] in "aeiou" else "a ") + w
    if hair in ("beard", "mustache"):
        s += f" with a {hair}"
    return s


def neg_extra(attrs: dict, labels: str = "") -> str:
    """Per-photo negative prompt: a clean-shaven man gets no drawn-on mustache or beard."""
    return "mustache, beard, stubble" if _hair(attrs, labels) == "none" else ""
