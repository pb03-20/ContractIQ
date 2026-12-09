"""Rule-based obligation extraction: who must (or must not) do what, and by when."""
import re

from ..schemas import Obligation

MODAL = re.compile(
    r"\b(?P<neg>shall not|must not|will not|may not|agrees? not to|shall|must|agrees? to|is required to|"
    r"are required to|will be responsible for|undertakes? to)\b",
    re.IGNORECASE,
)
DEADLINE = re.compile(
    r"\b(?:within|no later than|not later than|at least|prior to|before|by)\s+"
    r"(?:\w+\s+)?\(?\d+\)?\s*(?:business\s+|calendar\s+)?(?:days?|months?|years?|hours?)(?:\s+(?:of|after|from|prior to)[^,.;]{0,60})?",
    re.IGNORECASE,
)
# Statements that use "shall" but impose no duty on anyone.
NON_OBLIGATIONS = re.compile(
    r"\b(?:shall (?:mean|have the meaning|be governed|commence|continue|remain in (?:full )?force|survive|"
    r"be deemed|not apply|apply|include|be effective))\b", re.IGNORECASE,
)
SENTENCE_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])|\n+")


def extract_obligations(clause) -> list[Obligation]:
    """clause: any object with id, contract_id, section, page, text."""
    found = []
    for sentence in SENTENCE_SPLIT.split(clause.text):
        sentence = " ".join(sentence.split())
        match = MODAL.search(sentence)
        if not match or NON_OBLIGATIONS.search(sentence) or len(sentence.split()) < 5:
            continue
        subject = sentence[: match.start()].strip(" ,:")
        # Keep the last noun phrase before the modal: "Upon termination, each Party" -> "each Party".
        subject = re.split(r",\s*", subject)[-1]
        subject = re.sub(r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:[A-Z][\w ]{0,40}\.\s+)?", "", subject).strip()
        modal = match.group("neg").lower()
        negative = " not" in modal
        deadline = DEADLINE.search(sentence)
        found.append(Obligation(
            contract_id=clause.contract_id,
            clause_id=clause.id,
            section=clause.section,
            page=clause.page,
            party=(subject or "unspecified")[:80],
            kind="prohibition" if negative else "obligation",
            text=sentence[:500],
            deadline=deadline.group(0).strip() if deadline else None,
        ))
    return found
