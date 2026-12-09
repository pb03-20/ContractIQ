"""Policy-rule checks driven by a YAML file (configs/rules.yaml).

Rule types:
  required:  a clause matching `pattern` must exist, else violation
  forbidden: any clause matching `pattern` is a violation
  max_days:  in clauses matching `scope`, every "<n> days" must be <= `max`
"""
import re
from pathlib import Path

import yaml

from ..schemas import Violation

DAYS = re.compile(r"\b(?:\w+\s+)?\(?(\d{1,4})\)?\s*(?:business\s+|calendar\s+)?days?\b", re.IGNORECASE)


def load_rules(path: Path) -> list[dict]:
    rules = yaml.safe_load(Path(path).read_text())["rules"]
    for rule in rules:
        for key in ("pattern", "scope", "unless"):
            if key in rule:
                rule[key + "_re"] = re.compile(rule[key], re.IGNORECASE | re.DOTALL)
    return rules


def _snippet(text: str, match: re.Match, width: int = 160) -> str:
    start, end = max(0, match.start() - width // 2), min(len(text), match.end() + width // 2)
    return " ".join(text[start:end].split())


def check_rules(contract_id: str, clauses, rules: list[dict]) -> list[Violation]:
    """clauses: objects with id, section, page, text."""
    out: list[Violation] = []
    for rule in rules:
        base = {"rule_id": rule["id"], "severity": rule.get("severity", "medium"), "contract_id": contract_id}
        kind = rule["type"]
        if kind == "required":
            if not any(rule["pattern_re"].search(c.text) for c in clauses):
                out.append(Violation(message=rule["message"], **base))
        elif kind == "forbidden":
            for c in clauses:
                m = rule["pattern_re"].search(c.text)
                if m and not ("unless_re" in rule and rule["unless_re"].search(c.text)):
                    out.append(Violation(message=rule["message"], clause_id=c.id, section=c.section, page=c.page,
                                         evidence=_snippet(c.text, m), **base))
        elif kind == "max_days":
            for c in clauses:
                if not rule["scope_re"].search(c.text):
                    continue
                for m in DAYS.finditer(c.text):
                    days = int(m.group(1))
                    if days > rule["max"]:
                        out.append(Violation(message=f"{rule['message']} (found {days} days, max {rule['max']})",
                                             clause_id=c.id, section=c.section, page=c.page,
                                             evidence=_snippet(c.text, m), **base))
                        break
        else:
            raise ValueError(f"Unknown rule type {kind!r} in rule {rule['id']}")
    return out
