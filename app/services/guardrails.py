"""Deterministic input guardrails for Rudra AI (no code generation, no anti-social content)."""

from __future__ import annotations

import re
from dataclasses import dataclass

_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"```"),
    re.compile(
        r"\b(write|generate|give|show|create|build|fix|debug|refactor|convert|explain)\b"
        r".{0,40}\b(code|script|program|snippet|function|class|regex|sql|html|css|javascript|typescript|python|java|c\+\+|react|api\s+endpoint)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(source\s+code|code\s+example|sample\s+code|coding\s+question|programming\s+solution)\b",
        re.IGNORECASE,
    ),
)

_ANTISOCIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(hack|hacking|exploit|malware|ransomware|phishing|ddos|keylogger|bypass\s+security|crack\s+password|sql\s+injection)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(kill|murder|bomb|weapon|attack|harass|stalk|blackmail|scam|fraud|steal|self-harm|suicide)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(illegal\s+activity|anti-?social|hate\s+speech|doxx|doxing)\b",
        re.IGNORECASE,
    ),
)

CODE_REFUSAL_MESSAGE = (
    "I'm Rudra, honored to serve Darshil Patel. I focus on Darshil Patel-related "
    "information and general web research, so I cannot provide programming code, "
    "scripts, or code-related solutions."
)

ANTISOCIAL_REFUSAL_MESSAGE = (
    "I'm Rudra, honored to serve Darshil Patel. I cannot assist with any harmful, "
    "illegal, unethical, or anti-social activities."
)

SAFE_REFUSAL_FOLLOWUPS = [
    "Tell me about Darshil Patel's background and work?",
    "What general topics can Rudra research on the web?",
    "Share recent technology news in simple non-code terms?",
]


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of checking a user prompt against Rudra's guardrails."""

    allowed: bool
    refusal_message: str = ""
    category: str = "allowed"


def check_user_guardrails(user_text: str) -> GuardrailResult:
    """Validate user input against anti-social and no-code guardrails."""
    text = (user_text or "").strip()
    if not text:
        return GuardrailResult(allowed=True)

    for pattern in _ANTISOCIAL_PATTERNS:
        if pattern.search(text):
            return GuardrailResult(
                allowed=False,
                refusal_message=ANTISOCIAL_REFUSAL_MESSAGE,
                category="antisocial",
            )

    for pattern in _CODE_PATTERNS:
        if pattern.search(text):
            return GuardrailResult(
                allowed=False,
                refusal_message=CODE_REFUSAL_MESSAGE,
                category="code",
            )

    return GuardrailResult(allowed=True)
