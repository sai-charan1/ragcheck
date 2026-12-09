"""A tiny keyword-search Q&A system used to demo ragcheck. Replace it with your own.

answer()    picks the best matching sentence from the top document.
answer_v0() always answers with the first sentence, a weaker older version. Use it to
            see how `ragcheck compare` reports regressions.
"""

import re

DOCS = {
    "refunds.md": "Refunds are issued to the original payment method within 5 business days. "
                  "Digital goods can be refunded within 14 days of purchase.",
    "shipping.md": "Standard shipping takes 3 to 7 business days. "
                   "Express shipping takes 1 to 2 business days and costs 12 dollars.",
    "passwords.md": "To reset a password, open Settings and choose Security. "
                    "A reset link is sent to the account email and expires after 30 minutes.",
    "warranty.md": "Hardware carries a 24 month warranty. "
                   "The warranty does not cover water damage or accidental drops.",
}


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _rank(question):
    q = _words(question)
    scored = sorted(DOCS.items(), key=lambda kv: len(q & _words(kv[1])), reverse=True)
    return [(name, text) for name, text in scored if q & _words(text)]


def _best_sentence(question, text):
    q = _words(question)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return max(sentences, key=lambda s: len(q & _words(s)))


def _respond(question, pick_sentence):
    ranked = _rank(question)[:2]
    if not ranked:
        return {"answer": "I could not find this in the documents.", "citations": []}
    return {
        "answer": pick_sentence(question, ranked[0][1]),
        "citations": [{"source": name, "text": text} for name, text in ranked],
    }


def answer(question):
    return _respond(question, _best_sentence)


def answer_v0(question):
    return _respond(question, lambda q, text: re.split(r"(?<=[.!?])\s+", text)[0])
