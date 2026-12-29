"""Local language and terminology hints for the buyer conversation.

These hints neither identify a transaction nor supply a policy. Only a retrieved,
verified clause or an existing receipt plan is eligible for a matching template.
"""

import re
from enum import StrEnum

from .p2_governance import SupportedLanguage


class TemplateLanguage(StrEnum):
    """Chat-only locales. The general translation verifier has a narrower scope."""

    ES = "es"
    FR = "fr"
    IT = "it"
    PT = "pt"
    KO = "ko"


ReplyLanguage = SupportedLanguage | TemplateLanguage


def _words(text: str) -> set[str]:
    return set(text.split())


# Function words distinguish similar languages even when an English product name,
# a quoted identifier or an untranslated brand appears in the message.
_WORDS: dict[ReplyLanguage, set[str]] = {
    SupportedLanguage.EN: _words(
        "a am an and are can could do does don hello hi how i is it my please thanks thank "
        "the this to want what when where will would you your return returns returned refund "
        "refunded exchange order shipping package damaged missing broken help money size "
        "compatible charger policy delivery product item status support service delay hey "
        "arrive received waiting compensation pending returnable delivered cancel done here "
        "price battery power wrong not working warranty tracking provided good morning"
    ),
    SupportedLanguage.DE: _words(
        "aber am auf aus bitte das den der die ein eine einen einer für guten hallo ich ist "
        "kann kein keine können mein meine meinen meiner mit möchte muss nicht noch sie wie "
        "wo was wann wir zu danke vielen tag geld erstattung rückerstattung rückgabe "
        "rückgaberecht rückgabefrist rückgaberichtlinie rückgaberichtlinien retoure "
        "bestellung artikel ware paket zurückgeben zurückschicken zurücksenden defekt status "
        "erstattungsstatus erstattungsbetrag rückerstattungsstatus rückerstattungsbetrag "
        "zurück weitere lieferung lieferzeit antrag kosten hilfe abend morgen"
    ),
    TemplateLanguage.ES: _words(
        "hola buenos gracias cómo cuál qué cuándo dónde está quiero necesito puedo podría "
        "mi el una este esta los las un la de por favor para con pedido artículo producto "
        "devolver devolución devoluciones reembolso política cambio paquete llegó dañado "
        "compensación estado importe envío falta recibido tengo quisiera días"
    ),
    TemplateLanguage.FR: _words(
        "bonjour merci comment quand quelle quel puis je veux souhaite voudrais ma mon le "
        "les une des est et vous où pour sur du la de un commande article produit retour "
        "retours retourner renvoyer remboursement rembourser politique colis reçu "
        "salut bonsoir livraison pouvez montant indemnisation état pas arrivé avoir"
    ),
    TemplateLanguage.IT: _words(
        "ciao buongiorno grazie come quando dove vorrei voglio posso mio mia il gli del "
        "della una la un per fare ordine articolo prodotto reso resi restituire rimborso "
        "restituzione politica pacco ricevuto indietro importo risarcimento stato spedizione"
    ),
    TemplateLanguage.PT: _words(
        "olá obrigado obrigada como quando onde qual está quero posso meu minha uma um os "
        "as da do por favor para não pedido produto devolver devolução devoluções reembolso "
        "política encomenda recebi ajuda valor compensação entrega bom dia"
    ),
}
_CODE = re.compile(
    r"\[(?:email|phone|address|private_number|redacted)\]|\b(?=[\w.-]*\d)[\w.-]+\b",
    re.ASCII | re.I,
)
_RETURN = re.compile(
    r"\b(?:returns?|returning|returnable|refunds?|rückgabe\w*|"
    r"zurück(?:geben|schicken|senden)|retoure|"
    r"devolver|devoluci[oó]n(?:es)?|devoluç(?:ão|ões)|retours?|retourner|renvoyer|"
    r"reso|resi|restituire|restituzione|(?:rück)?erstattung|reembolso|rimborso|"
    r"remboursement|rembourser)\b|返品|返金|반품|환불|退貨|退款政策|(?:可以|能|想)退吗",
    re.I,
)


def buyer_language(text: str, previous: ReplyLanguage | None = None) -> ReplyLanguage | None:
    """Use this turn alone. Bare numbers, SKUs and punctuation carry no new language."""
    clean = _CODE.sub(" ", text)
    if re.search(r"[가-힣]", clean):
        return TemplateLanguage.KO
    if re.search(r"[ぁ-ヿ]|返品|返金|注文番号", clean):
        return SupportedLanguage.JA
    if re.search(r"[\u3400-\u9fff]", clean):
        return SupportedLanguage.ZH
    words = set(re.findall(r"[a-zÀ-ÿ]+", clean.casefold())) - {"sku", "rma", "asin", "id"}
    if not words:
        if re.search(r"[^\W\d_]", clean) and not clean.isascii():
            return None
        return previous or SupportedLanguage.ZH
    scores = {lang: len(words & common) for lang, common in _WORDS.items()}
    best = max(scores, key=lambda lang: scores[lang])
    if not scores[best]:
        if re.search(r"[äöüß]", clean, re.I):
            return SupportedLanguage.DE
        return previous if clean.strip().isupper() else None
    if previous and scores.get(previous) == scores[best]:
        return previous
    return best


def policy_query(text: str, semantic: str) -> str:
    """Bridge localized policy terms to the Chinese index without altering buyer evidence."""
    if _RETURN.search(text) and "退货" not in semantic:
        return f"退货政策 {semantic}"
    return semantic


def is_reference_reply(text: str) -> bool:
    """Only carry a refund question through short answers to a request for IDs."""
    return bool(
        re.fullmatch(
            r"(?:已(?:填写|补充|提供|选择)|补充好了|done|here it is|provided|"
            r"(?:(?:订单号|退货单号|注文番号|order(?: number)?|return number|bestellnummer)"
            r"(?:是|为| is)?\s*[:：#]?\s*)?"
            r"(?=[a-z0-9_.-]*\d)[a-z0-9][a-z0-9_.-]{0,63})[。.!！]?",
            text.strip(),
            re.I,
        )
    )


# These prompts are internal handoff previews, never verified policy replies.
REVIEW_MESSAGE: dict[ReplyLanguage, str] = {
    SupportedLanguage.ZH: "您好，能详细说说您遇到的问题吗？我们会根据具体情况核对。",
    SupportedLanguage.EN: "Could you share a few more details so we can look into this?",
    SupportedLanguage.DE: "Könnten Sie uns Ihr Anliegen etwas genauer beschreiben?",
    SupportedLanguage.JA: "確認のため、お困りの点をもう少し詳しく教えていただけますか？",
    TemplateLanguage.ES: "¿Puedes darnos más detalles para que revisemos tu solicitud?",
    TemplateLanguage.FR: "Pourriez-vous nous donner plus de détails sur votre demande ?",
    TemplateLanguage.IT: "Puoi darci più dettagli per aiutarci a verificare la tua richiesta?",
    TemplateLanguage.PT: "Pode nos dar mais detalhes para verificarmos a sua solicitação?",
    TemplateLanguage.KO: "확인을 위해 어떤 문제가 있는지 조금 더 자세히 알려 주시겠어요?",
}
