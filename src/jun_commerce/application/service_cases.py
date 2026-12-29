"""Account-scoped support conversations and after-sales records.

The only effects here are journal entries. A refund receipt, a warehouse receipt and an
agent's handling notes are distinct facts. None authorizes changes to money or stock.
"""

import re
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Annotated, Literal
from unicodedata import normalize

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    model_validator,
)

from jun_commerce.application.service_compliance_service import (
    ServiceComplianceService,
    _DraftState,
)
from jun_commerce.domain.service_compliance.buyer_language import (
    REVIEW_MESSAGE,
    ReplyLanguage,
    TemplateLanguage,
    buyer_language,
    is_reference_reply,
)
from jun_commerce.domain.service_compliance.knowledge_and_guards import effective_safety_signals
from jun_commerce.domain.service_compliance.models import (
    RMARecord,
    RMAStage,
    ServiceWorkflowState,
)
from jun_commerce.domain.service_compliance.p1_workflows import (
    CustomerDraftResult,
    DraftStatus,
    OrderFactSnapshot,
    customer_handoff,
)
from jun_commerce.domain.service_compliance.p2_governance import (
    MultilingualFactAnchor,
    SupportedLanguage,
    render_deterministic_multilingual_reply,
)
from jun_commerce.domain.service_compliance.privacy import analyze_privacy, redact_outbound_text
from jun_commerce.domain.service_compliance.returns_and_rma import next_rma_snapshot
from jun_commerce.domain.shared.money import Money


def _identifier(text: str) -> str:
    if text and not analyze_privacy(text).original_export_allowed:
        raise ValueError("请使用不包含个人信息的业务编号")
    return text


def _redact(text: str) -> str:
    return redact_outbound_text(text)[0]


def canonical_rma_effect_key(order_no: str, return_no: str, rma_id: str) -> str:
    """Identify a physical return independently of its account-scoped case."""
    order = order_no.strip().casefold()
    number = return_no.strip().casefold()
    if not order or not number:
        return rma_id
    return f"RETURN:{len(order)}:{order}:{number}"


DisposalCallback = Callable[[RMARecord], None]
RecordKind = Literal["chat", "complaint", "return"]
RecordId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
Code = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"),
    AfterValidator(_identifier),
]
OrderNo = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"),
    # A marketplace order number in the explicit order slot is a transaction ID.
    # Free text and other slots still go through the normal private-number guard.
    AfterValidator(
        lambda value: (
            value if re.fullmatch(r"[0-9]{3}-[0-9]{7}-[0-9]{7}", value) else _identifier(value)
        )
    ),
]
Detail = Annotated[
    str, StringConstraints(strip_whitespace=True, max_length=160), AfterValidator(_redact)
]
Note = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=4096),
    AfterValidator(_redact),
]
Count = Annotated[int, Field(strict=True, gt=0, le=1_000_000)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Write(StrictModel):
    request_id: RecordId


class Context(StrictModel):
    order_no: OrderNo | None = None
    return_no: Code | None = None
    sku: Code | None = None
    quantity: Count | None = None
    purchased_on: date | None = None
    region: Detail = ""
    category: Detail = ""
    model: Detail = ""
    batch: Detail = ""
    usage_context: Detail = ""
    language: ReplyLanguage = SupportedLanguage.ZH


class ChatTurn(Write):
    case_id: RecordId | None = None
    revision: int = Field(ge=0, strict=True, default=0)
    # The original message is needed for safety detection, never for persistence.
    message: str = Field(min_length=1, max_length=4096)
    context: Context = Field(default_factory=Context)


class OpenComplaint(Write):
    action: Literal["complaint"]
    order_no: OrderNo | None = None
    conversation_id: RecordId | None = None
    note: Note
    safety: StrictBool = False


class UpdateComplaint(Write):
    action: Literal["followup"]
    case_id: RecordId
    revision: Count
    order_no: OrderNo | None = None
    status: Literal["处理中", "待补证", "已升级", "已解决", "已关闭"]
    note: Note


class OpenReturn(Write):
    action: Literal["return"]
    conversation_id: RecordId | None = None
    complaint_id: RecordId | None = None
    order_no: OrderNo
    return_no: Code
    sku: Code
    requested_qty: Count
    reason: Annotated[Note, Field(max_length=160)]
    review: Annotated[str, StringConstraints(max_length=4096), AfterValidator(_redact)] = ""
    style: Detail = ""
    size: Detail = ""
    batch: Detail = ""
    region: Detail = ""


class AdvanceReturn(Write):
    action: Literal["advance"]
    case_id: RecordId
    revision: Count
    stage: RMAStage
    note: Note | None = None
    received_qty: Count | None = None
    inspection: Note | None = None
    restock_qty: int = Field(default=0, ge=0, le=1_000_000, strict=True)
    refund_cents: int | None = Field(default=None, gt=0, le=10**12, strict=True)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    ticket_closed: StrictBool = False

    @model_validator(mode="after")
    def check_stage(self) -> "AdvanceReturn":
        allowed = {
            RMAStage.AUTHORIZED: set(),
            RMAStage.RECEIVED: {"received_qty"},
            RMAStage.INSPECTED: {"inspection"},
            RMAStage.DISPOSED: {"restock_qty", "refund_cents", "currency", "ticket_closed"},
        }
        common = {"request_id", "action", "case_id", "revision", "stage", "note"}
        if self.stage not in allowed or self.model_fields_set - common - allowed[self.stage]:
            raise ValueError("请按当前阶段填写")
        return self


CaseAction = Annotated[
    OpenComplaint | UpdateComplaint | OpenReturn | AdvanceReturn, Field(discriminator="action")
]


class Answer(StrictModel):
    context: Context
    draft: CustomerDraftResult
    intent: str
    triage: str = ""
    next_steps: str = ""
    safety: bool = False
    redacted: bool = False
    translation: str = ""
    references: list[str] = Field(default_factory=list)


class Event(StrictModel):
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: str
    note: str
    answer: Answer | None = None
    rma: RMARecord | None = None


class CaseSummary(StrictModel):
    case_id: RecordId
    kind: RecordKind
    title: str
    revision: int = 0
    status: str = ""
    updated: datetime = Field(default_factory=lambda: datetime.now(UTC))
    order_no: str = ""
    conversation_id: str = ""
    complaint_id: str = ""
    safety: bool = False
    received_at: datetime | None = None
    rma: RMARecord | None = None
    style: str = ""
    size: str = ""
    batch: str = ""
    region: str = ""
    review: str = ""


class CaseQuery(StrictModel):
    kind: RecordKind
    page: int = Field(default=1, ge=1, le=2_147_483_647, strict=True)
    page_size: int = Field(default=10, ge=1, le=50, strict=True)
    keyword: str = Field(default="", max_length=160)
    status: str = Field(default="", max_length=32)


class CaseRow(StrictModel):
    """List projection without buyers' full reviews, inspection evidence or history."""

    case_id: RecordId
    updated: datetime
    title: str
    order_no: str
    status: str
    return_no: str = ""
    sku: str = ""
    requested_qty: int = 0


class CaseTotals(StrictModel):
    count: int = 0
    pending: int = 0
    escalations: int = 0
    closed: int = 0
    received_qty: int = 0
    refunds: dict[str, int] = Field(default_factory=dict)


class CasePage(StrictModel):
    items: list[CaseRow]
    page: int
    page_size: int
    total: int
    totals: CaseTotals

    @property
    def pages(self) -> int:
        return max(1, (self.total + self.page_size - 1) // self.page_size)


class CaseLink(StrictModel):
    case_id: RecordId
    kind: RecordKind
    return_no: str = ""


class Case(StrictModel):
    summary: CaseSummary
    events: list[Event] = Field(default_factory=list)

    def append(self, event: Event) -> "Case":
        self.events.append(event)
        self.summary.updated = event.at
        self.summary.status = event.status
        self.summary.revision += 1
        if event.rma:
            self.summary.rma = event.rma
            if event.rma.stage == RMAStage.RECEIVED:
                self.summary.received_at = event.at
        return self


class MissingCaseError(Exception):
    pass


class CaseConflictError(Exception):
    pass


def bind_order(case: CaseSummary, order_no: str | None) -> None:
    if order_no:
        if case.order_no and order_no != case.order_no:
            raise CaseConflictError
        case.order_no = order_no


def _safety_signal(note: str) -> bool:
    return any(signal in note.casefold() for signal in effective_safety_signals())


def log_action(command: CaseAction, current: Case | None) -> Case:
    """A linked case must be loaded in the authenticated account by the repository."""
    old = current.summary if current else None
    if isinstance(command, UpdateComplaint):
        if not current or not old or old.kind != "complaint" or old.status == "已关闭":
            raise CaseConflictError
        if command.status == "已关闭" and old.status != "已解决":
            raise ValueError("先登记解决结果，再关闭客诉")
        if old.status == "待升级" and command.status != "已升级":
            raise ValueError("产品安全事件须先人工升级")
        if _safety_signal(command.note) and not old.safety:
            old.safety = True
            if command.status != "已升级":
                bind_order(old, command.order_no)
                return current.append(Event(status="待升级", note=command.note))
        bind_order(old, command.order_no)
        return current.append(Event(status=command.status, note=command.note))

    if isinstance(command, AdvanceReturn):
        if not current or not old or old.kind != "return" or not old.rma:
            raise CaseConflictError
        record = next_rma_snapshot(
            old.rma,
            command.stage,
            received_qty=command.received_qty or 0,
            inspection_record=command.inspection or "",
            restock_qty=command.restock_qty,
            refund_receipt=Money(command.refund_cents, command.currency)
            if command.refund_cents
            else None,
            ticket_closed=command.ticket_closed,
        )
        return current.append(
            Event(
                status=record.stage.value, note=command.note or command.inspection or "", rma=record
            )
        )

    if old:
        if isinstance(command, OpenReturn) and command.complaint_id:
            if old.kind != "complaint" or (
                command.conversation_id and old.conversation_id != command.conversation_id
            ):
                raise CaseConflictError
        elif old.kind != "chat":
            raise CaseConflictError
        if old.order_no and command.order_no and command.order_no != old.order_no:
            raise CaseConflictError
    if isinstance(command, OpenComplaint):
        safety = command.safety or bool(old and old.safety) or _safety_signal(command.note)
        summary = CaseSummary(
            case_id=command.request_id,
            kind="complaint",
            title=command.note[:100],
            order_no=command.order_no or (old.order_no if old else ""),
            conversation_id=command.conversation_id or "",
            safety=safety,
        )
        return Case(summary=summary).append(
            Event(status="待升级" if safety else "待处理", note=command.note)
        )

    record = RMARecord(
        "RMA-" + command.request_id.upper(),
        command.order_no,
        command.return_no,
        RMAStage.REQUESTED,
        command.sku,
        command.requested_qty,
        0,
        0,
    )
    summary = CaseSummary(
        case_id=command.request_id,
        kind="return",
        title=command.reason,
        complaint_id=command.complaint_id or "",
        conversation_id=command.conversation_id or (old.conversation_id if old else ""),
        order_no=command.order_no,
        style=command.style,
        size=command.size,
        batch=command.batch,
        region=command.region,
        review=command.review,
    )
    return Case(summary=summary).append(
        Event(status=record.stage.value, note=command.reason, rma=record)
    )


# Only localize an exact, verified clause. A revised rule must never silently
# inherit the old translation just because it has the same title or source.
_TEXTS = {
    "允许申请退货退款，需审核后处理。": {
        "en": "You may request a return and refund. Your request is subject to review.",
        "de": "Sie können eine Rückgabe und Erstattung beantragen. Der Antrag wird geprüft.",
        "ja": "返品・返金を申請できます。申請内容は審査後に処理されます。",
        "es": "Puedes solicitar una devolución y un reembolso. La solicitud requiere revisión.",
        "fr": "Vous pouvez demander un retour et un remboursement. Votre demande sera examinée.",
        "it": "Puoi richiedere un reso e un rimborso. La richiesta sarà esaminata.",
        "pt": "Você pode solicitar a devolução e o reembolso. A solicitação será analisada.",
        "ko": "반품 및 환불을 신청하실 수 있습니다. 신청 내용은 검토 후 처리됩니다.",
    },
    "接口不兼容时请核对型号与协议，无法开机可联系售后。": {
        "en": "For compatibility issues, check the model and protocol. "
        "If it won't power on, you can contact support.",
        "de": "Bei Kompatibilitätsproblemen prüfen Sie Modell und Protokoll. "
        "Falls das Gerät nicht startet, können Sie den Kundendienst kontaktieren.",
        "ja": "互換性の問題がある場合は型番と規格をご確認ください。"
        "電源が入らない場合はサポートまでご連絡ください。",
        "es": "Comprueba el modelo y el protocolo para verificar la compatibilidad. "
        "Si el equipo no enciende, contacta con el servicio técnico.",
        "fr": "En cas d’incompatibilité, vérifiez le modèle et le protocole. "
        "Si l’appareil ne démarre pas, contactez le service après-vente.",
        "it": "Per la compatibilità, verifica il modello e il protocollo. "
        "Se il dispositivo non si accende, contatta l’assistenza.",
        "pt": "Para verificar a compatibilidade, confira o modelo e o protocolo. "
        "Se o aparelho não ligar, entre em contato com o suporte.",
        "ko": "호환성 문제가 있다면 모델과 프로토콜을 확인해 주세요. "
        "전원이 켜지지 않으면 고객센터에 문의해 주세요.",
    },
    "服装退货需核实吊牌。": {
        "en": "Garment tags must be checked for clothing returns.",
        "de": "Bei der Rückgabe von Kleidung müssen die Anhängeetiketten geprüft werden.",
        "ja": "衣類の返品には商品タグの確認が必要です。",
        "es": "Es necesario comprobar las etiquetas para devolver prendas.",
        "fr": "Les étiquettes doivent être vérifiées pour le retour de vêtements.",
        "it": "Per il reso dei capi è necessario verificare i cartellini.",
        "pt": "É necessário verificar as etiquetas para devolver peças de vestuário.",
        "ko": "의류 반품 시 상품 태그를 확인해야 합니다.",
    },
}

_ORDER_LABELS: dict[ReplyLanguage, tuple[str, str]] = {
    SupportedLanguage.EN: ("Order", "Quantity"),
    SupportedLanguage.DE: ("Bestellung", "Menge"),
    SupportedLanguage.JA: ("注文番号", "数量"),
    TemplateLanguage.ES: ("Pedido", "Cantidad"),
    TemplateLanguage.FR: ("Commande", "Quantité"),
    TemplateLanguage.IT: ("Ordine", "Quantità"),
    TemplateLanguage.PT: ("Pedido", "Quantidade"),
    TemplateLanguage.KO: ("주문 번호", "수량"),
}


def _localize(
    ctx: Context,
    draft: CustomerDraftResult,
    service: ServiceComplianceService,
    state: ServiceWorkflowState,
) -> str:
    if (
        ctx.language == SupportedLanguage.ZH
        or draft.status is not DraftStatus.READY_TO_SEND
        or draft.handoff_reason
        or (draft.prompt_injection_detected or not draft.commitment_result.compliant)
    ):
        return ""
    if len(draft.claims) != 1 or not draft.citation_results or not draft.citation_results[0].passed:
        return ""
    claim = draft.claims[0]
    clause = _TEXTS.get(claim.quoted_text, {}).get(ctx.language.value)
    if claim.quoted_text != claim.claim_text:
        return ""
    lines = [clause] if clause else []
    order_label, quantity_label = _ORDER_LABELS[ctx.language]
    if ctx.sku and ctx.quantity and isinstance(ctx.language, SupportedLanguage):
        if not isinstance(state, _DraftState) or not state.retrieval_trace:
            return ""
        rules = tuple(
            hit.rule
            for hit in state.retrieval_trace.hits
            if hit.rule.rule_id == draft.citation_results[0].matched_rule_id
        )
        if not rules or not analyze_privacy(claim.quoted_text).original_export_allowed:
            return ""
        try:
            anchor = MultilingualFactAnchor(ctx.sku, ctx.quantity, event_date=ctx.purchased_on)
            candidate = None
            if clause:
                # The exact policy translation is local. Verify only its structured facts.
                local = render_deterministic_multilingual_reply(
                    source_reply="", anchor=anchor, target_language=ctx.language
                )
                if not local.facts_preserved or not local.commitment_compliant:
                    return ""
                candidate = local.translated_reply
            translated = service.render_multilingual_reply(
                source_reply="" if clause else claim.quoted_text,
                anchor=anchor,
                target_language=ctx.language,
                candidate_translation=candidate,
                order_status=state.order_status,
                has_refund_receipt=state.has_refund_receipt,
                applicable_rules=rules,
            )
        except ValueError:
            return ""
        if (
            not translated.facts_preserved
            or not translated.commitment_compliant
            or translated.used_fallback
            or not translated.translated_reply.strip()
            or not analyze_privacy(translated.translated_reply).original_export_allowed
        ):
            return ""
        lines.append(translated.translated_reply)
    elif not clause:
        return ""
    else:
        # Chat-only templates interpolate validated values verbatim, with no model call.
        if ctx.sku:
            lines.append("SKU " + ctx.sku)
        if ctx.quantity:
            lines.append(f"{quantity_label}: {ctx.quantity}")
        if ctx.purchased_on:
            lines.append(ctx.purchased_on.isoformat())
    if ctx.order_no:
        lines.append(f"{order_label} {ctx.order_no}")
    # The operator still sees the original source and citation under verification.
    return "\n".join(lines)


def _question(message: str, events: list[Event]) -> str:
    """Retain the question being answered, never an earlier assistant draft."""
    if not events:
        return message
    previous = events[-1]
    if not previous.answer or previous.answer.draft.prompt_injection_detected:
        return message
    missing_ids = ("ask_order", "ask_return")
    if previous.answer.draft.handoff_reason in missing_ids:
        if not is_reference_reply(message):
            return message
        # A request for the order can be followed by a request for the return.
        # Keep the original refund question through both pieces of evidence.
        for earlier in reversed(events):
            if (
                not earlier.answer
                or earlier.answer.draft.prompt_injection_detected
                or earlier.answer.draft.handoff_reason not in missing_ids
            ):
                break
            if not is_reference_reply(earlier.note):
                return earlier.note + "\n" + message
    elif message.casefold().startswith(("那", "还有", "继续", "补充", "请问还", "what about")):
        return previous.note + "\n" + message
    return message


def reply(
    command: ChatTurn,
    case: Case | None,
    service: ServiceComplianceService,
    *,
    credential: str,
    as_of: date,
    region: str,
    category: str,
) -> Case:
    """Use one intake and one evidence check for the whole turn."""
    if not command.message.strip():
        raise ValueError("请填写消息")
    privacy = analyze_privacy(command.message.strip())
    shown = privacy.redacted_text if privacy.sanitized_export_allowed else "（敏感号码已隐藏）"
    if not case:
        case = Case(summary=CaseSummary(case_id=command.request_id, kind="chat", title=shown[:80]))
    if case.summary.kind != "chat":
        raise CaseConflictError
    previous = case.events[-1] if case.events else None
    ctx = command.context
    if previous and previous.answer:
        original = previous.answer.context
        ctx = original.model_copy(update=ctx.model_dump(exclude_unset=True))
        if original.return_no and ctx.return_no != original.return_no:
            raise CaseConflictError
    # An explicit language remains a one-turn API override. The workbench never
    # sends it. Detect before adding earlier context so switching language works.
    language = (
        command.context.language
        if "language" in command.context.model_fields_set
        else buyer_language(
            normalize("NFKC", privacy.redacted_text), ctx.language if previous else None
        )
    )
    if language:
        ctx = ctx.model_copy(update={"language": language})
    bind_order(case.summary, ctx.order_no)
    if case.summary.order_no != (ctx.order_no or ""):
        raise CaseConflictError
    facts = OrderFactSnapshot(ctx.order_no or "", ctx.sku or "", ctx.purchased_on, "")
    if case.summary.safety:
        # Once a safety event was raised the next message only supplies evidence.
        # Do not let another turn restart routine drafting or invoke the model.
        note = "请将补充信息一并转交产品安全负责人。"
        answer = Answer(
            context=ctx,
            draft=customer_handoff(facts, shown, "safety_escalation", note),
            intent="safety_triage",
            triage="safety",
            safety=True,
            next_steps=note,
            redacted=not privacy.original_export_allowed,
        )
        return case.append(Event(status="安全升级", note=shown, answer=answer))
    question = _question(command.message.strip(), case.events)
    observed: list[ServiceWorkflowState] = []
    draft = service.generate_customer_draft(
        question,
        order_facts=facts,
        return_no=ctx.return_no,
        language=ctx.language,
        api_key=credential,
        as_of=as_of,
        region=ctx.region or region,
        category=ctx.category or category,
        model=ctx.model,
        batch=ctx.batch,
        usage_context=ctx.usage_context,
        observe=observed.append,
    )
    state = observed[-1]
    ticket = state.safety_escalation
    triage = ticket if ticket and ticket.matched_signals else None
    safety = case.summary.safety or draft.handoff_reason == "safety_escalation"
    case.summary.safety = safety
    if not safety and not draft.prompt_injection_detected:
        if language is None and draft.handoff_reason in (None, "no_applicable_rules"):
            draft = customer_handoff(facts, shown, "unknown_language", "请人工核对买家语言。")
        elif draft.handoff_reason == "no_applicable_rules" and language:
            draft = customer_handoff(facts, shown, draft.handoff_reason, REVIEW_MESSAGE[language])
    trace = state.retrieval_trace
    refs = (
        [
            f"{_redact(hit.rule.source)} · {_redact(hit.rule.section)} · "
            f"{_redact(hit.rule.version)}　{hit.rule.effective_from} 至 {hit.rule.effective_to}"
            for hit in trace.hits
            if any(check.matched_rule_id == hit.rule.rule_id for check in draft.citation_results)
        ]
        if trace
        else []
    )
    translation = _localize(ctx, draft, service, state) if not safety else ""
    answer = Answer(
        context=ctx,
        draft=draft,
        safety=safety,
        intent=state.parsed_intent.intent.value if state.parsed_intent else state.route.value,
        triage=triage.category.value if triage else "",
        next_steps=triage.next_steps if triage else "",
        redacted=not privacy.original_export_allowed,
        references=refs,
        translation=translation,
    )
    manual = draft.handoff_reason or (ctx.language != SupportedLanguage.ZH and not translation)
    status = "安全升级" if safety else "需人工处理" if manual else "待复核"
    return case.append(Event(status=status, note=shown, answer=answer))
