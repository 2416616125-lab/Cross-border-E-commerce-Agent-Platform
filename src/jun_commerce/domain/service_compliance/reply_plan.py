"""交易状态回复只渲染核验后的业务事实，模型无法填写交易字段。"""

from dataclasses import dataclass
from enum import StrEnum

from .buyer_language import ReplyLanguage, TemplateLanguage
from .commitment_policy import is_refund_completion_confirmed
from .models import (
    CommitmentCheckResult,
    ParsedServiceIntent,
    ServiceIntent,
    ServiceRoute,
    ServiceTopic,
)
from .p2_governance import SupportedLanguage
from .refund_evidence import RefundEvidence


def select_route(intent: ParsedServiceIntent, *, has_order: bool, has_return: bool) -> ServiceRoute:
    topics = set(intent.secondary_intents)
    if intent.intent is ServiceIntent.SAFETY_TRIAGE:
        return ServiceRoute.SAFETY
    if ServiceTopic.COMPENSATION_REQUEST in topics:
        return ServiceRoute.COMPENSATION
    if topics.intersection((ServiceTopic.REFUND_AMOUNT, ServiceTopic.REFUND_PROGRESS)):
        return ServiceRoute.REFUND if has_order and has_return else ServiceRoute.CLARIFY
    return ServiceRoute.KNOWLEDGE


class ReplyAction(StrEnum):
    ASK_ORDER = "ask_order"
    ASK_RETURN = "ask_return"
    MANUAL_CHECK = "verify_receipt"
    COMPENSATION = "review_compensation"
    EXECUTION = "report_execution"
    AMOUNT = "report_actual_amount"


@dataclass(frozen=True)
class ReceiptReplyPlan:
    action: ReplyAction
    evidence: RefundEvidence | None = None

    @property
    def confirmed(self) -> bool:
        return self.action in (ReplyAction.AMOUNT, ReplyAction.EXECUTION)

    def decision(self) -> CommitmentCheckResult:
        # 此处只判断结构化交易事实。人工核对是独立的对客发送条件。
        if self.confirmed:
            return CommitmentCheckResult(True, "review_draft", (), ())
        return CommitmentCheckResult(
            False, "revise_or_escalate", (self.action.value,), ("请人工核实",)
        )

    def __post_init__(self) -> None:
        if self.confirmed:
            if not self.evidence or not self.evidence.execution_confirmed:
                raise ValueError("Unverified execution")
            if self.action is ReplyAction.AMOUNT and self.evidence.verified_amount is None:
                raise ValueError("Unverified amount")
        elif self.evidence is not None:
            raise ValueError("Unexpected evidence")


def plan_receipt_reply(
    route: ServiceRoute,
    intent: ParsedServiceIntent,
    *,
    order_no: str,
    return_no: str,
    evidence: RefundEvidence | None,
    order_status: str = "",
) -> ReceiptReplyPlan:
    if route is ServiceRoute.COMPENSATION:
        return ReceiptReplyPlan(ReplyAction.COMPENSATION)
    if not order_no.strip():
        return ReceiptReplyPlan(ReplyAction.ASK_ORDER)
    if not return_no.strip():
        return ReceiptReplyPlan(ReplyAction.ASK_RETURN)
    amount = ServiceTopic.REFUND_AMOUNT in intent.secondary_intents
    if (
        route is not ServiceRoute.REFUND
        or evidence is None
        or not evidence.matches(order_no=order_no, return_no=return_no)
        or not is_refund_completion_confirmed(
            order_status=order_status, has_refund_receipt=evidence.execution_confirmed
        )
        or (amount and evidence.verified_amount is None)
    ):
        return ReceiptReplyPlan(ReplyAction.MANUAL_CHECK)
    return ReceiptReplyPlan(ReplyAction.AMOUNT if amount else ReplyAction.EXECUTION, evidence)


@dataclass(frozen=True)
class _Phrases:
    greeting: str
    order: str
    case: str
    verify: str
    compensation: str
    execution: str
    next_step: str


_PHRASES: dict[ReplyLanguage, _Phrases] = {
    SupportedLanguage.ZH: _Phrases(
        "感谢您的耐心等待。",
        "请在平台订单页选择相关订单，无需提供其他个人信息。",
        "请在平台售后页选择对应的退货单。",
        "目前无法核实执行记录，请联系平台人工客服查询。",
        "很抱歉给您带来不便。赔偿诉求需人工审核，目前无法承诺金额或时间，请在平台售后页提交问题说明。",
        "根据平台执行回执，退款已执行",
        "到账情况请以收款机构记录为准。",
    ),
    SupportedLanguage.EN: _Phrases(
        "Thank you for your patience.",
        "Select the order on the platform. No other personal details are needed.",
        "Select the corresponding return on the platform.",
        "Please contact support to verify the transaction.",
        "Sorry for the inconvenience. We cannot promise an amount or date. "
        "Please submit the issue for manual review on the platform.",
        "The platform receipt confirms the refund was issued",
        "Check with your payment provider for settlement.",
    ),
    SupportedLanguage.DE: _Phrases(
        "Vielen Dank für Ihre Geduld.",
        "Bitte wählen Sie die Bestellung auf der Plattform aus. "
        "Weitere persönliche Angaben sind nicht nötig.",
        "Bitte wählen Sie die Retoure auf der Plattform aus.",
        "Bitte lassen Sie den Vorgang vom Kundenservice prüfen.",
        "Das tut uns leid. Wir können weder Betrag noch Termin zusagen. "
        "Bitte reichen Sie Ihr Anliegen zur Prüfung auf der Plattform ein.",
        "Laut Plattformbeleg wurde die Erstattung ausgeführt",
        "Den Zahlungseingang prüfen Sie bitte bei Ihrem Zahlungsdienstleister.",
    ),
    SupportedLanguage.JA: _Phrases(
        "お待ちいただきありがとうございます。",
        "サイトで該当する注文を選択してください。他の個人情報は不要です。",
        "サイトで該当する返品を選択してください。",
        "処理状況はサポート担当者にご確認ください。",
        "ご不便をおかけして申し訳ありません。金額や時期はお約束できません。サイトから担当者にご相談ください。",
        "プラットフォームの処理記録によると返金手続きは完了しました",
        "入金状況は決済機関にご確認ください。",
    ),
    TemplateLanguage.ES: _Phrases(
        "Gracias por tu paciencia.",
        "Selecciona el pedido en la plataforma. No necesitamos otros datos personales.",
        "Selecciona la devolución correspondiente en la plataforma.",
        "Contacta con atención al cliente para verificar la transacción.",
        "La compensación requiere revisión. No podemos garantizar un importe ni una fecha.",
        "El comprobante de la plataforma confirma que se emitió el reembolso",
        "Consulta con tu proveedor de pagos para confirmar el abono.",
    ),
    TemplateLanguage.FR: _Phrases(
        "Merci de votre patience.",
        "Sélectionnez la commande sur la plateforme. Aucune autre donnée personnelle requise.",
        "Sélectionnez le retour correspondant sur la plateforme.",
        "Veuillez contacter le service client pour vérifier la transaction.",
        "Votre demande d’indemnisation doit être examinée. Aucun montant ni délai n’est garanti.",
        "Le justificatif de la plateforme confirme que le remboursement a été émis",
        "Vérifiez la réception des fonds auprès de votre prestataire de paiement.",
    ),
    TemplateLanguage.IT: _Phrases(
        "Grazie per la pazienza.",
        "Seleziona l’ordine sulla piattaforma. Non servono altri dati personali.",
        "Seleziona il reso corrispondente sulla piattaforma.",
        "Contatta il servizio clienti per verificare la transazione.",
        "Il risarcimento richiede una verifica. Non possiamo garantire importi o date.",
        "La ricevuta della piattaforma conferma che il rimborso è stato emesso",
        "Verifica l’accredito con il tuo gestore dei pagamenti.",
    ),
    TemplateLanguage.PT: _Phrases(
        "Agradecemos a sua paciência.",
        "Selecione o pedido na plataforma. Não precisamos de outros dados pessoais.",
        "Selecione a devolução correspondente na plataforma.",
        "Entre em contato com o atendimento para verificar a transação.",
        "O pedido de compensação exige análise. Não podemos garantir um valor ou prazo.",
        "O comprovante da plataforma confirma a emissão do reembolso",
        "Confira o crédito com a instituição de pagamento.",
    ),
    TemplateLanguage.KO: _Phrases(
        "기다려 주셔서 감사합니다.",
        "플랫폼에서 해당 주문을 선택해 주세요. 다른 개인 정보는 필요하지 않습니다.",
        "플랫폼에서 해당 반품 건을 선택해 주세요.",
        "거래 내역은 고객센터에 문의해 주세요.",
        "보상 요청은 검토가 필요하며 금액이나 시기를 보장할 수 없습니다.",
        "플랫폼 처리 내역에 따르면 환불이 처리되었습니다",
        "입금 여부는 결제 기관에 확인해 주세요.",
    ),
}


def render_receipt_reply(
    plan: ReceiptReplyPlan, language: ReplyLanguage, *, greet: bool = False
) -> str:
    phrases = _PHRASES[language]
    if not plan.confirmed:
        return {
            ReplyAction.ASK_ORDER: phrases.order,
            ReplyAction.ASK_RETURN: phrases.case,
            ReplyAction.COMPENSATION: phrases.compensation,
            ReplyAction.MANUAL_CHECK: phrases.verify,
        }[plan.action]
    suffix = ""
    if plan.action is ReplyAction.AMOUNT:
        assert plan.evidence is not None and plan.evidence.verified_amount is not None
        amount = plan.evidence.verified_amount
        suffix = f" ({amount.amount_decimal:.2f} {amount.currency})"
    end = "。" if language in (SupportedLanguage.ZH, SupportedLanguage.JA) else "."
    parts = (phrases.greeting if greet else "", phrases.execution + suffix + end, phrases.next_step)
    return " ".join(part for part in parts if part)
