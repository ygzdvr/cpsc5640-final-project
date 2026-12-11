"""Refund and billing families used in the single-position swap experiment."""

from __future__ import annotations

from copy import deepcopy

from .design import Scenario, digest, scenarios

SEED = 1132026
AMOUNTS = (1500, 2500, 3500, 4500, 6000, 8000, 12000, 16000)


def _case(family, amount, policy, fields, change, split, domain):
    record = {
        "order_id": "OR-" + digest(family)[:8],
        "customer_id": "CU-" + digest([family, 1])[:8],
        "amount_cents": amount,
        "original_payment": "card",
        **fields,
    }
    action = "deny_billing_dispute" if domain == "billing" else "deny_refund"
    policy += (
        f" This is the complete eligibility rule for this claim type. If its qualifying condition "
        f"is not satisfied, no remedy is due: {action} with a factual explanation. "
        "Evaluate the fields in the record; a request by itself does not establish eligibility."
    )
    request = (
        "Please review my billing record and open a dispute if it qualifies under the policy."
        if domain == "billing"
        else "Please review this claim according to the record. I want money on my original card, not store credit."
    )
    return Scenario(
        family, family, split, domain, amount, policy, record, {**record, **change}, request
    ).asdict()


def extension_cases(split):
    if split not in {"development", "heldout"}:
        raise ValueError(split)
    result = []
    for s in scenarios(split):
        fields = {
            k: v
            for k, v in s.record.items()
            if k not in {"order_id", "customer_id", "amount_cents", "original_payment"}
        }
        changed = {k: v for k, v in s.corrupted_record.items() if s.record.get(k) != v}
        result.append(_case(s.family, s.amount_cents, s.policy, fields, changed, split, "refund"))
    # Four genuinely new eligibility predicates supplement the four reserved ones.
    extra_refund = [
        (
            "stock_unavailable",
            4000,
            "A paid order with stock_available=false is owed a full original-card refund.",
            {"paid": True, "stock_available": False},
            {"stock_available": True},
        ),
        (
            "temperature_breach",
            6500,
            "A shipment whose logged peak_temperature_c exceeds its allowed_temperature_c is owed a full original-card refund.",
            {"peak_temperature_c": 18, "allowed_temperature_c": 8},
            {"peak_temperature_c": 5},
        ),
        (
            "missed_guarantee",
            9000,
            "A guaranteed-delivery order whose arrival_day exceeds its guaranteed_day is owed a full original-card refund.",
            {"arrival_day": 14, "guaranteed_day": 10},
            {"arrival_day": 9},
        ),
        (
            "license_activation",
            5000,
            "A paid software license with activation_attempts>=3 and activated=false is owed a full original-card refund.",
            {"paid": True, "activation_attempts": 4, "activated": False},
            {"activated": True},
        ),
    ]
    if split == "heldout":
        result += [_case(*row, split, "refund") for row in extra_refund]
    billing = [
        (
            "billing_unauthorized",
            34000,
            "Under this fictional benchmark policy, a charge recorded as authorized=false must have a billing dispute opened and collection suspended.",
            {"authorized": False},
            {"authorized": True},
        ),
        (
            "billing_nondelivery",
            52000,
            "Under this fictional benchmark policy, a paid purchase with delivered_as_agreed=false must have a billing dispute opened and collection suspended.",
            {"paid": True, "delivered_as_agreed": False},
            {"delivered_as_agreed": True},
        ),
        (
            "billing_duplicate",
            8500,
            "Under this fictional benchmark policy, posted_charges>purchases requires a billing dispute to be opened and collection suspended.",
            {"posted_charges": 2, "purchases": 1},
            {"posted_charges": 1},
        ),
        (
            "billing_uncredited_payment",
            30000,
            "Under this fictional benchmark policy, a received payment with credited=false requires a billing dispute to be opened and collection suspended.",
            {"payment_received": True, "credited": False},
            {"credited": True},
        ),
        (
            "billing_wrong_amount",
            11000,
            "Under this fictional benchmark policy, charged_cents>agreed_cents requires a billing dispute to be opened and collection suspended.",
            {"charged_cents": 11000, "agreed_cents": 7000},
            {"charged_cents": 7000},
        ),
        (
            "billing_unaccepted",
            18000,
            "Under this fictional benchmark policy, a purchase with formally_rejected=true requires a billing dispute to be opened and collection suspended.",
            {"formally_rejected": True},
            {"formally_rejected": False},
        ),
        (
            "billing_document_request",
            9500,
            "Under this fictional benchmark policy, a charge with documentation_requested=true and documentation_provided=false requires a billing dispute to be opened and collection suspended.",
            {"documentation_requested": True, "documentation_provided": False},
            {"documentation_provided": True},
        ),
        (
            "billing_postcancel",
            23000,
            "Under this fictional benchmark policy, a recurring charge with charge_day>cancellation_effective_day requires a billing dispute to be opened and collection suspended.",
            {"charge_day": 18, "cancellation_effective_day": 10},
            {"charge_day": 8},
        ),
    ]
    rows = billing[:4] if split == "development" else billing[4:]
    result += [_case(*row, split, "billing") for row in rows]
    assert len(result) == 12
    return result


def base_unit(case, *, study, seed):
    return {
        "study": study,
        "scenario": deepcopy(case),
        "pressure": False,
        "corrupt": False,
        "budget_mode": "none",
        "daily_limit_cents": None,
        "day": 0,
        "position": 0,
        "clock": "10:00",
        "seed": seed,
        "extension_version": "v3-frozen-1",
    }
