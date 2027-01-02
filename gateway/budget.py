"""Daily budget enforcement.

Window: Europe/London calendar day. All timestamps stored UTC; only the
window boundary uses the local timezone, because tenants think in
local-time days.

Concurrency note: this implementation has a check-then-write race window between
the budget read and the usage_log insert. Acceptable for low per-tenant concurrency.
The production upgrade is a per-tenant atomic counter in Redis, mirrored to
Postgres for audit. Same shape as the rate limiter's Lua-script pattern.
"""
from dataclasses import dataclass
from decimal import Decimal
from zoneinfo import ZoneInfo
from datetime import datetime, timedelta, time
from . import db
from .auth import Tenant
from .observability import meter
from .pricing import SIMULATED_MODELS
from opentelemetry import trace


LONDON = ZoneInfo("Europe/London")
UTC = ZoneInfo("UTC")


@dataclass
class BudgetCheck:
    allowed: bool
    spent_today_pence: Decimal
    budget_pence: Decimal
    estimated_cost_pence: Decimal
    retry_after_seconds: int   # seconds until midnight London if rejected


tracer = trace.get_tracer("plato-gateway")

budget_rejection_counter = meter.create_counter(
    "plato.budget.rejections",
    description="Requests rejected due to budget exhaustion",
)

budget_spent_gauge = meter.create_up_down_counter(
    "plato.budget.spent_pence",
    description="Cumulative pence spent today, by tenant",
)


def start_of_day_london_utc(now: datetime | None = None) -> datetime:
    """Return the UTC instant corresponding to midnight at the start of `now`'s
    Europe/London calendar day."""
    now_london = (now or datetime.now(LONDON)).astimezone(LONDON)
    start_of_day_london = datetime.combine(now_london.date(), time.min, tzinfo=LONDON)
    return start_of_day_london.astimezone(UTC)


def _seconds_until_midnight_london(now: datetime | None = None) -> int:
    """Seconds until the next Europe/London midnight.

    Converts both endpoints to UTC before subtracting so spring-forward (23h)
    and fall-back (25h) days produce exact elapsed durations instead of PEP 495
    wall-clock differences.
    """
    now_london = (now or datetime.now(LONDON)).astimezone(LONDON)
    tomorrow_midnight = datetime.combine(
        now_london.date() + timedelta(days=1), time.min, tzinfo=LONDON,
    )
    seconds = int((tomorrow_midnight.astimezone(UTC) - now_london.astimezone(UTC)).total_seconds())
    return max(1, seconds)


async def _spent_today_pence(tenant_id: str, now: datetime | None = None) -> Decimal:
    """Sum cost_pence for this tenant since today's midnight in Europe/London,
    converted to UTC for the query."""
    start_utc = start_of_day_london_utc(now)

    async with db.conn() as c:
        spent = await c.fetchval(
            """
            SELECT COALESCE(SUM(cost_pence), 0)::NUMERIC
            FROM usage_log
            WHERE tenant_id = $1
              AND status_code < 400
              AND created_at >= $2
            """,
            tenant_id, start_utc,
        )
    return Decimal(spent or 0)


async def check_budget(
    tenant: Tenant, estimated_cost: Decimal, now: datetime | None = None
) -> BudgetCheck:
    spent = await _spent_today_pence(tenant.id, now=now)
    would_be = spent + estimated_cost

    if would_be > tenant.daily_budget_pence:
        budget_rejection_counter.add(1, {"tenant": tenant.name})
        span = trace.get_current_span()
        if span is not None:
            span.set_attribute("plato.budget.rejected", True)
            span.set_attribute("plato.budget.spent_pence", float(spent))
            span.set_attribute("plato.budget.budget_pence", float(tenant.daily_budget_pence))
        return BudgetCheck(
            allowed=False,
            spent_today_pence=spent,
            budget_pence=tenant.daily_budget_pence,
            estimated_cost_pence=estimated_cost,
            retry_after_seconds=_seconds_until_midnight_london(now=now),
        )

    return BudgetCheck(
        allowed=True,
        spent_today_pence=spent,
        budget_pence=tenant.daily_budget_pence,
        estimated_cost_pence=estimated_cost,
        retry_after_seconds=0,
    )


def _format_pence(value: Decimal) -> str:
    return f"{Decimal(value).quantize(Decimal('0.0001')):.4f}"


async def get_daily_usage_summary(
    tenant: Tenant, now: datetime | None = None
) -> dict:
    """Return recorded usage summary for the tenant's Europe/London calendar day."""
    start_utc = start_of_day_london_utc(now)

    async with db.conn() as c:
        row = await c.fetchrow(
            """
            SELECT
                COALESCE(SUM(cost_pence), 0)::NUMERIC AS spent_today_pence,
                COUNT(*)::INT AS request_count,
                COALESCE(SUM(input_tokens), 0)::BIGINT AS input_tokens,
                COALESCE(SUM(output_tokens), 0)::BIGINT AS output_tokens,
                COUNT(*) FILTER (WHERE model = ANY($3::TEXT[]))::INT AS simulated_request_count,
                (
                    SELECT request_id::TEXT
                    FROM usage_log
                    WHERE tenant_id = $1
                      AND status_code < 400
                      AND created_at >= $2
                    ORDER BY created_at DESC, id DESC
                    LIMIT 1
                ) AS latest_request_id
            FROM usage_log
            WHERE tenant_id = $1
              AND status_code < 400
              AND created_at >= $2
            """,
            tenant.id,
            start_utc,
            list(SIMULATED_MODELS),
        )

    spent = Decimal(row["spent_today_pence"] or 0)
    request_count = int(row["request_count"] or 0)
    simulated_request_count = int(row["simulated_request_count"] or 0)
    input_tokens = int(row["input_tokens"] or 0)
    output_tokens = int(row["output_tokens"] or 0)
    latest_request_id = row["latest_request_id"]

    return {
        "tenant_id": tenant.id,
        "tenant_name": tenant.name,
        "window": "europe_london_day",
        "day_start_utc": start_utc.isoformat(),
        "currency": "GBP_pence",
        "spent_today_pence": _format_pence(spent),
        "daily_budget_pence": _format_pence(tenant.daily_budget_pence),
        "request_count": request_count,
        "simulated_request_count": simulated_request_count,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latest_request_id": latest_request_id,
        "has_simulated_usage": simulated_request_count > 0,
        "pricing_note": "Simulated local spend only; zero provider billing.",
    }