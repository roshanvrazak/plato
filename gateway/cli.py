import asyncio
import secrets
from decimal import Decimal
import typer
import asyncpg
from .settings import settings
from .auth import hash_api_key

cli = typer.Typer()


async def _create_tenant(
    name: str,
    budget: int,
    models: list[str],
    daily_budget_pence: Decimal,
    req_capacity: int,
    req_refill_per_sec: Decimal,
    token_capacity: int,
    token_refill_per_sec: Decimal,
) -> str:
    api_key = "plato_" + secrets.token_urlsafe(32)
    key_hash = hash_api_key(api_key)
    conn = await asyncpg.connect(settings.database_url)
    try:
        await conn.execute(
            """
            INSERT INTO tenants (
                name, api_key_hash, daily_token_budget, allowed_models,
                daily_budget_pence, req_capacity, req_refill_per_sec,
                token_capacity, token_refill_per_sec
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            name,
            key_hash,
            budget,
            models,
            daily_budget_pence,
            req_capacity,
            req_refill_per_sec,
            token_capacity,
            token_refill_per_sec,
        )
    finally:
        await conn.close()
    return api_key


@cli.command()
def create(
    name: str,
    budget: int = typer.Option(100000, help="Rolling 24h token allowance"),
    model: list[str] = typer.Option(["local-llama3"], help="Allowed model alias (repeatable)"),
    daily_budget_pence: str = typer.Option("100", help="Europe/London daily spend cap in pence"),
    req_capacity: int = typer.Option(20, min=1, help="Request token-bucket capacity"),
    req_refill_per_sec: str = typer.Option("2", help="Request bucket refill rate per second"),
    token_capacity: int = typer.Option(10000, min=1, help="Token bucket capacity"),
    token_refill_per_sec: str = typer.Option("100", help="Token bucket refill rate per second"),
):
    """Create a tenant. The API key is printed ONCE — store it."""
    budget_pence = Decimal(daily_budget_pence)
    req_refill = Decimal(req_refill_per_sec)
    tok_refill = Decimal(token_refill_per_sec)
    if budget_pence < 0:
        raise typer.BadParameter("daily-budget-pence must be >= 0")
    if req_refill <= 0:
        raise typer.BadParameter("req-refill-per-sec must be > 0")
    if tok_refill <= 0:
        raise typer.BadParameter("token-refill-per-sec must be > 0")
    api_key = asyncio.run(
        _create_tenant(
            name, budget, model, budget_pence,
            req_capacity, req_refill, token_capacity, tok_refill,
        )
    )
    typer.echo(f"Tenant '{name}' created.")
    typer.echo(f"API key (store this now, it won't be shown again):\n  {api_key}")


if __name__ == "__main__":
    cli()