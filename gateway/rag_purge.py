"""Scoped operator purge CLI for tenant-owned RAG material.

Usage:
  python -m gateway.rag_purge --tenant tenant-a --index handbook --dry-run
  python -m gateway.rag_purge --tenant tenant-a --index handbook --confirm
  python -m gateway.rag_purge --tenant tenant-a --index handbook --document policy.txt --confirm

Never prints Document contents. Leaves all other Tenants and sibling RAG Indexes intact.
"""
from __future__ import annotations

import asyncio
import json

import asyncpg
import typer

from .settings import settings

app = typer.Typer(add_completion=False)


async def _purge(tenant_name: str, index_name: str, document: str | None, confirm: bool) -> dict:
    conn = await asyncpg.connect(settings.database_url)
    try:
        async with conn.transaction():
            tenant_row = await conn.fetchrow(
                "SELECT id FROM tenants WHERE name = $1",
                tenant_name,
            )
            if not tenant_row:
                raise typer.BadParameter(f"Tenant '{tenant_name}' not found")
            tenant_id = tenant_row["id"]

            idx_row = await conn.fetchrow(
                "SELECT id FROM rag_indices WHERE tenant_id = $1 AND name = $2",
                tenant_id,
                index_name,
            )
            if not idx_row:
                return {
                    "tenant": tenant_name,
                    "index": index_name,
                    "document": document,
                    "mode": "purged" if confirm else "dry_run",
                    "indices_matched": 0,
                    "documents_matched": 0,
                    "chunks_matched": 0,
                }
            index_id = idx_row["id"]

            if document is not None:
                doc_row = await conn.fetchrow(
                    "SELECT id FROM rag_documents WHERE tenant_id = $1 AND index_id = $2 AND filename = $3",
                    tenant_id,
                    index_id,
                    document,
                )
                if not doc_row:
                    return {
                        "tenant": tenant_name,
                        "index": index_name,
                        "document": document,
                        "mode": "purged" if confirm else "dry_run",
                        "indices_matched": 0,
                        "documents_matched": 0,
                        "chunks_matched": 0,
                    }
                doc_id = doc_row["id"]
                chunk_count = int(await conn.fetchval(
                    "SELECT COUNT(*) FROM rag_chunks WHERE tenant_id = $1 AND index_id = $2 AND document_id = $3",
                    tenant_id,
                    index_id,
                    doc_id,
                ))
                if confirm:
                    await conn.execute(
                        "DELETE FROM rag_documents WHERE tenant_id = $1 AND index_id = $2 AND id = $3",
                        tenant_id,
                        index_id,
                        doc_id,
                    )
                return {
                    "tenant": tenant_name,
                    "index": index_name,
                    "document": document,
                    "mode": "purged" if confirm else "dry_run",
                    "indices_matched": 0,
                    "documents_matched": 1,
                    "chunks_matched": chunk_count,
                }

            doc_count = int(await conn.fetchval(
                "SELECT COUNT(*) FROM rag_documents WHERE tenant_id = $1 AND index_id = $2",
                tenant_id,
                index_id,
            ))
            chunk_count = int(await conn.fetchval(
                "SELECT COUNT(*) FROM rag_chunks WHERE tenant_id = $1 AND index_id = $2",
                tenant_id,
                index_id,
            ))
            if confirm:
                await conn.execute(
                    "DELETE FROM rag_indices WHERE tenant_id = $1 AND id = $2",
                    tenant_id,
                    index_id,
                )
            return {
                "tenant": tenant_name,
                "index": index_name,
                "document": None,
                "mode": "purged" if confirm else "dry_run",
                "indices_matched": 1,
                "documents_matched": doc_count,
                "chunks_matched": chunk_count,
            }
    finally:
        await conn.close()


@app.command()
def purge(
    tenant: str = typer.Option(..., help="Target Tenant name"),
    index: str = typer.Option(..., help="Target RAG Index name within the Tenant"),
    document: str | None = typer.Option(None, help="Optional case-sensitive Document filename"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report matched rows without deleting"),
    confirm: bool = typer.Option(False, "--confirm", help="Execute the scoped deletion"),
):
    """Safely purge a Tenant's RAG Index or single Document (dry-run unless --confirm is passed)."""
    if dry_run and confirm:
        raise typer.BadParameter("Pass either --dry-run or --confirm, not both")
    result = asyncio.run(_purge(tenant, index, document, confirm=confirm and not dry_run))
    typer.echo(json.dumps(result))


if __name__ == "__main__":
    app()
