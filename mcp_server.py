"""
MCP server za bazu prodaje (iris.db).

Izlaže bazu preko Model Context Protocol-a, pa je može koristiti bilo koja
AI aplikacija koja podržava MCP (npr. Claude Desktop), bez našeg agenta.

Server nudi sve tri vrste MCP "primitiva":
  - alate (tools):       list_tables, describe_tables, run_query, get_database_description
  - resurs (resource):   iris://opis-baze
  - prompt (prompt):     analiza_prodaje

Alati koriste ISTE funkcije kao LangChain agent iz agent.py, pa važe iste zaštite:
baza samo za čitanje, samo jedan SELECT, najviše 200 redova, timeout 10 s.

Pokretanje (najčešće ga pokreće klijent sam):  python mcp_server.py
VAŽNO: server komunicira preko stdin/stdout, pa u njemu ne sme biti print().
"""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from agent import OPIS_PATH, sql_db_list_tables, sql_db_query, sql_db_schema

SAMO_CITANJE = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)

server = MCPServer(
    name="iris-prodaja",
    title="IRIS prodaja (3D Uno)",
    instructions=(
        "Sales database of 3D Uno (sandwich panels), 2009-2026, amounts in RSD without VAT. "
        "Before writing queries, read the database description (get_database_description) "
        "and follow its rules. The database is read-only; only single SELECT queries are allowed."
    ),
)


# ---------- Alati ----------
@server.tool(annotations=SAMO_CITANJE)
def list_tables() -> str:
    """List the tables in the sales database."""
    return sql_db_list_tables.invoke({})


@server.tool(annotations=SAMO_CITANJE)
def describe_tables(table_names: str) -> str:
    """Return the schema and 3 sample rows for the given tables.
    Input: comma-separated table names, e.g. 'stavke, proizvodi'."""
    return sql_db_schema.invoke({"table_names": table_names})


@server.tool(annotations=SAMO_CITANJE)
def run_query(query: str) -> str:
    """Run a single read-only SQLite SELECT query and return column names and rows
    (at most 200 rows). Prefer aggregation (SUM, COUNT, GROUP BY) over raw rows."""
    return sql_db_query.invoke({"query": query})


@server.tool(annotations=SAMO_CITANJE)
def get_database_description() -> str:
    """Return the description of the database: what the tables and columns mean,
    units, data limitations and rules for correct queries. Read this first."""
    return OPIS_PATH.read_text(encoding="utf-8")


# ---------- Resurs ----------
@server.resource("iris://opis-baze", name="opis-baze", mime_type="text/markdown",
                 description="Opis baze prodaje: tabele, kolone, ograničenja i pravila za upite.")
def opis_baze() -> str:
    return OPIS_PATH.read_text(encoding="utf-8")


# ---------- Prompt ----------
@server.prompt(title="Analiza prodaje")
def analiza_prodaje(tema: str) -> str:
    """Gotov zahtev za analizu prodaje na zadatu temu (npr. 'krovni paneli 2025')."""
    return (
        f"Analiziraj prodaju na temu: {tema}.\n"
        "Prvo pročitaj opis baze (get_database_description), zatim napravi upite preko run_query. "
        "Odgovori na srpskom, sa iznosima u dinarima i količinama u m2, "
        "i navedi ograničenja podataka koja utiču na zaključak."
    )


if __name__ == "__main__":
    server.run()  # podrazumevano: stdio
