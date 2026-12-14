"""
Test MCP servera: pokreće mcp_server.py kao poseban proces i razgovara sa njim
preko MCP protokola, isto kao što bi to radio Claude Desktop ili neka druga AI aplikacija.

Pokretanje:  python mcp_test.py
"""

import asyncio
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

SERVER = Path(__file__).resolve().parent / "mcp_server.py"


def tekst(rezultat) -> str:
    return "\n".join(getattr(c, "text", str(c)) for c in rezultat.content)


async def main():
    parametri = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with Client(parametri) as client:
        print("Povezan na server:", client.server_info.name if client.server_info else "?")

        print("\n--- Alati ---")
        for t in (await client.list_tools()).tools:
            print(f"  {t.name}: {(t.description or '').splitlines()[0]}")

        print("\n--- Resursi ---")
        for r in (await client.list_resources()).resources:
            print(f"  {r.uri}  ({r.name})")

        print("\n--- Promptovi ---")
        for p in (await client.list_prompts()).prompts:
            print(f"  {p.name}: {p.description}")

        print("\n--- Poziv: list_tables ---")
        print(" ", tekst(await client.call_tool("list_tables", {})))

        print("\n--- Poziv: run_query (prodaja po godinama, poslednje 3) ---")
        upit = "SELECT godina, ROUND(SUM(vrednost)) AS prodaja FROM stavke GROUP BY godina ORDER BY godina DESC LIMIT 3"
        print(tekst(await client.call_tool("run_query", {"query": upit})))

        print("\n--- Zaštita: pokušaj brisanja ---")
        print(" ", tekst(await client.call_tool("run_query", {"query": "DELETE FROM stavke"})))

        print("\n--- Resurs: prvih 200 znakova opisa baze ---")
        sadrzaj = await client.read_resource("iris://opis-baze")
        print(" ", sadrzaj.contents[0].text[:200], "...")


if __name__ == "__main__":
    asyncio.run(main())
