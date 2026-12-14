"""
IRIS asistent: SQL agent nad bazom prodaje (iris.db).

Ovaj fajl sadrži sve što agentu treba: putanje, model, alate, prompt i samog agenta.
Interfejs je u app.py.
"""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
import sqlite3

# ---------- Podešavanja ----------
# Sve putanje se računaju u odnosu na folder ovog fajla,
# pa nije bitno iz kog foldera se aplikacija pokreće.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DB_PATH = BASE_DIR / "iris.db"
OPIS_PATH = BASE_DIR / "opis_baze.md"

MODEL_NAME = os.getenv("IRIS_MODEL", "anthropic:claude-haiku-5-5")
MAX_ROWS = 200          # najviše redova koje agent dobija iz jednog upita
QUERY_TIMEOUT_S = 10    # najduže trajanje jednog upita u sekundama
RECURSION_LIMIT = 30    # najviše koraka agenta po jednom pitanju


# ---------- Konekcija samo za čitanje ----------
def connect_readonly() -> sqlite3.Connection:
    """Otvara bazu u režimu samo za čitanje: agent fizički ne može ništa da izmeni."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Nema baze: {DB_PATH}")
    return sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)


def list_table_names(cursor) -> set[str]:
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    return {row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")}


def validate_select(query: str) -> str | None:
    """Vraća poruku o grešci ako upit nije jedan SELECT, inače None."""
    q = query.strip().rstrip(";").strip()
    if not q.lower().startswith(("select", "with")):
        return "Error: only SELECT queries are allowed."
    if ";" in q:
        return "Error: only one statement per query is allowed."
    return None


# ---------- Alati ----------
# Alati koji ne koriste model definisani su direktno.
# Alat za proveru upita koristi model, pa se pravi u make_tools(model).
@tool
def sql_db_list_tables() -> str:
    """Output is a comma-separated list of tables in the database."""
    con = connect_readonly()
    try:
        return ", ".join(sorted(list_table_names(con.cursor())))
    finally:
        con.close()


@tool
def sql_db_schema(table_names: str) -> str:
    """Input to this tool is a comma-separated list of tables, output is the schema and sample rows for those tables.
    Be sure that the tables actually exist by calling sql_db_list_tables first!
    Example Input: table1, table2, table3"""
    con = connect_readonly()
    try:
        cursor = con.cursor()
        valid_tables = list_table_names(cursor)
        results = []
        for table in table_names.split(","):
            table = table.strip()
            if table not in valid_tables:
                results.append(f"Error: table {table!r} not found in database")
                continue
            cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?;", (table,))
            results.append(cursor.fetchone()[0])
            quoted = '"' + table.replace('"', '""') + '"'
            cursor.execute(f"SELECT * FROM {quoted} LIMIT 3;")
            rows = cursor.fetchall()
            cols = [d[0] for d in cursor.description]
            results.append(
                f"/*\n3 rows from {table} table:\n"
                + "\t".join(cols) + "\n"
                + "\n".join("\t".join(str(x) for x in row) for row in rows)
                + "\n*/"
            )
        return "\n\n".join(results)
    finally:
        con.close()


@tool
def sql_db_query(query: str) -> str:
    """Input to this tool is a detailed and correct SQLite SELECT query, output is a result from the database
    (column names in the first line, then rows).
    If the query is not correct, an error message will be returned.
    If an error is returned, rewrite the query, check the query, and try again.
    If you get an error like "no such column", use sql_db_schema to check the correct column names."""
    error = validate_select(query)
    if error:
        return error

    con = connect_readonly()
    deadline = time.monotonic() + QUERY_TIMEOUT_S
    # SQLite povremeno poziva ovu funkciju; ako vrati True, upit se prekida.
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        cursor = con.cursor()
        cursor.execute(query)
        cols = [d[0] for d in cursor.description]
        rows = cursor.fetchmany(MAX_ROWS + 1)
        note = ""
        if len(rows) > MAX_ROWS:
            rows = rows[:MAX_ROWS]
            note = f"\n(Result truncated to the first {MAX_ROWS} rows. Use aggregation or LIMIT.)"
        return str(cols) + "\n" + "\n".join(str(r) for r in rows) + note
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            return f"Error: query took longer than {QUERY_TIMEOUT_S} s. Simplify it."
        return f"Error: {e}"
    except Exception as e:
        return f"Error: {e}"
    finally:
        con.close()


def make_query_checker(model):
    @tool
    def sql_db_query_checker(query: str) -> str:
        """Use this tool to double check if your query is correct before executing it.
        Always use this tool before executing a query with sql_db_query!"""
        prompt = f"""{query}
Double check the sqlite query above for common mistakes, including:
- Using NOT IN with NULL values
- Using UNION when UNION ALL should have been used
- Using BETWEEN for exclusive ranges
- Data type mismatch in predicates
- Properly quoting identifiers (text values in single quotes)
- Using the correct number of arguments for functions
- Casting to the correct data type
- Using the proper columns for joins

If there are any of the above mistakes, rewrite the query. If there are no mistakes, just reproduce the original query.
Output the final SQL query only."""
        return model.invoke(prompt).text.strip()

    return sql_db_query_checker


@tool
def sql_db_count_rows(table_name: str) -> str:
    """Count the number of rows in a database table.
    Use this tool when the user asks how many records exist in a specific table."""
    con = connect_readonly()
    try:
        cursor = con.cursor()
        table_name = table_name.strip()
        if table_name not in list_table_names(cursor):
            return f"Error: Table '{table_name}' does not exist."
        quoted = '"' + table_name.replace('"', '""') + '"'
        cursor.execute(f"SELECT COUNT(*) FROM {quoted};")
        return f"The table {table_name} contains {cursor.fetchone()[0]} rows."
    finally:
        con.close()


def make_tools(model):
    return [sql_db_list_tables, sql_db_schema, sql_db_query, make_query_checker(model), sql_db_count_rows]


# ---------- Prompt ----------
BASE_PROMPT = """
You are an agent designed to interact with a SQL database.
Given an input question, create a syntactically correct SQLite query to run,
then look at the results of the query and return the answer. Unless the user
specifies a specific number of examples they wish to obtain, always limit your
query to at most 20 results.

You can order the results by a relevant column to return the most interesting
examples in the database. Never query for all the columns from a specific table,
only ask for the relevant columns given the question.

You MUST double check your query before executing it. If you get an error while
executing a query, rewrite the query and try again.

Only SELECT queries are allowed; the database is read-only.

To start you should ALWAYS look at the tables in the database to see what you
can query. Do NOT skip this step. Then query the schema of the most relevant tables.

In SQLite, always write text values in single quotes (jm = 'm2'), never in double quotes.

The user may ask follow-up questions ("and last year?", "only wall panels?");
use the earlier conversation to understand them.

Always answer in Serbian (Latin script). Format amounts with thousands separators
and say the unit (dinara, m2). Briefly mention any limitation of the data that
affects the answer. Do not include the SQL in your answer; the app shows it separately.
"""


def make_system_prompt(sa_opisom: bool = True) -> str:
    """System prompt; sa_opisom=False služi za eksperiment bez opisa baze."""
    if not sa_opisom:
        return BASE_PROMPT
    return BASE_PROMPT + "\nDATABASE DESCRIPTION:\n" + OPIS_PATH.read_text(encoding="utf-8")


def build_agent(model_name: str = MODEL_NAME, sa_opisom: bool = True):
    """Pravi agenta sa memorijom razgovora (checkpointer).

    model_name i sa_opisom služe za evaluaciju različitih varijanti.
    """
    model = init_chat_model(model_name)
    return create_agent(
        model,
        make_tools(model),
        system_prompt=make_system_prompt(sa_opisom),
        checkpointer=InMemorySaver(),
    )
