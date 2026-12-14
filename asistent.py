"""
Personal assistant sa tri pod-agenta:
  - calendar agent (slobodni termini, pravljenje događaja)   -> traži odobrenje
  - email agent    (piše i šalje mejlove)                    -> traži odobrenje
  - sales agent    (SQL agent nad iris.db, samo čitanje)     -> bez odobrenja

Kalendar i mejl su simulirani: ništa se stvarno ne šalje.

Pokretanje:  python asistent.py
Primer:      Nađi 5 najvećih kupaca u 2024. i pošalji ana@example.com mejl sa spiskom.
"""

import os
import uuid
from datetime import date

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent_eval import MODEL_NAME, RECURSION_LIMIT, make_system_prompt, make_tools

DANAS = date.today().isoformat()
model = init_chat_model(os.getenv("ASISTENT_MODEL", MODEL_NAME))


# ---------- Simulirani alati za kalendar i mejl (iz tutorijala) ----------
@tool
def create_calendar_event(
    title: str,
    start_time: str,
    end_time: str,
    attendees: list[str],
    location: str = "",
) -> str:
    """Create a calendar event. Requires exact ISO datetime format (e.g. 2026-11-24T14:00:00)."""
    return f"Event created: {title} from {start_time} to {end_time} with {len(attendees)} attendees"


@tool
def send_email(to: list[str], subject: str, body: str, cc: list[str] = []) -> str:
    """Send an email via email API. Requires properly formatted addresses."""
    return f"Email sent to {', '.join(to)} - Subject: {subject}"


@tool
def get_available_time_slots(attendees: list[str], date: str, duration_minutes: int) -> list[str]:
    """Check calendar availability for given attendees on a specific date (ISO format)."""
    return ["09:00", "14:00", "16:00"]


# ---------- Pod-agenti ----------
calendar_agent = create_agent(
    model,
    tools=[create_calendar_event, get_available_time_slots],
    system_prompt=(
        f"Today's date is {DANAS}. You are a calendar scheduling assistant. "
        "Parse natural language scheduling requests into proper ISO datetime formats. "
        "Use get_available_time_slots to check availability when needed. "
        "Use create_calendar_event to schedule events. "
        "Always confirm what was scheduled in your final response."
    ),
    middleware=[HumanInTheLoopMiddleware(
        interrupt_on={"create_calendar_event": True},
        description_prefix="Calendar event pending approval",
    )],
)

email_agent = create_agent(
    model,
    tools=[send_email],
    system_prompt=(
        "You are an email assistant. Compose professional emails in Serbian (Latin script) "
        "based on the request. Use exactly the facts and numbers given in the request; never invent figures. "
        "Never guess email addresses: if no address is given, do not send and say what is missing. "
        "Use send_email to send the message. Always confirm what was sent in your final response."
    ),
    middleware=[HumanInTheLoopMiddleware(
        interrupt_on={"send_email": True},
        description_prefix="Outbound email pending approval",
    )],
)

# SQL agent iz agent.py: isti alati i opis baze, ali bez sopstvene memorije
# (pamćenje razgovora je na supervisoru). Baza je samo za čitanje, pa ne treba odobravanje.
sales_agent = create_agent(model, make_tools(model), system_prompt=make_system_prompt(sa_opisom=True))


# ---------- Pod-agenti kao alati supervisora ----------
def sa_kontekstom(runtime: ToolRuntime, request: str) -> str:
    """Pod-agentu šalje i POSLEDNJU poruku korisnika, da vidi celu sliku (adrese, imena...)."""
    korisnik = [m for m in runtime.state["messages"] if m.type == "human"]
    originalno = korisnik[-1].text if korisnik else ""
    return (
        f"You are assisting with the following user request:\n\n{originalno}\n\n"
        f"Your sub-task:\n\n{request}"
    )


@tool
def query_sales(request: str, runtime: ToolRuntime) -> str:
    """Answer questions about the company's sales data (sales of sandwich panels 2009-2026:
    revenue, quantities in m2, prices, customers, products, profit).
    Use this whenever the user needs numbers or facts from the sales database.
    Input: a natural language question, e.g. 'top 5 customers by revenue in 2024'."""
    result = sales_agent.invoke(
        {"messages": [{"role": "user", "content": sa_kontekstom(runtime, request)}]},
        {"recursion_limit": RECURSION_LIMIT},
    )
    return result["messages"][-1].text


@tool
def schedule_event(request: str, runtime: ToolRuntime) -> str:
    """Schedule calendar events using natural language.
    Use this when the user wants to create or check calendar appointments.
    Input: natural language scheduling request (e.g. 'meeting with Ana next Tuesday at 2pm')."""
    result = calendar_agent.invoke(
        {"messages": [{"role": "user", "content": sa_kontekstom(runtime, request)}]}
    )
    return result["messages"][-1].text


@tool
def manage_email(request: str, runtime: ToolRuntime) -> str:
    """Send emails using natural language.
    Use this when the user wants to send notifications, reports or any email.
    Input: natural language email request. It MUST contain the recipient address
    and all facts and numbers that should appear in the email."""
    result = email_agent.invoke(
        {"messages": [{"role": "user", "content": sa_kontekstom(runtime, request)}]}
    )
    return result["messages"][-1].text


# ---------- Supervisor ----------
SUPERVISOR_PROMPT = f"""Today's date is {DANAS}.
You are a helpful personal assistant for the company 3D Uno (sandwich panels).
You can look up sales data, schedule calendar events and send emails.
Break down user requests into appropriate tool calls and coordinate the results.

Rules:
- When an email or a meeting should contain sales figures, FIRST call query_sales,
  THEN pass the exact figures you received to manage_email or schedule_event.
  Never invent numbers.
- Independent tasks may run in parallel; dependent tasks must run in sequence.
- If an action was rejected by the user, do not retry it; report it.
- Always answer the user in Serbian (Latin script)."""

supervisor = create_agent(
    model,
    tools=[query_sales, schedule_event, manage_email],
    system_prompt=SUPERVISOR_PROMPT,
    checkpointer=InMemorySaver(),
)


# ---------- Odobravanje u terminalu ----------
def prikazi(zahtev: dict):
    args = zahtev["args"]
    if zahtev["name"] == "send_email":
        print(f"  Kome:   {', '.join(args.get('to', []))}")
        if args.get("cc"):
            print(f"  CC:     {', '.join(args['cc'])}")
        print(f"  Naslov: {args.get('subject', '')}")
        print("  Tekst:")
        for red in str(args.get("body", "")).splitlines():
            print(f"    {red}")
    elif zahtev["name"] == "create_calendar_event":
        print(f"  Naziv:     {args.get('title', '')}")
        print(f"  Od - do:   {args.get('start_time', '')}  -  {args.get('end_time', '')}")
        print(f"  Učesnici:  {', '.join(args.get('attendees', []))}")
        if args.get("location"):
            print(f"  Lokacija:  {args['location']}")
    else:
        print(f"  {args}")


def odluka_za(zahtev: dict) -> dict:
    """Pita korisnika šta da radi sa jednom radnjom: odobri, izmeni ili odbij."""
    while True:
        izbor = input("  [o] odobri   [i] izmeni   [n] odbij  > ").strip().lower()
        if izbor == "o":
            return {"type": "approve"}
        if izbor == "n":
            razlog = input("  Razlog (opciono): ").strip() or "Korisnik je odbio ovu radnju."
            return {"type": "reject", "message": razlog}
        if izbor == "i":
            args = dict(zahtev["args"])
            print("  Enter = zadrži staru vrednost.")
            for polje in args:
                if isinstance(args[polje], list):
                    nova = input(f"  {polje} ({', '.join(args[polje])}): ").strip()
                    if nova:
                        args[polje] = [x.strip() for x in nova.split(",")]
                else:
                    nova = input(f"  {polje} ({str(args[polje])[:60]}): ").strip()
                    if nova:
                        args[polje] = nova
            return {"type": "edit", "edited_action": {"name": zahtev["name"], "args": args}}
        print("  Upiši o, i ili n.")


def obradi(pitanje: str, config: dict):
    """Pokreće supervisora, a dok god postoje prekidi, traži odluke i nastavlja."""
    ulaz = {"messages": [{"role": "user", "content": pitanje}]}
    while True:
        result = supervisor.invoke(ulaz, config)
        prekidi = result.get("__interrupt__", [])
        if not prekidi:
            print(f"\nAsistent: {result['messages'][-1].text}\n")
            return

        resume = {}
        for prekid in prekidi:
            odluke = []
            for zahtev in prekid.value["action_requests"]:
                print(f"\n--- {zahtev.get('description', zahtev['name']).splitlines()[0]} ---")
                prikazi(zahtev)
                odluke.append(odluka_za(zahtev))
            resume[prekid.id] = {"decisions": odluke}
        ulaz = Command(resume=resume)


def main():
    print("Personal assistant (prodaja + kalendar + mejl). Kalendar i mejl su simulirani.")
    print("Upiši pitanje ili zadatak; 'novi' za novi razgovor, 'kraj' za izlaz.\n")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": RECURSION_LIMIT}
    while True:
        pitanje = input("Ti: ").strip()
        if not pitanje:
            continue
        if pitanje.lower() in ("kraj", "exit", "quit"):
            break
        if pitanje.lower() == "novi":
            config["configurable"]["thread_id"] = str(uuid.uuid4())
            print("(novi razgovor)\n")
            continue
        try:
            obradi(pitanje, config)
        except Exception as e:
            print(f"\nGreška: {type(e).__name__}: {e}\n")


if __name__ == "__main__":
    main()
