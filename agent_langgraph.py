"""
IRIS agent kao LangGraph graf (drugi pristup iz tutorijala), nad istom bazom.

Koristi ISTE alate, isti opis baze i isti model kao agent.py, da bi poređenje
dva pristupa bilo pošteno. Razlika je samo u tome kako je agent napravljen:
  - agent.py:           create_agent, redosled koraka bira model (pravila su u promptu)
  - agent_langgraph.py: graf, redosled je ugrađen u strukturu (provera upita je obavezna)

Tok grafa:
  START -> list_tables -> call_get_schema -> get_schema -> generate_query
  generate_query -> (upit?) -> check_query -> run_query -> generate_query
  generate_query -> (odgovor tekstom) -> END
"""

import uuid
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent_eval import MODEL_NAME, make_system_prompt, sql_db_list_tables, sql_db_query, sql_db_schema

CHECK_PROMPT = """You are a SQL expert with a strong attention to detail.
Double check the SQLite query for common mistakes, including:
- Using NOT IN with NULL values
- Using UNION when UNION ALL should have been used
- Using BETWEEN for exclusive ranges
- Data type mismatch in predicates
- Properly quoting identifiers (text values in single quotes)
- Using the correct number of arguments for functions
- Casting to the correct data type
- Using the proper columns for joins

If there are any of the above mistakes, rewrite the query. If there are no mistakes,
just reproduce the original query.

You will call the appropriate tool to execute the query after running this check."""


def bez_razmisljanja(msg):
    """Uklanja blokove razmišljanja (thinking) iz odgovora modela.

    Claude vezuje te blokove za tačan system prompt i alate poziva u kome su nastali.
    Čvorovi grafa zovu model sa različitim promptom i alatima, pa bi API odbio
    istoriju u kojoj se ti blokovi pojave u drugom čvoru.
    """
    if isinstance(msg.content, list):
        content = [b for b in msg.content
                   if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))]
        msg = msg.model_copy(update={"content": content})
    return msg


def build_langgraph_agent(model_name: str = MODEL_NAME, sa_opisom: bool = True):
    model = init_chat_model(model_name)
    system_prompt = make_system_prompt(sa_opisom)

    # Čvor bez modela: lista tabela se uvek pravi na početku.
    def list_tables(state: MessagesState):
        tool_call = {"name": "sql_db_list_tables", "args": {}, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}
        tool_call_message = AIMessage(content="", tool_calls=[tool_call])
        tool_message = sql_db_list_tables.invoke(tool_call)
        response = AIMessage(f"Available tables: {tool_message.content}")
        return {"messages": [tool_call_message, tool_message, response]}

    # Model MORA da zatraži šemu (tool_choice="any").
    def call_get_schema(state: MessagesState):
        llm = model.bind_tools([sql_db_schema], tool_choice="any")
        # Claude traži da se razgovor završava porukom korisnika (bez prefill-a),
        # pa se za ovaj poziv dodaje kratko uputstvo; stanje grafa se ne menja.
        instruction = {"role": "user", "content": "Fetch the schema of the tables relevant to my question."}
        return {"messages": [bez_razmisljanja(llm.invoke(state["messages"] + [instruction]))]}

    # Model slobodno bira: napiše upit ili odgovori tekstom.
    def generate_query(state: MessagesState):
        llm = model.bind_tools([sql_db_query])
        return {"messages": [bez_razmisljanja(llm.invoke([{"role": "system", "content": system_prompt}] + state["messages"]))]}

    # Obavezna provera upita; ispravljen upit ZAMENJUJE neproveren (isti id poruke).
    def check_query(state: MessagesState):
        query = state["messages"][-1].tool_calls[0]["args"].get("query")
        if not query:
            # Model je zatražio upit bez teksta upita: nema šta da se proverava.
            # run_query će vratiti grešku, a model u sledećem koraku pokušava ponovo.
            return {}
        llm = model.bind_tools([sql_db_query], tool_choice="any")
        response = llm.invoke([{"role": "system", "content": CHECK_PROMPT}, {"role": "user", "content": query}])
        response = bez_razmisljanja(response)
        response.id = state["messages"][-1].id
        return {"messages": [response]}

    def should_continue(state: MessagesState) -> Literal[END, "check_query"]:
        return "check_query" if state["messages"][-1].tool_calls else END

    builder = StateGraph(MessagesState)
    builder.add_node(list_tables)
    builder.add_node(call_get_schema)
    builder.add_node(ToolNode([sql_db_schema], name="get_schema"), "get_schema")
    builder.add_node(generate_query)
    builder.add_node(check_query)
    builder.add_node(ToolNode([sql_db_query], name="run_query"), "run_query")

    builder.add_edge(START, "list_tables")
    builder.add_edge("list_tables", "call_get_schema")
    builder.add_edge("call_get_schema", "get_schema")
    builder.add_edge("get_schema", "generate_query")
    builder.add_conditional_edges("generate_query", should_continue)
    builder.add_edge("check_query", "run_query")
    builder.add_edge("run_query", "generate_query")

    return builder.compile(checkpointer=InMemorySaver())
