"""
IRIS asistent: chat u browseru.

Pokretanje:  streamlit run app.py
"""

import uuid

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from agent import RECURSION_LIMIT, build_agent, connect_readonly

st.set_page_config(page_title="IRIS asistent", page_icon="📊")


# Agent (sa memorijom) se pravi jednom i deli između osvežavanja stranice.
@st.cache_resource
def get_agent():
    return build_agent()


agent = get_agent()

# Svaki razgovor ima svoj thread_id; po njemu agent pamti prethodna pitanja.
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []  # [(uloga, tekst, upiti)]


def new_conversation():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []


def extract_queries(messages):
    """Iz poruka jednog odgovora izvlači SQL upite koje je agent izvršio i da li su uspeli."""
    results = {m.tool_call_id: m.text for m in messages if isinstance(m, ToolMessage)}
    queries = []
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call["name"] == "sql_db_query":
                    result = results.get(call["id"], "")
                    queries.append((call["args"].get("query", ""), not result.startswith("Error")))
    return queries


def show_chart(query):
    """Ako rezultat upita izgleda kao niz (godina -> iznos), prikaži ga kao grafikon."""
    try:
        con = connect_readonly()
        df = pd.read_sql(query, con)
        con.close()
    except Exception:
        return
    if len(df) < 2 or len(df.columns) < 2 or len(df) > 50:
        return
    numeric = df.iloc[:, 1:].select_dtypes("number")
    if numeric.empty:
        return
    # Crtamo samo prvu brojčanu kolonu: kolone različitih veličina (npr. dinari i broj računa)
    # na istoj skali daju grafikon na kome se manja kolona vidi kao ravna linija na nuli.
    data = numeric.iloc[:, [0]].set_index(df.iloc[:, 0].astype(str))
    first_col = str(df.columns[0]).lower()
    if any(word in first_col for word in ("godina", "mesec", "datum", "year", "month")):
        st.line_chart(data)
    else:
        st.bar_chart(data)


def show_queries(queries):
    ok = [q for q, success in queries if success]
    if not queries:
        return
    with st.expander("Kako je izračunato"):
        for q, success in queries:
            st.code(q, language="sql", wrap_lines=True)
            if not success:
                st.caption("Ovaj upit je javio grešku, pa ga je agent ispravio.")
    if ok:
        show_chart(ok[-1])


# ---------- Stranica ----------
st.title("IRIS asistent")
st.caption("Pitanja o prodaji 3D Uno doo, 2009–2026. Podaci su anonimizovani.")
st.sidebar.button("Novi razgovor", on_click=new_conversation)
st.sidebar.markdown(
    "**Primeri pitanja**\n\n"
    "- Kolika je ukupna prodaja u 2024?\n"
    "- Kako se kretala cena krovnog panela od 50 mm po godinama?\n"
    "- Koji meseci su najjači za prodaju?\n"
    "- Koliko je novih kupaca bilo po godinama?"
)

for role, text, queries in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)
        if role == "assistant":
            show_queries(queries)

question = st.chat_input("Postavi pitanje o prodaji...")
if question:
    st.session_state.history.append(("user", question, []))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Pretražujem bazu..."):
            config = {
                "configurable": {"thread_id": st.session_state.thread_id},
                "recursion_limit": RECURSION_LIMIT,
            }
            try:
                result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
                messages = result["messages"]
                # Uzimamo samo poruke od poslednjeg pitanja nadalje.
                last_question = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
                new_messages = messages[last_question:]
                answer = new_messages[-1].text
                queries = extract_queries(new_messages)
            except GraphRecursionError:
                answer = "Nisam uspeo da dođem do odgovora u razumnom broju koraka. Pokušaj da pitaš jednostavnije."
                queries = []
            except Exception as e:
                answer = f"Došlo je do greške: {e}"
                queries = []

        st.markdown(answer)
        show_queries(queries)

    st.session_state.history.append(("assistant", answer, queries))
