# SQL agent nad bazom prodaje

Projekat sa stručne prakse iz agentnog AI-ja. Na osnovu LangChain tutorijala napravljen je AI agent koji odgovara na pitanja o prodaji na prirodnom jeziku. Agent sam piše SQL upite nad realnom (anonimizovanom) bazom prodaje.

Pored SQL agenta, projekat sadrži:

- veb aplikaciju u Streamlit-u,
- evaluaciju na test pitanjima,
- personalnog asistenta sa tri pod-agenta,
- MCP server preko koga bazu mogu da koriste druge AI aplikacije.

> **Podaci nisu deo repozitorijuma.** Baza (`iris.db`) je napravljena iz izvoza knjigovodstvenog programa IRIS i sadrži poslovne podatke, pa ostaje privatna. Kupci su u bazi anonimizovani (šifre K0001, K0002…).

## Šta agent radi

Na pitanje kao što je *„Koliko kvadrata krovnih panela je prodato u 2025?“* agent:

1. pogleda koje tabele postoje,
2. pročita šemu tabela koje su mu potrebne,
3. napiše SQL upit i proveri ga,
4. izvrši upit (samo čitanje),
5. odgovori na srpskom, sa jedinicama i ograničenjima podataka.

Ako baza vrati grešku, agent je dobija kao rezultat alata i sam ispravlja upit.

**Zaštite:**

- baza se otvara samo za čitanje;
- dozvoljen je samo jedan `SELECT` upit;
- najviše 200 redova po upitu;
- najviše 10 sekundi po upitu.

## Struktura

| Fajl | Opis |
|---|---|
| `priprema_baze.py` | Pravi `iris.db` iz Excel izvoza: čisti podatke, anonimizuje kupce, iz naziva proizvoda izvlači tip panela, debljinu i ispunu. |
| `opis_baze.md` | Opis tabela i poslovnih pravila koji agent dobija u promptu (npr. kako se računa prosečna cena, kako se grupišu paneli). |
| `agent.py` | SQL agent (`create_agent`) sa alatima i promptom; koristi ga aplikacija. |
| `agent_eval.py` | Isti agent sa podesivim modelom i opisom baze, za evaluaciju i asistenta. |
| `agent_langgraph.py` | Isti agent napravljen kao LangGraph graf sa obaveznim korakom provere upita. |
| `app.py` | Streamlit aplikacija: chat, prikaz SQL upita i grafikoni. |
| `evaluacija.py` | Evaluacija na 20 test pitanja (osnovna i „teška“, sa zamkama). |
| `asistent.py` | Personalni asistent: supervisor sa pod-agentima za kalendar, mejl i prodaju, uz odobravanje akcija (human-in-the-loop). Kalendar i mejl su simulirani. |
| `mcp_server.py` | MCP server koji nudi alate nad bazom (lista tabela, šema, upit, opis baze). |
| `mcp_test.py` | Test klijent za MCP server. |

## Baza

Baza ima tri tabele:

- **`stavke`**: jedan red po stavci računa (datum, kupac, proizvod, količina, jedinica mere, cena, vrednost, zarada, povrat);
- **`proizvodi`**: naziv, jedinica mere, kategorija, tip panela, debljina i ispuna;
- **`kupci`**: šifra, tip kupca i datum prve kupovine.

Veza šifre i pravog imena kupca čuva se samo lokalno, van repozitorijuma. Modelu se nikad ne šalju imena kupaca.

## Evaluacija

Agent je testiran na 20 pitanja: 12 osnovnih i 8 „teških“, sa zamkama. Primeri zamki su sabiranje različitih jedinica mere, isti proizvod pod više naziva, prosek koji mora biti ponderisan i podaci koji ne postoje. Odgovori se ocenjuju automatski (izvlačenje brojeva i ključnih reči), a opciono i drugim modelom (LLM-as-judge).

| Varijanta | Teška pitanja |
|---|---|
| bez opisa baze | 6/8 |
| sa opisom baze | 7/8 |
| sa opisom baze i pravilom za panele | 8/8 |

**Poređenje `create_agent` i LangGraph pristupa.** Testirano je na istih 20 pitanja, sa istim modelom, alatima i opisom baze, po dva pokretanja.

- Tačnost je ista kod oba pristupa (40/40).
- `create_agent` je nešto brži.
- LangGraph troši oko 17% manje ulaznih tokena i uvek izvršava proveru upita.
- `create_agent` proveru upita često preskače, iako je prompt zahteva.

## Pokretanje

Potrebni su Python 3.11+ i Anthropic API ključ.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

U folderu projekta napravi fajl `.env`:

```
ANTHROPIC_API_KEY=tvoj_ključ
IRIS_MODEL=anthropic:claude-haiku-5-5
```

Baza se pravi iz sopstvenog izvoza prodaje: `python priprema_baze.py`. Bez baze ostali programi ne mogu da rade.

```powershell
streamlit run app.py                          # aplikacija
python evaluacija.py                          # evaluacija (create_agent)
python evaluacija.py --pristup langgraph      # evaluacija (LangGraph)
python evaluacija.py --bez-opisa              # evaluacija bez opisa baze
python asistent.py                            # personalni asistent
python mcp_test.py                            # test MCP servera
```

## Tehnologije

Python, LangChain, LangGraph, Claude API (Anthropic), SQLite, Pandas, Streamlit, MCP (Model Context Protocol)
