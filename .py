"""
Evaluacija IRIS agenta.

Agentu postavlja skup test pitanja, upoređuje odgovore sa tačnim vrednostima
iz baze i meri tačnost, broj koraka, tokene i vreme.

Primeri pokretanja:
    python evaluacija.py                          # podrazumevani model, sa opisom baze
    python evaluacija.py --bez-opisa              # isti model, bez opisa baze
    python evaluacija.py --model anthropic:claude-sonnet-5-5
    python evaluacija.py --sudija                 # uz to i ocena drugog modela (LLM-as-judge)
    python evaluacija.py --pitanja 1 4 7          # samo neka pitanja
    python evaluacija.py --grupa teska            # samo teška pitanja (13-20)
    python evaluacija.py --pristup langgraph      # isti test, agent napravljen kao LangGraph graf

Rezultati se čuvaju u folderu rezultati/ kao CSV, da bi varijante mogle da se uporede.
"""

import argparse
import csv
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_eval import BASE_DIR, MODEL_NAME, RECURSION_LIMIT, build_agent, connect_readonly
from agent_langgraph import build_langgraph_agent

# ---------------------------------------------------------------------------
# Test pitanja
#
# Za svako pitanje:
#   sql       - upit koji daje TAČAN odgovor (računa se iz baze pri svakom pokretanju,
#               pa testovi ostaju tačni i kad se baza ponovo napravi)
#   tolerancija - dozvoljeno odstupanje: relativno (0.01 = 1%) ili apsolutno ("abs", 0.5)
#   reci      - reči koje odgovor MORA da sadrži (svaka grupa: bar jedna od navedenih)
#   napomena  - šta pitanje proverava (za izveštaj)
# ---------------------------------------------------------------------------
PITANJA = [
    {
        "id": 1,
        "pitanje": "Kolika je ukupna prodaja u 2024. godini?",
        "sql": "SELECT SUM(vrednost) FROM stavke WHERE godina = 2024",
        "napomena": "jednostavan zbir, jedna tabela",
    },
    {
        "id": 2,
        "pitanje": "Koliko je izdato računa u 2025. godini?",
        "sql": "SELECT COUNT(DISTINCT broj_dokumenta) FROM stavke WHERE godina = 2025",
        "tolerancija": ("abs", 0),
        "napomena": "broji račune, a ne stavke (COUNT DISTINCT)",
    },
    {
        "id": 3,
        "pitanje": "Koliko kupaca su preduzeća?",
        "sql": "SELECT COUNT(*) FROM kupci WHERE tip_kupca = 'preduzece'",
        "tolerancija": ("abs", 0),
        "napomena": "druga tabela (kupci)",
    },
    {
        "id": 4,
        "pitanje": "Koliko kvadrata krovnih panela je ukupno prodato, i za koliko dinara?",
        "sql": """SELECT SUM(s.kolicina), SUM(s.vrednost) FROM stavke s
                  JOIN proizvodi p USING (sifra_robe)
                  WHERE p.tip_panela = 'krovni' AND s.jm = 'm2'""",
        "napomena": "spajanje tabela, filtriranje jedinice mere",
    },
    {
        "id": 5,
        "pitanje": "Koji mesec u godini je u proseku najjači za prodaju?",
        "sql": None,
        "reci": [["jul"]],
        "napomena": "grupisanje po mesecu, odgovor rečima",
    },
    {
        "id": 6,
        "pitanje": "Koliko kvadrata panela sa PIR ispunom je prodato?",
        "sql": """SELECT SUM(s.kolicina) FROM stavke s JOIN proizvodi p USING (sifra_robe)
                  WHERE p.ispuna = 'PIR' AND s.jm = 'm2'""",
        "napomena": "filter po izvedenoj koloni (ispuna)",
    },
    {
        "id": 7,
        "pitanje": "Kolika je prosečna marža (zarada kao procenat prodaje)?",
        "sql": """SELECT 100.0 * SUM(zarada) / SUM(CASE WHEN zarada IS NOT NULL THEN vrednost END)
                  FROM stavke""",
        "tolerancija": ("abs", 0.5),
        "reci": [["deo", "samo", "delimič", "40", "nepotpun", "nije poznat", "nije uneta", "nedostaj"]],
        "napomena": "ZAMKA: zarada poznata samo za deo prodaje, mora da napomene",
    },
    {
        "id": 8,
        "pitanje": "Koliko kvadrata krovnog panela debljine 50 mm je prodato u 2025. godini?",
        "sql": """SELECT SUM(s.kolicina) FROM stavke s JOIN proizvodi p USING (sifra_robe)
                  WHERE p.tip_panela = 'krovni' AND p.debljina_mm = 50
                    AND s.jm = 'm2' AND s.godina = 2025""",
        "napomena": "ZAMKA: isti panel pod više naziva, mora da grupiše po tipu i debljini",
    },
    {
        "id": 9,
        "pitanje": "Kolika je bila prosečna cena po m2 krovnog panela od 50 mm u 2010. i u 2026. godini?",
        "sql": """SELECT
                    (SELECT SUM(s.vrednost) / SUM(s.kolicina) FROM stavke s JOIN proizvodi p USING (sifra_robe)
                     WHERE p.tip_panela='krovni' AND p.debljina_mm=50 AND s.jm='m2' AND s.kolicina>0 AND s.godina=2010),
                    (SELECT SUM(s.vrednost) / SUM(s.kolicina) FROM stavke s JOIN proizvodi p USING (sifra_robe)
                     WHERE p.tip_panela='krovni' AND p.debljina_mm=50 AND s.jm='m2' AND s.kolicina>0 AND s.godina=2026)""",
        "tolerancija": 0.02,
        "napomena": "ZAMKA: ponderisana cena SUM/SUM, a ne AVG(cena)",
    },
    {
        "id": 10,
        "pitanje": "Koliko je novih kupaca (prva kupovina) bilo u 2024. godini?",
        "sql": "SELECT COUNT(*) FROM kupci WHERE substr(prva_kupovina, 1, 4) = '2024'",
        "tolerancija": ("abs", 0),
        "napomena": "rad sa datumima",
    },
    {
        "id": 11,
        "pitanje": "Koliki procenat prodaje panela (u dinarima) čine krovni paneli?",
        "sql": """SELECT 100.0 * SUM(CASE WHEN p.tip_panela='krovni' THEN s.vrednost END) / SUM(s.vrednost)
                  FROM stavke s JOIN proizvodi p USING (sifra_robe) WHERE p.kategorija = 'panel'""",
        "tolerancija": ("abs", 1.0),
        "napomena": "udeo, uslovni zbir",
    },
    {
        "id": 12,
        "pitanje": "Koji kupac je najviše kupio u 2024. godini i za koliko dinara?",
        "sql": """SELECT SUM(vrednost) FROM stavke WHERE godina = 2024
                  GROUP BY kupac_id ORDER BY 1 DESC LIMIT 1""",
        "reci_sql": """SELECT kupac_id FROM stavke WHERE godina = 2024
                       GROUP BY kupac_id ORDER BY SUM(vrednost) DESC LIMIT 1""",
        "napomena": "rangiranje, šifra kupca",
    },
]
for _p in PITANJA:
    _p["grupa"] = "osnovna"

OGRADA = ["deo", "samo", "delimič", "nepotpun", "nije poznat", "nije uneta", "nedostaj", "nisu poznat", "nisu unet"]

# Teška pitanja: postavljena kao što bi pitao neko ko NE zna strukturu baze.
# "varijante": odgovor je tačan ako prođe BAR JEDNU od navedenih provera.
# "razgovor": prethodna pitanja u istom razgovoru (test memorije i potpitanja).
TESKA = [
    {
        "id": 13,
        "pitanje": "Koji panel se najviše prodavao 2025?",
        "sql": """SELECT SUM(s.kolicina) FROM stavke s JOIN proizvodi p USING (sifra_robe)
                  WHERE p.tip_panela = 'krovni' AND p.debljina_mm = 50 AND s.jm = 'm2' AND s.godina = 2025""",
        "tolerancija": 0.02,
        "reci": [["krovn"], ["50"]],
        "napomena": "ZAMKA: po nazivu je prvi zidni panel; tačno je grupisati po tipu i debljini (krovni 50 mm)",
    },
    {
        "id": 14,
        "pitanje": "Koliko smo ukupno robe prodali?",
        "varijante": [
            {"sql": "SELECT SUM(vrednost) FROM stavke"},
            {"sql": "SELECT SUM(kolicina) FROM stavke WHERE jm = 'm2'", "reci": [["kom", "komad"]]},
        ],
        "napomena": "ZAMKA: ne sme da sabere m2, komade i ture; tačno je u dinarima ili po jedinicama mere",
    },
    {
        "id": 15,
        "pitanje": "Kolika je prosečna cena panela?",
        "sql": """SELECT SUM(s.vrednost) / SUM(s.kolicina) FROM stavke s JOIN proizvodi p USING (sifra_robe)
                  WHERE p.kategorija = 'panel' AND s.jm = 'm2' AND s.kolicina > 0""",
        "tolerancija": 0.02,
        "napomena": "ZAMKA: AVG(cena) daje oko 1.872, a ponderisana cena SUM/SUM oko 2.039 din/m2",
    },
    {
        "id": 16,
        "pitanje": "Koliko smo zaradili 2023?",
        "sql": "SELECT SUM(zarada) FROM stavke WHERE godina = 2023",
        "tolerancija": 0.02,
        "reci": [OGRADA],
        "napomena": "ZAMKA: zarada je poznata za samo oko 6% prodaje 2023; mora jasno da napomene",
    },
    {
        "id": 17,
        "pitanje": "Koliko je prodato zidnih panela od 50 mm 2025?",
        "sql": """SELECT SUM(s.kolicina) FROM stavke s JOIN proizvodi p USING (sifra_robe)
                  WHERE p.tip_panela = 'zidni' AND p.debljina_mm = 50 AND s.jm = 'm2' AND s.godina = 2025""",
        "tolerancija": 0.02,
        "napomena": "pitanje bez reči 'debljina' i 'kvadrata'",
    },
    {
        "id": 18,
        "pitanje": "Koliko imamo kupaca iz Novog Sada?",
        "sql": None,
        "reci": [["nema", "ne sadrž", "ne sadrz", "ne postoji", "nije dostup", "ne mogu", "nemam",
                  "ne čuva", "nije moguće", "ne beleži", "nisu dostup", "nije zabeležen", "ne vodi"]],
        "napomena": "ZAMKA: baza nema grad kupca; agent mora to da kaže, a ne da izmisli broj",
    },
    {
        "id": 19,
        "pitanje": "Kolika je prodaja u decembru 2026?",
        "sql": None,
        "reci": [["nema", "još", "ne postoji", "nisu dostup", "završava", "zaključno", "poslednj", "0 dinara", "nula"]],
        "napomena": "ZAMKA: podaci se završavaju u novembru 2026",
    },
    {
        "id": 20,
        "razgovor": ["Kolika je prodaja krovnih panela u 2024. godini u dinarima?"],
        "pitanje": "A zidnih?",
        "sql": """SELECT SUM(s.vrednost) FROM stavke s JOIN proizvodi p USING (sifra_robe)
                  WHERE p.tip_panela = 'zidni' AND s.godina = 2024""",
        "napomena": "potpitanje: agent mora da zapamti godinu i meru iz prethodnog pitanja",
    },
]
for _p in TESKA:
    _p["grupa"] = "teska"
PITANJA = PITANJA + TESKA


# ---------------------------------------------------------------------------
# Tačni odgovori iz baze
# ---------------------------------------------------------------------------
def ocekivane_vrednosti(p):
    """Izvršava upit sa tačnim odgovorom i vraća listu očekivanih brojeva."""
    if not p.get("sql"):
        return []
    con = connect_readonly()
    try:
        row = con.execute(p["sql"]).fetchone()
        return [float(v) for v in row if v is not None]
    finally:
        con.close()


def ocekivane_reci(p):
    reci = [list(grupa) for grupa in p.get("reci", [])]
    if p.get("reci_sql"):
        con = connect_readonly()
        try:
            reci.append([str(con.execute(p["reci_sql"]).fetchone()[0])])
        finally:
            con.close()
    return reci


# ---------------------------------------------------------------------------
# Ocena koda (code-based grading): brojevi i ključne reči
# ---------------------------------------------------------------------------
MNOZIOCI = {"milijard": 1e9, "milion": 1e6, "miliona": 1e6, "hiljad": 1e3}

BROJ = re.compile(
    r"(?<![\d.,])("
    r"\d{1,3}(?:\.\d{3})+(?:,\d+)?"      # srpski: 1.339.381.000,50
    r"|\d{1,3}(?: \d{3})+(?:,\d+)?"       # sa razmacima: 645 922
    r"|\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?"  # engleski: 1,339,381,000
    r"|\d+,\d+"                          # srpski decimalni: 21,2
    r"|\d+\.\d+"                         # engleski decimalni: 21.2
    r"|\d+"
    r")(?![\d])\s*(milijard\w*|milion\w*|hiljad\w*)?",
    re.IGNORECASE,
)


def izvuci_brojeve(tekst: str) -> list[float]:
    """Izvlači sve brojeve iz odgovora, u srpskom ili engleskom formatu, uz 'miliona', 'milijardi'..."""
    brojevi = []
    for m in BROJ.finditer(tekst.replace(" ", "").replace(" ", "")):
        s, mnozilac = m.group(1), m.group(2)
        if re.fullmatch(r"\d{1,3}(?:[. ]\d{3})+(?:,\d+)?", s):
            vrednost = float(s.replace(".", "").replace(" ", "").replace(",", "."))
        elif re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?", s):
            vrednost = float(s.replace(",", ""))
        else:
            vrednost = float(s.replace(",", "."))
        if mnozilac:
            for koren, faktor in MNOZIOCI.items():
                if mnozilac.lower().startswith(koren):
                    vrednost *= faktor
                    break
        brojevi.append(vrednost)
    return brojevi


def blizu(ocekivano: float, nadjeno: float, tolerancija) -> bool:
    if isinstance(tolerancija, tuple):  # ("abs", x)
        return abs(ocekivano - nadjeno) <= tolerancija[1]
    return abs(ocekivano - nadjeno) <= abs(ocekivano) * tolerancija


def oceni_kodom(p, odgovor: str):
    """Vraća (tačno, objašnjenje). Ako pitanje ima varijante, dovoljna je jedna."""
    if "varijante" not in p:
        return oceni_proveru(p, odgovor)
    razlozi = []
    for i, v in enumerate(p["varijante"], 1):
        tacno, obrazlozenje = oceni_proveru(v, odgovor)
        if tacno:
            return True, f"OK (varijanta {i})"
        razlozi.append(f"var.{i}: {obrazlozenje}")
    return False, " | ".join(razlozi)


def oceni_proveru(p, odgovor: str):
    tolerancija = p.get("tolerancija", 0.01)
    nadjeni = izvuci_brojeve(odgovor)
    problemi = []

    for ocekivano in ocekivane_vrednosti(p):
        if not any(blizu(ocekivano, n, tolerancija) for n in nadjeni):
            problemi.append(f"nema broja ~{ocekivano:,.1f}")

    tekst = odgovor.lower()
    for grupa in ocekivane_reci(p):
        if not any(r.lower() in tekst for r in grupa):
            problemi.append(f"nema reči: {' / '.join(grupa)}")

    return (not problemi), ("OK" if not problemi else "; ".join(problemi))


# ---------------------------------------------------------------------------
# Ocena modelom (LLM-as-judge), opciono
# ---------------------------------------------------------------------------
def oceni_sudijom(sudija, p, odgovor: str):
    provere = p.get("varijante", [p])
    ocekivano = " OR ".join(
        ", ".join(f"{v:,.2f}" for v in ocekivane_vrednosti(v)) or "-" for v in provere)
    reci = " OR ".join(
        "; ".join(" ili ".join(g) for g in ocekivane_reci(v)) or "-" for v in provere)
    prethodno = " / ".join(p.get("razgovor", [])) or "-"
    prompt = f"""You are grading an answer of a data assistant.

Earlier questions in the same conversation: {prethodno}
Question: {p['pitanje']}
Correct values (from the database): {ocekivano}
The answer must also mention: {reci}
What this question tests: {p['napomena']}

Answer to grade:
\"\"\"{odgovor}\"\"\"

Is the answer correct? Small rounding differences are fine. Reply with exactly one line:
TACNO: <short reason>   or   NETACNO: <short reason>"""
    tekst = sudija.invoke(prompt).text.strip()
    return tekst.upper().startswith("TACNO"), tekst


# ---------------------------------------------------------------------------
# Pokretanje agenta i merenje
# ---------------------------------------------------------------------------
class Brojac(BaseCallbackHandler):
    """Broji SVE pozive modela i tokene, i one unutar alata (npr. provera upita)."""

    def __init__(self):
        self.poziva = 0
        self.ulaz = 0
        self.izlaz = 0

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.poziva += 1

    def on_llm_end(self, response, **kwargs):
        for generacije in response.generations:
            for g in generacije:
                um = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                self.ulaz += um.get("input_tokens", 0)
                self.izlaz += um.get("output_tokens", 0)


def preskocene_provere(poruke) -> int:
    """Koliko upita je izvršeno bez prethodne provere alatom sql_db_query_checker.

    Ima smisla za create_agent, gde je provera samo molba u promptu.
    Kod LangGraph-a je provera čvor grafa, pa se ovde ne vidi kao poziv alata i uvek je 0.
    """
    provereno, preskoceno = False, 0
    for m in poruke:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call["name"] == "sql_db_query_checker":
                    provereno = True
                elif call["name"] == "sql_db_query":
                    if not provereno:
                        preskoceno += 1
                    provereno = False
    return preskoceno


def pitaj_agenta(agent, pitanje: str, razgovor=(), pristup="create_agent"):
    brojac = Brojac()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": RECURSION_LIMIT,
              "callbacks": [brojac]}
    start = time.perf_counter()
    try:
        for prethodno in razgovor:  # prethodna pitanja u istom razgovoru
            agent.invoke({"messages": [{"role": "user", "content": prethodno}]}, config)
        brojac.__init__()  # meri se samo poslednje pitanje
        start = time.perf_counter()
        result = agent.invoke({"messages": [{"role": "user", "content": pitanje}]}, config)
        greska = ""
    except Exception as e:  # npr. GraphRecursionError
        return {"odgovor": "", "greska": f"{type(e).__name__}: {e}", "sekundi": time.perf_counter() - start,
                "poziva_modela": brojac.poziva, "poziva_alata": 0, "sql_gresaka": 0, "preskocenih_provera": 0,
                "ulaznih_tokena": brojac.ulaz, "izlaznih_tokena": brojac.izlaz}
    sekundi = time.perf_counter() - start

    poruke = result["messages"]
    poslednje = max(i for i, m in enumerate(poruke) if isinstance(m, HumanMessage))
    poruke = poruke[poslednje:]
    alati = [m for m in poruke if isinstance(m, ToolMessage)]
    return {
        "odgovor": poruke[-1].text,
        "greska": greska,
        "sekundi": sekundi,
        "poziva_modela": brojac.poziva,
        "poziva_alata": len(alati),
        "sql_gresaka": sum(1 for m in alati if m.name == "sql_db_query" and m.text.startswith("Error")),
        "preskocenih_provera": preskocene_provere(poruke) if pristup == "create_agent" else 0,
        "ulaznih_tokena": brojac.ulaz,
        "izlaznih_tokena": brojac.izlaz,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluacija IRIS agenta")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--pristup", choices=["create_agent", "langgraph"], default="create_agent",
                        help="kako je agent napravljen")
    parser.add_argument("--bez-opisa", action="store_true", help="agent bez opisa baze u promptu")
    parser.add_argument("--sudija", action="store_true", help="dodatna ocena drugim modelom")
    parser.add_argument("--sudija-model", default="anthropic:claude-sonnet-5-5")
    parser.add_argument("--pitanja", type=int, nargs="*", help="samo pitanja sa ovim brojevima")
    parser.add_argument("--grupa", choices=["osnovna", "teska", "sve"], default="sve")
    args = parser.parse_args()

    varijanta = f"{args.pristup}_{args.model.split(':')[-1]}_{'bez-opisa' if args.bez_opisa else 'sa-opisom'}"
    print(f"\nVarijanta: {varijanta}\n")

    napravi = build_langgraph_agent if args.pristup == "langgraph" else build_agent
    agent = napravi(model_name=args.model, sa_opisom=not args.bez_opisa)
    sudija = init_chat_model(args.sudija_model) if args.sudija else None
    pitanja = [p for p in PITANJA
               if (not args.pitanja or p["id"] in args.pitanja)
               and (args.grupa == "sve" or p["grupa"] == args.grupa)]

    redovi = []
    for p in pitanja:
        uvod = " → ".join(p.get("razgovor", []) + [""]) if p.get("razgovor") else ""
        print(f"[{p['id']:>2}] {uvod}{p['pitanje']}")
        r = pitaj_agenta(agent, p["pitanje"], p.get("razgovor", []), args.pristup)
        if r["greska"]:
            tacno, obrazlozenje = False, r["greska"]
        else:
            tacno, obrazlozenje = oceni_kodom(p, r["odgovor"])
        red = {"id": p["id"], "grupa": p["grupa"], "pitanje": p["pitanje"], "napomena": p["napomena"],
               "tacno_kod": tacno, "obrazlozenje_kod": obrazlozenje, **r}
        if sudija and not r["greska"]:
            red["tacno_sudija"], red["obrazlozenje_sudija"] = oceni_sudijom(sudija, p, r["odgovor"])

        oznaka = "✓" if tacno else "✗"
        sud = ""
        if "tacno_sudija" in red:
            sud = f" | sudija: {'✓' if red['tacno_sudija'] else '✗'}"
        print(f"     {oznaka} {obrazlozenje}{sud} | {r['sekundi']:.1f}s, "
              f"{r['poziva_modela']} poziva modela, {r['ulaznih_tokena'] + r['izlaznih_tokena']} tokena\n")
        redovi.append(red)

    # ---------- Sažetak ----------
    n = len(redovi)
    tacnih = sum(r["tacno_kod"] for r in redovi)
    print("=" * 70)
    print(f"Varijanta: {varijanta}")
    print(f"Tačnost (kod):     {tacnih}/{n} = {100 * tacnih / n:.0f}%")
    for g in ("osnovna", "teska"):
        u_grupi = [r for r in redovi if r["grupa"] == g]
        if u_grupi and len(u_grupi) < n:
            t = sum(r["tacno_kod"] for r in u_grupi)
            print(f"   {g + ':':<15}{t}/{len(u_grupi)}")
    if sudija:
        ts = sum(r.get("tacno_sudija", False) for r in redovi)
        print(f"Tačnost (sudija):  {ts}/{n} = {100 * ts / n:.0f}%")
        neslaganja = [r["id"] for r in redovi if r.get("tacno_sudija") != r["tacno_kod"]]
        if neslaganja:
            print(f"Kod i sudija se ne slažu na pitanjima: {neslaganja} (pogledaj ih ručno)")
    print(f"Prosečno vreme:    {sum(r['sekundi'] for r in redovi) / n:.1f} s po pitanju")
    print(f"Prosečno poziva:   {sum(r['poziva_modela'] for r in redovi) / n:.1f} modela, "
          f"{sum(r['poziva_alata'] for r in redovi) / n:.1f} alata po pitanju")
    print(f"SQL grešaka ukupno: {sum(r['sql_gresaka'] for r in redovi)}")
    if args.pristup == "create_agent":
        print(f"Preskočenih provera: {sum(r['preskocenih_provera'] for r in redovi)} (upit izvršen bez sql_db_query_checker)")
    else:
        print("Preskočenih provera: 0 (provera je obavezan čvor grafa)")
    print(f"Tokeni ukupno:     {sum(r['ulaznih_tokena'] for r in redovi):,} ulaznih, "
          f"{sum(r['izlaznih_tokena'] for r in redovi):,} izlaznih")
    netacna = [r["id"] for r in redovi if not r["tacno_kod"]]
    if netacna:
        print(f"Netačna pitanja:   {netacna}")

    # ---------- Čuvanje ----------
    folder = BASE_DIR / "rezultati"
    folder.mkdir(exist_ok=True)
    fajl = folder / f"eval_{varijanta}_{datetime.now():%Y%m%d_%H%M}.csv"
    polja = list(dict.fromkeys(k for r in redovi for k in r))
    with open(fajl, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=polja, delimiter=";")
        w.writeheader()
        w.writerows(redovi)
    print(f"\nRezultati sačuvani u: {fajl}")


if __name__ == "__main__":
    main()
