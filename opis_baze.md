Baza sadrži prodaju firme 3D Uno doo, koja prodaje sendvič panele (krovne i zidne) i prateću robu. Podaci su iz knjigovodstvenog programa IRIS, od novembra 2009. do novembra 2026. Svi iznosi su u dinarima (RSD).

Tabele:

stavke: jedna stavka sa izlaznog računa (jedan proizvod na jednom računu).

- datum (YYYY-MM-DD), godina, mesec: datum računa
- broj_dokumenta: broj računa; jedan račun ima više stavki
- kupac_id: šifra kupca (veza na kupci)
- sifra_robe: šifra proizvoda (veza na proizvodi)
- kolicina, jm: količina i jedinica mere (m2, kom, tr = tura prevoza, m, m3, kg...)
- cena: prodajna cena po jedinici mere, bez PDV-a
- vrednost: iznos stavke bez PDV-a (ovo je "prodaja" ili "promet")
- vrednost_sa_pdv: iznos sa PDV-om
- nabavna_vrednost, zarada: zarada je NULL kad nabavna vrednost nije uneta, a to je slučaj kod više od polovine stavki
- je_povrat: 1 ako je stavka povrat ili storno (negativna količina i vrednost)

proizvodi: šifarnik robe.

- naziv: naziv iz programa; nazivi nisu ujednačeni
- kategorija: panel, pricvrscivanje (vijci, jahači), drvo, usluga (ugradnja, montaža), prevoz, ostalo (limovi, opšivi, profili, ostali pribor)
- tip_panela: krovni ili zidni (samo za panele; NULL ako se iz naziva ne vidi)
- debljina_mm: debljina panela u milimetrima (NULL ako se iz naziva ne vidi)
- ispuna: PIR, PUR ili mineralna vuna (NULL ako nije navedena u nazivu)

kupci: anonimizovani kupci.

- kupac_id: šifra kupca (K0001, K0002...)
- tip_kupca: preduzece, preduzetnik, poljoprivredno gazdinstvo, ostalo
- prva_kupovina: datum prve kupovine

Pravila za upite:

- Nikad ne sabiraj količine sa različitim jedinicama mere. Za kvadrate panela filtriraj jm = 'm2'.
- Za prosečnu cenu po m2 koristi SUM(vrednost) / SUM(kolicina), uz kolicina > 0, a ne AVG(cena).
- Prodaja, promet i prihod znače SUM(vrednost) (bez PDV-a), osim ako korisnik izričito traži iznos sa PDV-om.
- Povrati su već uračunati kao negativne vrednosti, pa ih ne treba posebno oduzimati.
- Zaradu računaj samo nad stavkama gde zarada nije NULL i uvek reci da je zarada poznata samo za deo prodaje.
- tip_panela, debljina_mm i ispuna izvedeni su automatski iz naziva i mogu biti nepotpuni.
- Isti proizvod se često vodi pod više naziva i šifri. Kada se pitanje odnosi na panele („koji panel“, „najprodavaniji panel“), grupiši po tip_panela i debljina_mm, a ne po nazivu ili šifri. Po ispuni deli samo ako pitanje pominje ispunu (PIR, PUR, vuna). Prazna ispuna znači da ispuna nije navedena u nazivu, a ne da je to drugi proizvod. Proizvode bez tipa ili debljine navedi posebno.
