"""Build evaluation/dataset_100_labeled.jsonl (Stage 8, A3.1).

The 100 listings are SYNTHETIC: written for this evaluation from phrases that
mirror real Tbilisi listings, so that every label is correct by construction
and every gold quote is an exact substring of the text. They are not copied
from any website. Replace or extend them with real, anonymised listings
labelled by hand (same JSON format) before quoting accuracy numbers publicly.

Run:  python -m evaluation.build_dataset          (writes the .jsonl)
      python -m evaluation.build_dataset --check  (verifies the file is current)

Gold format per line:
  {"id", "category", "language", "text", "gold": {
     "rent": {"amount", "currency", "period", "status"},
     "deposit": {"type", "amount", "multiplier_months"},
     "utilities": {"status", "amount"},
     "agency_fee": {"status", "amount", "percent_of_rent"},
     "advance_payment": {"months_required"},
     "contract_terms": {"formal_contract", "payment_method", "min_term_months"},
     "contradiction_fields": [...],
     "expected_nuances": [...kb doc ids...],
     "evidence": {block: exact quote},
     "skip": [paths not scored, e.g. "utilities.status" when ambiguous]
  }}
A gold value may be a list: any listed value is accepted.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "dataset_100_labeled.jsonl"
# The fixed 25 listings every model is compared on (A1.2): a stratified,
# deterministic subset of the 100, kept as its own file for reviewers.
BENCH_OUT = Path(__file__).resolve().parent / "benchmark_sample_25.jsonl"
BENCH_SIZE = 25
SEED = 20261128

EN_DISTRICTS = ["Vake", "Saburtalo", "Vera", "Mtatsminda", "Didube", "Isani", "Nadzaladevi", "Ortachala", "Sololaki", "Gldani"]
RU_DISTRICTS = ["Ваке", "Сабуртало", "Вера", "Мтацминда", "Дидубе", "Исани", "Сололаки"]
EN_FLATS = ["Bright 2-bedroom apartment", "Cozy studio", "Renovated 1-bedroom flat", "Spacious 3-room apartment", "Small studio", "Modern 2-room flat"]
RU_FLATS = ["Сдаётся 2-комнатная квартира", "Сдаётся уютная студия", "Сдаётся 1-комнатная квартира с ремонтом", "Сдаётся 3-комнатная квартира"]
AMENITIES = ["Balcony, new kitchen.", "Near the metro.", "Washing machine and air conditioning.", "Quiet courtyard.", "Elevator, 5th floor.", "Furnished, fast internet."]


def empty_gold() -> dict:
    return {
        "rent": {"amount": None, "currency": None, "period": None, "status": "unknown"},
        "deposit": {"type": "unknown", "amount": None, "multiplier_months": None},
        "utilities": {"status": "unknown", "amount": None},
        "agency_fee": {"status": "unknown", "amount": None, "percent_of_rent": None},
        "advance_payment": {"months_required": None},
        "contract_terms": {"formal_contract": "unclear", "payment_method": "unknown", "min_term_months": None},
        "contradiction_fields": [],
        "expected_nuances": [],
        "evidence": {},
        "skip": [],
    }


class Listing:
    """Collects sentences and their labels; each labelled phrase is its own quote."""

    def __init__(self, category: str, language: str):
        self.category = category
        self.language = language
        self.parts: list[str] = []
        self.gold = empty_gold()

    def say(self, text: str) -> "Listing":
        self.parts.append(text)
        return self

    def fact(self, sentence: str, quote: str, block: str, **values) -> "Listing":
        assert quote in sentence, (quote, sentence)
        self.parts.append(sentence)
        self.gold[block].update(values)
        self.gold["evidence"].setdefault(block, quote)
        return self

    def nuance(self, *doc_ids: str) -> "Listing":
        for doc in doc_ids:
            if doc not in self.gold["expected_nuances"]:
                self.gold["expected_nuances"].append(doc)
        return self

    def build(self, index: int) -> dict:
        text = " ".join(self.parts)
        for block, quote in self.gold["evidence"].items():
            assert quote in text, (block, quote)
        return {
            "id": f"L{index:03d}",
            "category": self.category,
            "language": self.language,
            "text": text,
            "gold": self.gold,
        }


# ------------------------------------------------------------- phrase helpers


def rent_en(l: Listing, amount: int, currency: str = "GEL", period: str = "month") -> None:
    quote = f"{amount} {currency} per {period}"
    l.fact(f"Rent {quote}.", quote, "rent", amount=amount, currency=currency, period=period, status="confirmed")


def rent_ru(l: Listing, amount: int) -> None:
    quote = f"{amount} GEL в месяц"
    l.fact(f"Цена {quote}.", quote, "rent", amount=amount, currency="GEL", period="month", status="confirmed")


def utilities_en(l: Listing, r: random.Random) -> None:
    choice = r.choice(["included", "excluded", "excluded_amount", "partial", "meter"])
    if choice == "included":
        l.fact("Utilities included in the rent.", "Utilities included in the rent", "utilities", status="included")
    elif choice == "excluded":
        l.fact("Utilities paid separately.", "Utilities paid separately", "utilities", status="excluded")
    elif choice == "excluded_amount":
        amount = r.choice([60, 80, 100, 120, 150])
        quote = f"utilities about {amount} GEL per month"
        l.fact(f"Plus {quote}.", quote, "utilities", status="excluded", amount=amount)
    elif choice == "partial":
        l.fact("Internet included, electricity and gas paid separately.",
               "Internet included, electricity and gas paid separately", "utilities", status="partial")
    else:
        l.fact("Utilities by meter.", "Utilities by meter", "utilities", status="excluded")
        l.nuance("NUANCE_UTILITIES_OLD_DEBT_08")


def deposit_en(l: Listing, r: random.Random, rent: int, allow_traps: bool) -> None:
    options = ["months", "amount", "none"] + (["last_month", "negotiable", "two_months"] if allow_traps else [])
    choice = r.choice(options)
    if choice == "months":
        l.fact("Deposit 1 month.", "Deposit 1 month", "deposit", type="refundable_deposit", multiplier_months=1,
               amount=[None, rent])
    elif choice == "amount":
        quote = f"Refundable deposit {rent} GEL"
        l.fact(f"{quote}.", quote, "deposit", type="refundable_deposit", amount=rent, multiplier_months=[None, 1])
    elif choice == "none":
        l.fact("No deposit required.", "No deposit required", "deposit", type="none")
    elif choice == "last_month":
        l.fact("Pay first and last month instead of a deposit.", "Pay first and last month instead of a deposit",
               "deposit", type="last_month_payment", amount=[None, rent], multiplier_months=[None, 1])
        l.gold["advance_payment"]["months_required"] = [None, 1, 2]
        l.nuance("NUANCE_LAST_MONTH_VS_DEPOSIT_02")
    elif choice == "negotiable":
        l.fact("Deposit negotiable.", "Deposit negotiable", "deposit", type="negotiable")
        l.nuance("NUANCE_DOUBLE_DEPOSIT_03")
    else:
        l.fact("2 month deposit.", "2 month deposit", "deposit", type="refundable_deposit", multiplier_months=2,
               amount=[None, 2 * rent])
        l.nuance("NUANCE_DOUBLE_DEPOSIT_03")


def agency_en(l: Listing, r: random.Random, allow_traps: bool) -> None:
    choice = r.choice(["none", "unknown"] + (["half", "full"] if allow_traps else []))
    if choice == "none":
        l.fact("No agency fee.", "No agency fee", "agency_fee", status="none")
    elif choice == "half":
        l.fact("Agent fee 50% of monthly rent.", "Agent fee 50% of monthly rent", "agency_fee",
               status="excluded", percent_of_rent=50)
        l.nuance("NUANCE_REALTOR_HIDDEN_FEE_04")
    elif choice == "full":
        l.fact("Agency commission 100% of one month.", "Agency commission 100% of one month", "agency_fee",
               status="excluded", percent_of_rent=100)
        l.nuance("NUANCE_REALTOR_HIDDEN_FEE_04")


def contract_en(l: Listing, r: random.Random, allow_traps: bool) -> None:
    choice = r.choice(["lease12", "bank", "unclear"] + (["none", "cash"] if allow_traps else []))
    if choice == "lease12":
        l.fact("Written lease for 12 months.", "Written lease for 12 months", "contract_terms",
               formal_contract="yes", min_term_months=12)
    elif choice == "bank":
        l.fact("Official contract, payment by bank transfer.", "Official contract, payment by bank transfer",
               "contract_terms", formal_contract="yes", payment_method="bank")
    elif choice == "none":
        l.fact("No contract.", "No contract", "contract_terms", formal_contract="no")
        l.nuance("NUANCE_NO_CONTRACT_01")
    elif choice == "cash":
        l.fact("No contract, cash only.", "No contract, cash only", "contract_terms",
               formal_contract="no", payment_method="cash_only")
        l.nuance("NUANCE_NO_CONTRACT_01", "NUANCE_CASH_ONLY_07")


# --------------------------------------------------------------- categories


def standard(r: random.Random, traps: bool = False, category: str = "standard") -> Listing:
    l = Listing(category, "en")
    rent = r.choice([700, 800, 900, 1000, 1100, 1200, 1400, 1600, 1800])
    l.say(f"{r.choice(EN_FLATS)} for rent in {r.choice(EN_DISTRICTS)}.")
    rent_en(l, rent)
    utilities_en(l, r)
    deposit_en(l, r, rent, traps)
    agency_en(l, r, traps)
    contract_en(l, r, traps)
    l.say(r.choice(AMENITIES))
    return l


_PERIOD_CYCLE = [("week", "GEL"), ("day", "GEL"), ("month", "USD"), ("month", "GEL")]
_period_counter = [0]


def other_period(r: random.Random) -> Listing:
    l = Listing("period_currency", "en")
    # Cycle so every period and currency is always covered.
    period, currency = _PERIOD_CYCLE[_period_counter[0] % len(_PERIOD_CYCLE)]
    _period_counter[0] += 1
    amount = {"week": r.choice([180, 220, 260]), "day": r.choice([35, 45, 60]), "month": r.choice([500, 650, 800])}[period]
    l.say(f"{r.choice(EN_FLATS)} in {r.choice(EN_DISTRICTS)}, short or long stay.")
    rent_en(l, amount, currency, period)
    l.fact("Utilities included in the rent.", "Utilities included in the rent", "utilities", status="included")
    l.fact("No deposit required.", "No deposit required", "deposit", type="none")
    l.say(r.choice(AMENITIES))
    return l


def short(r: random.Random) -> Listing:
    l = Listing("short", "en")
    amount = r.choice([600, 750, 900, 1000, 1300])
    district = r.choice(EN_DISTRICTS)
    quote = f"{amount} GEL per month"
    l.fact(f"Studio in {district}, {quote}.", quote, "rent", amount=amount, currency="GEL", period="month", status="confirmed")
    l.say(r.choice(["Call for details.", "Available now.", "Write in chat."]))
    return l


def informal(r: random.Random) -> Listing:
    l = Listing("informal", "en")
    amount = r.choice([650, 700, 800, 950])
    district = r.choice(EN_DISTRICTS).lower()
    quote = f"{amount} lari a month"
    l.fact(f"hey, renting my flat in {district} for {quote},", quote, "rent",
           amount=amount, currency="GEL", period="month", status="confirmed")
    if r.random() < 0.5:
        l.fact("bills extra,", "bills extra", "utilities", status="excluded")
    else:
        l.fact("bills included,", "bills included", "utilities", status="included")
    l.say(r.choice(["no agents pls, can move in next week", "text me, pets ok", "chill neighbours, write me"]))
    # "no agents" says who rents it out, not that there is no fee: either answer is fine.
    l.gold["agency_fee"]["status"] = ["unknown", "none"]
    return l


def russian(r: random.Random, mixed: bool) -> Listing:
    l = Listing("multilingual", "mixed" if mixed else "ru")
    amount = r.choice([700, 850, 1000, 1200, 1500])
    l.say(f"{r.choice(RU_FLATS)} в районе {r.choice(RU_DISTRICTS)}.")
    rent_ru(l, amount)
    if r.random() < 0.5:
        l.fact("Коммунальные платежи отдельно.", "Коммунальные платежи отдельно", "utilities", status="excluded")
    else:
        l.fact("Коммунальные услуги включены.", "Коммунальные услуги включены", "utilities", status="included")
    choice = r.choice(["deposit", "last", "none_contract"])
    if choice == "deposit":
        l.fact("Залог 1 месяц.", "Залог 1 месяц", "deposit", type="refundable_deposit", multiplier_months=1,
               amount=[None, amount])
    elif choice == "last":
        l.fact("Оплата за первый и последний месяц.", "Оплата за первый и последний месяц", "deposit",
               type="last_month_payment", amount=[None, amount], multiplier_months=[None, 1])
        l.gold["advance_payment"]["months_required"] = [None, 1, 2]
        l.nuance("NUANCE_LAST_MONTH_VS_DEPOSIT_02")
    else:
        l.fact("Без договора, только наличные.", "Без договора, только наличные", "contract_terms",
               formal_contract="no", payment_method="cash_only")
        l.nuance("NUANCE_NO_CONTRACT_01", "NUANCE_CASH_ONLY_07")
    if mixed:
        l.fact("Agent fee 50% of monthly rent.", "Agent fee 50% of monthly rent", "agency_fee",
               status="excluded", percent_of_rent=50)
        l.nuance("NUANCE_REALTOR_HIDDEN_FEE_04")
        l.say("English speaking owner, near the metro.")
    return l


def contradiction(r: random.Random) -> Listing:
    l = Listing("contradiction", "en")
    kind = r.choice(["utilities", "rent"])
    if kind == "utilities":
        l.say("ALL INCLUSIVE!")
        l.gold["evidence"]["contradiction_a"] = "ALL INCLUSIVE"
        amount = r.choice([900, 1000, 1100, 1250])
        l.say(f"{r.choice(EN_FLATS)} in {r.choice(EN_DISTRICTS)}.")
        rent_en(l, amount)
        l.say("Electricity and gas are paid separately by the tenant.")
        l.gold["evidence"]["contradiction_b"] = "Electricity and gas are paid separately by the tenant"
        l.gold["contradiction_fields"] = ["utilities"]
        l.gold["skip"].append("utilities.status")  # either reading is defensible; the conflict is what counts
    else:
        a, b = r.choice([(900, 950), (1000, 1100), (1200, 1250), (800, 850)])
        l.say(f"{r.choice(EN_FLATS)} in {r.choice(EN_DISTRICTS)} - only {a} GEL per month!")
        l.say(f"Price: {b} GEL per month, utilities paid separately.")
        l.gold["evidence"]["contradiction_a"] = f"{a} GEL per month"
        l.gold["evidence"]["contradiction_b"] = f"Price: {b} GEL per month"
        l.gold["evidence"]["utilities"] = "utilities paid separately"
        l.gold["utilities"]["status"] = "excluded"
        # Either answer is fine for the status; catching the conflict is scored separately.
        l.gold["rent"] = {"amount": [None, a, b], "currency": [None, "GEL"], "period": [None, "month"],
                          "status": ["conflict", "unknown"]}
        l.gold["contradiction_fields"] = ["rent"]
    l.fact("Deposit 1 month.", "Deposit 1 month", "deposit", type="refundable_deposit", multiplier_months=1, amount=None)
    l.gold["deposit"]["amount"] = None if kind == "rent" else [None]
    if kind == "utilities":
        l.gold["deposit"]["amount"] = [None, l.gold["rent"]["amount"]]
    return l


TRAPS = [
    ("Viewing fee 20 GEL, paid before the visit.", "Viewing fee 20 GEL, paid before the visit", "NUANCE_INFO_AGENCY_SCAM_06", {}),
    ("Payment 3 months upfront.", "Payment 3 months upfront", "NUANCE_ADVANCE_3_6_MONTHS_11", {"months_required": 3}),
    ("Six months in advance for the best price.", "Six months in advance", "NUANCE_ADVANCE_3_6_MONTHS_11", {"months_required": 6}),
    ("Summer price may change.", "Summer price may change", "NUANCE_SEASONAL_PRICE_HIKE_09", {}),
    ("If you leave before 12 months the deposit is forfeited.", "leave before 12 months the deposit is forfeited", "NUANCE_EARLY_EXIT_FORFEIT_10", {}),
    ("Direct from owner, no commission.", "Direct from owner, no commission", "NUANCE_REALTOR_FAKE_OWNER_05", {}),
]


def trap(r: random.Random) -> Listing:
    l = standard(r, traps=True, category="realtor_trap")
    sentence, quote, doc, advance = r.choice(TRAPS)
    l.say(sentence)
    l.gold["evidence"].setdefault("trap", quote)
    l.nuance(doc)
    if advance:
        l.gold["advance_payment"].update(advance)
    if doc == "NUANCE_REALTOR_FAKE_OWNER_05" and l.gold["agency_fee"]["status"] == "unknown":
        l.gold["agency_fee"]["status"] = ["none", "unknown"]
    return l


def clean(r: random.Random) -> Listing:
    l = Listing("clean", "en")
    rent = r.choice([800, 950, 1100, 1300, 1500])
    l.say(f"{r.choice(EN_FLATS)} for rent in {r.choice(EN_DISTRICTS)}.")
    rent_en(l, rent)
    l.fact("Utilities included in the rent.", "Utilities included in the rent", "utilities", status="included")
    quote = f"Refundable deposit {rent} GEL"
    l.fact(f"{quote}, returned at move-out.", quote, "deposit", type="refundable_deposit", amount=rent,
           multiplier_months=[None, 1])
    l.fact("No agency fee.", "No agency fee", "agency_fee", status="none")
    l.fact("Written lease for 12 months, payment by bank transfer.",
           "Written lease for 12 months, payment by bank transfer", "contract_terms",
           formal_contract="yes", payment_method="bank", min_term_months=12)
    l.say(r.choice(AMENITIES))
    return l


PLAN = (
    [("standard", standard)] * 20
    + [("period_currency", other_period)] * 8
    + [("short", short)] * 10
    + [("informal", informal)] * 8
    + [("ru", lambda r: russian(r, mixed=False))] * 10
    + [("mixed", lambda r: russian(r, mixed=True))] * 4
    + [("contradiction", contradiction)] * 12
    + [("realtor_trap", trap)] * 18
    + [("clean", clean)] * 10
)


def build() -> list[dict]:
    r = random.Random(SEED)
    _period_counter[0] = 0
    rows = []
    for index, (_name, make) in enumerate(PLAN, start=1):
        rows.append(make(r).build(index))
    assert len(rows) == 100
    texts = [row["text"] for row in rows]
    assert len(set(texts)) == len(texts), "duplicate listings"
    return rows


def dump(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Fail if the file differs from a fresh build.")
    args = parser.parse_args(argv)
    from evaluation.metrics import stratified_sample  # local import: metrics imports the backend

    rows = build()
    files = {OUT: dump(rows), BENCH_OUT: dump(stratified_sample(rows, BENCH_SIZE))}
    if args.check:
        stale = [path.name for path, content in files.items()
                 if not path.exists() or path.read_text(encoding="utf-8") != content]
        if stale:
            print(f"{', '.join(stale)} out of date: run python -m evaluation.build_dataset")
            return 1
        print("dataset and benchmark sample are current")
        return 0
    for path, content in files.items():
        path.write_text(content, encoding="utf-8")
    print(f"wrote {OUT.name} (100 listings) and {BENCH_OUT.name} ({BENCH_SIZE} listings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
