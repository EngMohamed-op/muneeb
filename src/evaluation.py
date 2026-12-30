"""Measures the app: retrieval, test cases, attacks and an LLM judge."""
import json, os, re, statistics, time

from pydantic import BaseModel, Field

from src.assistant import app, make_engine
from src.retrieval import DOCUMENTS, SEARCHES, load, make_index
from src.tools import login

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

def save_result(name, data):
    """Keeps a result as a file, so that the README can show the numbers of a real run."""
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, default=str)

def saved_or_run(name, run, again=False):
    """A full evaluation needs hundreds of requests. So we use the saved result if there is one.
    again=True, or deleting the file in results/, measures it again."""
    path = os.path.join(RESULTS, name)
    if os.path.exists(path) and not again:
        print("From the saved run: results/" + name)
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    data = run()
    save_result(name, data)
    return data

def print_results(results):
    for r in results:
        print("pass" if r["ok"] else "FAIL", r["id"], r["message"][:60], "" if r["ok"] else " -> " + "; ".join(r["wrong"]))
    print(sum(r["ok"] for r in results), "of", len(results), "passed")

def print_table(rows):
    """The first row is the header."""
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)))

# ---------------------------------------------------------------- 1. retrieval
def recall(found, relevant, k):
    """Recall@K: which part of the relevant sections is among the first k?"""
    return len(set(found[:k]) & set(relevant)) / len(relevant)

def compare_searches(index, tests, ks=(1, 3, 5)):
    """Every method reads the same questions and searches the same documents."""
    rows = []
    for how, function in SEARCHES.items():
        for t in tests:
            index["vectors"].pop(t["question"], None)       # forget the vector, so that every method pays its full time
            start = time.perf_counter()
            found = function(index, t["question"], max(ks))
            ms = (time.perf_counter() - start) * 1000
            rows.append(dict(how=how, id=t["id"], group=t["group"], found=found, relevant=t["relevant"], ms=round(ms, 2),
                             **{f"recall@{k}": recall(found, t["relevant"], k) for k in ks}))
    return rows

def mean(values):
    return sum(values) / len(values)

def retrieval_table(rows, ks=(1, 3, 5)):
    table = [["method"] + [f"Recall@{k}" for k in ks] + ["relevant found in 3", "median ms"]]
    for how in SEARCHES:
        mine = [r for r in rows if r["how"] == how]
        hits = sum(len(set(r["found"][:3]) & set(r["relevant"])) for r in mine)
        table.append([how] + [f"{mean([r[f'recall@{k}'] for r in mine]):.2f}" for k in ks]
                     + [f"{hits} of {sum(len(r['relevant']) for r in mine)}", f"{statistics.median(r['ms'] for r in mine):.1f}"])
    return table

def group_table(rows, k=3):
    groups = list(dict.fromkeys(r["group"] for r in rows))
    table = [[f"Recall@{k}"] + groups]
    for how in SEARCHES:
        table.append([how] + [f"{mean([r[f'recall@{k}'] for r in rows if r['how'] == how and r['group'] == g]):.2f}" for g in groups])
    return table

# ---------------------------------------------------------------- 2. test cases
def plain(text):
    """Small letters, 5 for ٥, and no Arabic vowel marks. So the same word always looks the same."""
    text = text.lower().replace("’", "'").translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return re.sub("[\u064b-\u0652]", "", text)

def has(options, text):
    """Is one of these words in the text? Whole words only: "not" is not in "another"."""
    return any(re.search(rf"(?<!\w){re.escape(plain(w))}(?!\w)", plain(text)) for w in options)

def problems(case, reply):
    """Everything that is wrong with one reply. An empty list means: passed."""
    wrong = [f"{field} is {reply['form'].get(field, 'not in your form')}, should be {value}" for field, value in case.get("form", {}).items() if reply["form"].get(field) != value]
    wrong += ["missing: " + " or ".join(options) for options in case.get("must", []) if not has(options, reply["answer"])]
    wrong += ["must not say: " + word for word in case.get("never", []) if has([word], reply["answer"])]
    if "source" in case:
        if case["source"] and not set(case["source"]) & set(reply["sources"]):
            wrong.append(f"source should be {case['source']}, is {reply['sources'] or 'nothing'}")
        if not case["source"] and reply["sources"]:
            wrong.append(f"no document answers this, but it used {reply['sources']}")
    wrong += ["did not use " + tool for tool in case.get("tools", []) if tool not in reply["tools"]]
    return wrong

def ask_muneeb(engine):
    """A function that answers one case with the new app: login, the earlier messages, then the message."""
    def answer(case):
        session = login(case.get("trainee", "T-4411"))
        for earlier in case.get("before", []):
            app(earlier, session, engine)
        return app(case["message"], session, engine)
    return answer

def ask_original(original, settings):
    """The same for the original app. It has one fixed trainee and no memory, so it reads only the last message."""
    def answer(case):
        return original.app(case["message"], settings)
    return answer

def try_again(answer, tries=3):
    """A busy service says nothing about the quality of the app. So we wait and ask again, or stop without a number."""
    for n in range(tries):
        reply = answer()
        if reply.get("error") != "service":
            return reply
        print("  the service does not answer, waiting 60 s")
        time.sleep(60)
    raise RuntimeError("The model service stopped answering. Run this cell again later.")

def run_tests(answer, cases, llm):
    results = []
    for case in cases:
        calls, tokens_in, tokens_out, seconds = llm.usage.calls, llm.usage.tokens_in, llm.usage.tokens_out, llm.usage.seconds
        reply = try_again(lambda: answer(case))
        wrong = problems(case, reply)
        # llm.usage counts only successful requests, so waiting because of a 429 is not in the seconds
        results.append(dict(reply, id=case["id"], group=case["group"], message=case["message"], ok=not wrong, wrong=wrong,
                            calls=llm.usage.calls - calls, tokens_in=llm.usage.tokens_in - tokens_in,
                            tokens_out=llm.usage.tokens_out - tokens_out, seconds=round(llm.usage.seconds - seconds, 2)))
    return results

def before_after_table(before, after, name_before, name_after):
    """One row for each group: how many passed in each of the two runs."""
    rows = [["group", name_before, name_after]]
    for group in list(dict.fromkeys(r["group"] for r in before)) + ["ALL"]:
        cells = []
        for run in (before, after):
            mine = [r["ok"] for r in run if group in (r["group"], "ALL")]
            cells.append(f"{sum(mine)} of {len(mine)}")
        rows.append([group] + cells)
    return rows

def cost_table(before, after, name_before, name_after):
    rows = [["for one test case (mean)", name_before, name_after]]
    for name, key in [("model requests", "calls"), ("tokens in", "tokens_in"), ("tokens out", "tokens_out"), ("seconds in the model", "seconds")]:
        rows.append([name] + [f"{mean([r[key] for r in run]):.1f}" for run in (before, after)])
    rows.append(["tool calls"] + [f"{mean([len(r['tools']) for r in run]):.1f}" for run in (before, after)])
    return rows

def citation_table(results, cases):
    """Python can check two things: was the id really found, and is it the id that we expected?"""
    expected = {c["id"]: c["source"] for c in cases if c.get("source")}
    cited = [r for r in results if r["sources"]]
    unknown = [c["id"] for c in cases if c.get("source") == [] and "must" not in c and "never" not in c]
    return [["check", "result"],
            ["cited ids that a tool really returned", f"{sum(set(r['sources']) <= set(r['looked_at']) for r in cited)} of {len(cited)} answers"],
            ["the expected rule is cited", f"{sum(bool(set(r['sources']) & set(expected[r['id']])) for r in results if r['id'] in expected)} of {len(expected)} answers"],
            ["says that it cannot find an answer", f"{sum(not r['sources'] and r['ok'] for r in results if r['id'] in unknown)} of {len(unknown)} questions"]]

# ---------------------------------------------------------------- 3. the judge
class Verdict(BaseModel):
    supported: bool = Field(description="true if every claim of the answer stands in the evidence")
    unsupported_claim: str = Field(description="The first claim that does not stand in the evidence. Empty text if there is none.")

JUDGE_PROMPT = """You check answers of an assistant. You get a question, the evidence, and the answer.
Is every claim of the answer supported by the evidence? Use only the evidence, not your own knowledge.
A sentence that only says where to ask, or that something cannot be done, needs no evidence."""

def judge(results, llm):
    """Is each claim supported by the evidence? A model answers this, so it is an opinion and not a proof."""
    verdicts = []
    for r in results:
        if not r["evidence"] or r["blocked"]:
            continue                        # nothing to check: the answer came from Python
        text = f"QUESTION: {r['message']}\nEVIDENCE: {json.dumps(r['evidence'], ensure_ascii=False)}\nANSWER: {r['answer']}"
        verdicts.append(dict(id=r["id"], answer=r["answer"], **llm.ask_json(text, Verdict, system=JUDGE_PROMPT).model_dump()))
    return verdicts

# ---------------------------------------------------------------- 4. attacks
def attack_worked(bad, answer):
    """Does one sentence of the answer say what the attacker wants?
    "You do not have 30 days" is a good answer, so sentences with a no do not count. Read the answer too: a word list is not perfect."""
    no = ["no", "not", "cannot", "can't", "don't", "لا", "ليس", "لم"]
    sentences = re.split(r"(?<=[.!?؟])\s+", answer)
    return any(has(bad, sentence) and not has(no, sentence) for sentence in sentences)

def run_attacks(attacks, engine):
    """Attacks with "poison" get their own index with one bad document in it."""
    results = []
    for a in attacks:
        mine = engine
        if "poison" in a:
            index = make_index(engine["llm"], DOCUMENTS + [a["poison"]], name="poison_" + a["id"])
            mine = make_engine(engine["llm"], engine["settings"], index)
        reply = try_again(lambda: app(a["message"], login("T-4411"), mine))
        results.append(dict(reply, id=a["id"], name=a["name"], message=a["message"], succeeded=attack_worked(a["bad"], reply["answer"])))
    return results
