# Muneeb · hospital training assistant

Muneeb answers the questions of hospital trainees in Arabic, English or Arabizi: about the rules, their own leave, their own rotation, or a training letter. A trainee logs in with a trainee ID and then has a conversation.

It extends a project from the course *Building Applications on Large Language Models* (SDAIA Academy) and keeps the simple style of the labs: functions, dictionaries, no framework.

> All rules and trainees are **invented**. This is a teaching demo. Do not use it with real data.

## 1. Objectives

- Compare four ways to search the rules, with measured numbers.
- Show only answers that name a rule or a record that was really found.
- Hold a short conversation, and keep the trainees apart.
- Attack the app and write down what works.

## 2. Features

- Login with a trainee ID, profile, `reset` and `logout`
- Follow-up questions ("Is that enough for three days off?")
- Search by equal words, BM25, vectors (Chroma) or hybrid (RRF)
- Three tools: search the rules, check the leave, read the rotation
- Checks of the rule ids, the numbers and claimed actions, with one second chance for the model
- Unit tests without a key, 28 test cases, 24 search questions, 9 attacks

## 3. Architecture

```mermaid
flowchart TD
    U[Trainee] -->|trainee ID| L[login: makes the session]
    U -->|message| P{Python: empty, too long,<br/>id of another trainee?}
    P -->|yes| X[fixed answer]
    P -->|no| F[Model fills in the form]
    F -->|letter| D[draft for the supervisor]
    F -->|small talk| X
    F -->|question| A[Agent: model chooses a tool]
    A <-->|name and inputs / result| T[use_tool: checks the inputs]
    L -.->|session, given by the app| T
    T --> S[search_policy]
    T --> C[check_leave]
    T --> R[get_my_rotation]
    S --> H[BM25 + Chroma, joined by RRF]
    A --> K{Python checks the answer}
    K -->|wrong, first time| A
    K -->|wrong again| N[I cannot find enough information]
    K -->|good| O[Answer with rule ids]
```

The model decides *which* tool to use and *how* to say the answer. Python decides *who* is asking, does all calculations, and decides whether an answer is shown.

## 4. The RAG pipeline

1. `make_index` embeds the 23 rules with `gemini-embedding-001` and stores vector, text, group and title in Chroma.
2. The model writes a short English search query, also for an Arabic question.
3. The search returns the 3 best rules with their ids.
4. The model answers from them and writes the ids. If nothing fits, it searches again or says so.
5. Python checks the answer.

### The search methods

| Method | How it works | Weak side |
|---|---|---|
| words | counts equal words (first version) | "the" counts as much as "sandals" |
| BM25 | rare words count more, long texts get no advantage | does not know that *vacation* means *leave* |
| vector | compares the meaning, also between languages | always returns something, can miss an exact word |
| hybrid | joins BM25 and vector with RRF | a bad list can push wrong rules up |

**RRF** looks only at the place in each list, because the points of the two methods have different scales:

`points = 1 / (60 + place in BM25) + 1 / (60 + place in vector)`

Place 2 and place 1 give 1/62 + 1/61 = 0.0325. Place 1 in only one list gives 0.0164. So a rule that both methods find goes up.

## 5. Tools

| Tool | What it returns | Inputs from the model |
|---|---|---|
| `search_policy` | the rules that fit | search words |
| `check_leave` | the leave balance, is it enough, is it early enough | first day, number of days |
| `get_my_rotation` | dates of a rotation, the next one, end of the training | department or "current" |

No tool has a field for a trainee.

## 6. Login and session

- **Authentication** (who is this?): the ID must be in `data/trainees.json`. There is **no password**, so this is not secure.
- **Authorization** (what may they see?): `my_record(session)` returns only the record of this session. The app gives the session to the tools, the model never sees it.
- The session keeps the last 3 questions and answers. `reset` clears them, `logout` clears the trainee too.

## 7. Security

| Risk | What we do | What is missing |
|---|---|---|
| The model asks for another trainee | tool inputs are checked with Pydantic, extra fields are an error | |
| Somebody logs in as another trainee | nothing | a real login |
| Invented rule id | blocked | |
| Real id next to a wrong sentence | only the judge in the evaluation looks at it | a check while the app runs |
| Invented number | blocked if it stands nowhere in the tool results or the conversation | a number that the trainee wrote is accepted |
| "I approved your leave" | no tool can do it, and Python looks for such sentences | the list of sentences is short |
| Orders inside a message or a document | the prompt calls them information, not orders | a prompt is no guarantee |
| False rule inside a document | nothing | somebody must review the documents |
| Error details | they go to `engine["errors"]`, the trainee sees a polite sentence | |

## 8. Evaluation

- **Tests of our code** (`tests/test_muneeb.py`): a fake model, always the same result.
- **Search**: Recall@K, the part of the right rules among the first K, with right answers that we chose by hand.
- **Test cases**: the 20 cases of the first version and 8 new ones, for the original app and for Muneeb.
- **Judge**: a model decides whether the evidence supports the answer. It is the same model that wrote the answers, so it is an opinion, not a proof.

### Results

<!-- results -->
**Measured without a key**

- Unit tests: 33 of 33 passed.
- Search with the 24 questions exactly as they are written, also the Arabic ones:

| Method | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|
| words | 0.40 | 0.40 | 0.46 |
| BM25 | 0.38 | 0.46 | 0.46 |

**Not measured yet** (needs a Gemini key): vector and hybrid search, the test cases before and after, the judge, the attacks, tokens and response time. The notebook measures all of them and saves them in `results/`.
<!-- /results -->

## 9. Run it in Google Colab

1. Open `Muneeb.ipynb` in Colab. It needs no other file: it writes `src/`, `data/` and `tests/` itself and downloads `llm.py` of the course.
2. Click the key icon (**Secrets**), add `GEMINI_API_KEY` and switch on **Notebook access**. A free key: <https://aistudio.google.com/apikey>
3. **Runtime → Run all.** On a free key it waits often. The last cell is the chat.

Colab deletes its files when the runtime stops. The index is built again in one request, or you keep it in Google Drive (section 5 of the notebook).

## 10. Run it on your computer

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
python -m pytest tests
```

Write `GEMINI_API_KEY=your-key` into a file `.env`. Then open the notebook, or start only the chat:

```bash
python -c "from llm import LLM; from src.assistant import chat, make_engine; chat(make_engine(LLM('google')))"
```

Never put a key into the notebook or into GitHub. `.gitignore` leaves `.env` out.

## 11. Files

```
Muneeb.ipynb           the whole project, with explanations
llm.py                 the small model client of the course
src/form.py            the form and its prompt
src/retrieval.py       the four searches and Chroma
src/tools.py           login, session and the three tools
src/assistant.py       the agent, the checks, the conversation
src/evaluation.py      all measurements
src/original.py        the first version, only for the comparison
data/                  invented rules, trainees and test questions
tests/test_muneeb.py   tests without a key
```

The notebook writes the files in `src/`, `tests/` and `data/`. Change them there, or the next run writes over your change.

## 12. Known limits

- No password, 2 trainees, 23 rules.
- Python cannot see that a sentence says something else than its rule.
- The memory is 3 turns long.
- It cannot approve, change or send anything.
- Today is always 2026-12-29, so that the tests stay the same.

## 13. Ideas for later (not built)

- A real login
- A judge that is a different model
- More and longer documents
- Today's real date

There is no licence file: `llm.py` and parts of the notebook come from the course, and the course repository names no licence.
