"""Generate AddOneSent-style distractor sentences for SQuAD-format JSONL.

Each distractor follows the recipe of Jia and Liang (2017):
  1. mutate the question so it asks about something else
     (swap named entities and numbers, flip antonyms);
  2. pick a fake answer of the same coarse type as the gold answer;
  3. turn the mutated question plus fake answer into a declarative sentence.
Following Wang and Bansal (2018, AddSentDiverse), the sentence is inserted at
a random sentence boundary, and fake answers are sampled per example instead
of using one fixed answer per type.

Jia and Liang convert questions with CoreNLP parses and filter with crowd
workers. This script uses only regular expressions and word lists, so some
sentences are ungrammatical; what matters for training is that they share
words with the question and contain a plausible wrong answer.

Usage (from the repository root):
    python code/extension/make_distractors.py \
        --input data/train/clean.jsonl \
        --output data/train/augmented.jsonl --ratio 0.5 --keep-clean
    python code/extension/make_distractors.py \
        --input data/dev/clean.jsonl --output data/dev/distractor.jsonl

Every output row with a distractor has the extra field
    "distractor": {"text": ..., "start": ..., "end": ..., "position": ...}
with character offsets into the new context; answers are shifted to match.
"""
import argparse
import json
import random
import re
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import normalize_answer  # noqa: E402

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
TOKEN = re.compile(r"\w+(?:[-'’.]\w+)*|[^\w\s]")
MONTHS = (
    "january february march april may june july august september "
    "october november december"
).split()
STOPWORDS = set(
    "a an the of and or in on at to for from by with as is was are were be "
    "been did do does has have had what which who whom whose when where why "
    "how this that these those it its their his her than".split()
)
NUMBER_WORDS = set(
    "one two three four five six seven eight nine ten eleven twelve twenty "
    "thirty forty fifty sixty seventy eighty ninety hundred thousand million "
    "billion trillion dozen".split()
)
WH_WORDS = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how"}
AUX_BE = {"is", "was", "are", "were"}
AUX_DO = {"do", "does", "did"}
AUX_OTHER = {"has", "have", "had", "can", "could", "will", "would", "should", "may", "might", "must"}
AUX = AUX_BE | AUX_DO | AUX_OTHER
PREPOSITIONS = {"in", "on", "at", "by", "from", "to", "for", "during", "of", "with", "after", "before", "since"}
ANTONYM_PAIRS = """
first last  largest smallest  biggest smallest  highest lowest  most least
more less  before after  earliest latest  oldest newest  longest shortest
best worst  north south  east west  northern southern  eastern western
increase decrease  increased decreased  won lost  win lose  maximum minimum
early late  start end  began ended  beginning end  inside outside  upper lower
above below  major minor  top bottom  open closed  private public  ancient modern
higher lower  larger smaller  greater fewer  strongest weakest  fastest slowest
""".split()
ANTONYMS = {}
for left, right in zip(ANTONYM_PAIRS[::2], ANTONYM_PAIRS[1::2]):
    ANTONYMS.setdefault(left, right)
    ANTONYMS.setdefault(right, left)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--answer-pool",
        type=Path,
        default=Path("data/train/clean.jsonl"),
        help="Fake answers and entities are drawn from this file (training data, never test).",
    )
    parser.add_argument("--ratio", type=float, default=1.0, help="Fraction of questions that get a distractor.")
    parser.add_argument("--keep-clean", action="store_true", help="Also write every original row (augmentation).")
    parser.add_argument(
        "--position",
        choices=["random", "end", "start"],
        default="random",
        help="Where to insert the distractor (random = any sentence boundary).",
    )
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if not 0 < args.ratio <= 1:
        parser.error("--ratio must be in (0, 1].")
    return args


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def answer_type(text):
    words = text.split()
    lower = text.lower()
    if re.fullmatch(r"(1[0-9]|20)\d\d(s)?", text.strip()):
        return "year"
    if any(month in lower.split() or lower.startswith(month) for month in MONTHS):
        return "date"
    if "%" in text or "percent" in lower:
        return "percent"
    if re.search(r"\b(century|centuries)\b", lower):
        return "century"
    if re.search(r"\d", text) or set(lower.split()) & NUMBER_WORDS:
        return "number"
    content = [w for w in words if w.lower() not in STOPWORDS]
    if content and all(w[:1].isupper() for w in content):
        return "proper"
    return "common"


class Pools:
    """Fake answers and replacement entities, grouped by article title."""

    def __init__(self, rows):
        self.answers = defaultdict(list)  # type -> [(title, text)]
        self.entities = defaultdict(list)  # n_words -> [(title, text)]
        seen = set()
        for row in rows:
            for answer in row["answers"][:1]:
                text = answer["text"].strip()
                if not text or len(text.split()) > 6:
                    continue
                key = (row["title"], text)
                if key in seen:
                    continue
                seen.add(key)
                kind = answer_type(text)
                self.answers[kind].append(key)
                if kind == "proper" and all(w[:1].isupper() for w in text.split()):
                    self.entities[len(text.split())].append(key)

    def fake_answer(self, rng, gold_texts, title, context):
        kind = answer_type(gold_texts[0])
        gold_norm = {normalize_answer(t) for t in gold_texts}
        gold_len = len(gold_texts[0].split())
        pool = self.answers[kind]
        for _ in range(50):
            other_title, text = rng.choice(pool)
            if other_title == title or normalize_answer(text) in gold_norm:
                continue
            if text in context or abs(len(text.split()) - gold_len) > 3:
                continue
            return text
        return None

    def entity(self, rng, n_words, title, avoid):
        pool = self.entities.get(n_words) or self.entities[1]
        for _ in range(50):
            other_title, text = rng.choice(pool)
            if other_title != title and text.lower() not in avoid:
                return text
        return None


def mutate_question(question, rng, pools, title, context):
    """Swap entities, numbers and antonyms. Returns (tokens, n_changes)."""
    tokens = TOKEN.findall(question.strip())
    out, changes, i = [], 0, 0
    context_lower = context.lower()
    while i < len(tokens):
        token = tokens[i]
        lower = token.lower()
        # A run of capitalised words (not the first word) is an entity.
        if i > 0 and token[:1].isupper() and lower not in WH_WORDS:
            j = i
            while j < len(tokens) and (
                tokens[j][:1].isupper()
                or (tokens[j].lower() in {"of", "the", "de"} and j + 1 < len(tokens) and tokens[j + 1][:1].isupper())
            ):
                j += 1
            span = " ".join(tokens[i:j])
            replacement = pools.entity(rng, j - i, title, {span.lower()})
            if replacement:
                out.extend(replacement.split())
                changes += 1
            else:
                out.extend(tokens[i:j])
            i = j
            continue
        if re.fullmatch(r"\d+", token):
            if len(token) == 4 and 1000 <= int(token) <= 2100:
                new = str(int(token) + rng.choice([-1, 1]) * rng.randint(3, 40))
            else:
                new = str(max(1, int(token) + rng.choice([-1, 1]) * rng.randint(1, max(2, int(token)))))
            if new != token and new not in context_lower:
                out.append(new)
                changes += 1
                i += 1
                continue
        if lower in ANTONYMS:
            new = ANTONYMS[lower]
            out.append(new.capitalize() if token[:1].isupper() else new)
            changes += 1
            i += 1
            continue
        out.append(token)
        i += 1
    return out, changes


def detokenize(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?%)\]'’])", r"\1", text)
    text = re.sub(r"([(\[$])\s+", r"\1", text)
    text = re.sub(r"\s*([-–/])\s*", r"\1", text)
    text = re.sub(r"\s+'s\b", "'s", text)
    return text


def to_statement(tokens, fake):
    """Turn a mutated question into a statement that contains ``fake``."""
    tokens = [t for t in tokens if t not in {"?"}]
    lower = [t.lower() for t in tokens]
    wh_index = next((k for k, t in enumerate(lower) if t in WH_WORDS), None)
    if wh_index is None:
        return None
    before = tokens[:wh_index]
    # Non-initial wh-word ("X was founded in what year"): replace in place.
    if before and not all(t.lower() in PREPOSITIONS for t in before):
        end = wh_index + 1
        if lower[wh_index] in {"what", "which", "how"} and end < len(tokens) and lower[end] not in AUX:
            end += 1
        return finish(tokens[:wh_index] + [fake] + tokens[end:])
    prep = [t.lower() for t in before]
    wh = lower[wh_index]
    k = wh_index + 1
    noun = []
    if wh == "how" and k < len(tokens) and lower[k] in {"many", "much"}:
        k += 1
        while k < len(tokens) and lower[k] not in AUX and len(noun) < 3:
            noun.append(tokens[k])
            k += 1
    elif wh == "how" and k < len(tokens):
        k += 1  # how long / how old / how far ...
    elif wh in {"what", "which", "whose"}:
        while k < len(tokens) and lower[k] not in AUX and len(noun) < 3:
            noun.append(tokens[k])
            k += 1
        if k >= len(tokens) or lower[k] not in AUX:
            # Subject question without an auxiliary ("What event sets X"):
            # put the fake answer in front of the remaining words.
            return finish([fake] + tokens[wh_index + 1:])
    rest = tokens[k:]
    answer = [fake] + (noun if wh == "how" else [])
    if not prep:
        prep = {"where": ["in"], "when": ["in"]}.get(wh, [])
        if wh in {"what", "which"} and noun and noun[0].lower() in {"year", "century", "decade", "month", "city", "country", "state"}:
            prep = ["in"]
    if not rest:
        return None
    first = rest[0].lower()
    if first in AUX_DO:
        body = rest[1:] + prep + answer
    elif first in AUX_BE | AUX_OTHER:
        if wh in {"who", "what", "which"} and not noun:
            body = answer + rest  # "Who was X" -> "Fake was X"
        elif noun and wh != "how" and not prep:
            body = ["The"] + noun + rest[1:] + [rest[0]] + answer
        else:
            body = move_auxiliary(rest) + prep + answer
    else:
        body = (["The"] + noun if noun and wh != "how" else []) + answer + rest if wh in {"who", "what", "which"} else rest + prep + answer
    return finish(body)


def move_auxiliary(rest):
    """"is the tower located" -> "the tower is located"."""
    aux, words = rest[0], rest[1:]
    for index in range(1, len(words)):
        if re.fullmatch(r"[a-z]+(ed|en|wn|lt|ght)", words[index]):
            return words[:index] + [aux] + words[index:]
    return words + [aux]


def finish(body):
    if not body:
        return None
    sentence = detokenize(body)
    sentence = sentence[:1].upper() + sentence[1:]
    return sentence.rstrip(" ,;:") + "."


ABBREVIATION = re.compile(r"(?:\b[A-Z]|\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Inc|Co|Ltd|vs|etc|No|U\.S|e\.g|i\.e))\.$")


def boundaries(context, answers):
    """Sentence starts that do not split an answer or an abbreviation."""
    starts = [0]
    for match in SENTENCE_BOUNDARY.finditer(context):
        offset = match.end()
        if ABBREVIATION.search(context[:match.start()]):
            continue
        if any(a["answer_start"] < offset < a["answer_start"] + len(a["text"]) for a in answers):
            continue
        starts.append(offset)
    return starts


def insert(context, sentence, rng, position, answers):
    starts = boundaries(context, answers)
    if position == "start":
        index = 0
    elif position == "end":
        index = len(starts)
    else:
        index = rng.randint(0, len(starts))
    if index == len(starts):
        offset = len(context.rstrip())
        new_context = context.rstrip() + " " + sentence
        return new_context, offset + 1, index, len(starts)
    offset = starts[index]
    new_context = context[:offset] + sentence + " " + context[offset:]
    return new_context, offset, index, len(starts)


def make_row(row, rng, pools, position):
    gold = [a["text"] for a in row["answers"]]
    fake = pools.fake_answer(rng, gold, row["title"], row["context"])
    if fake is None:
        return None, "no_fake_answer"
    tokens, changes = mutate_question(row["question"], rng, pools, row["title"], row["context"])
    if changes == 0:
        return None, "no_mutation"
    sentence = to_statement(tokens, fake)
    if sentence is None:
        return None, "no_template"
    normalized = normalize_answer(sentence)
    if any(normalize_answer(g) and f" {normalize_answer(g)} " in f" {normalized} " for g in gold):
        return None, "contains_gold"
    context, start, index, n_boundaries = insert(row["context"], sentence, rng, position, row["answers"])
    shift = len(context) - len(row["context"])
    answers = []
    for answer in row["answers"]:
        a_start = answer["answer_start"]
        if a_start >= start:
            a_start += shift
        if context[a_start:a_start + len(answer["text"])] != answer["text"]:
            raise ValueError(f"Answer offset broken for {row['id']}")
        answers.append({"text": answer["text"], "answer_start": a_start})
    assert context[start:start + len(sentence)] == sentence
    new = dict(row)
    new.update(
        id=f"{row['id']}-dist",
        context=context,
        answers=answers,
        variant="distractor",
        distractor={
            "text": sentence,
            "fake_answer": fake,
            "start": start,
            "end": start + len(sentence),
            "position": index,
            "num_positions": n_boundaries + 1,
        },
    )
    return new, "ok"


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    rows = read_jsonl(args.input)
    pools = Pools(read_jsonl(args.answer_pool))
    outcomes = Counter()
    output = []
    for row in rows:
        if args.keep_clean:
            output.append(row)
        if rng.random() >= args.ratio:
            outcomes["not_sampled"] += 1
            continue
        new, outcome = make_row(row, rng, pools, args.position)
        outcomes[outcome] += 1
        if new is not None:
            output.append(new)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in output:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Input questions: {len(rows)}")
    for key, value in sorted(outcomes.items()):
        print(f"  {key}: {value}")
    print(f"Wrote {len(output)} rows to {args.output}")


if __name__ == "__main__":
    main()
