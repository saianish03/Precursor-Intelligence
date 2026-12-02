"""G2: Agent 2's query expansion (configs/agents_query_expansion.yaml): everyday words get CMS's words appended, the
search finds the passage it missed, and the gathered passages and the fallback both use it."""

from __future__ import annotations

import pytest
from corpus_fakes import NEWEST, ROWS, lookup_frame

from precursorintelligence.agents.corpus import (
    Corpus,
    corpus_version,
    passages_from_lookup,
    serialize_passages,
)
from precursorintelligence.agents.evidence_retriever import fallback_answer, search_passages
from precursorintelligence.agents.query_expansion import (
    ExpansionTerm,
    QueryExpansion,
    expand_query,
    expansion_digest,
    load_query_expansion,
)
from precursorintelligence.agents.retrieval import MAX_QUERY_CHARS, search

# Two real egress tags, so "inside" and "building" occur in the corpus as they do in the real one (643 current
# wordings); the small fixture alone holds too few words for these questions' coverage.
EGRESS = "Egress Deficiencies"
ROWS_PLUS = [
    *ROWS,
    (
        "K",
        "0043",
        EGRESS,
        "Rooms that can be unlocked from inside without a key.",
        "2021-01",
        NEWEST,
    ),
    (
        "K",
        "0033",
        "Construction Deficiencies",
        "Protected exits that allow the resident to escape the building.",
        "2021-01",
        NEWEST,
    ),
]

# Golden-set questions in everyday wording (evals/evidence_retriever/golden.yaml er-001, er-002, er-005, er-009) and
# the tags that answer them. The raw question finds none of them; the expanded one does.
PLAIN = [
    ("Is there a rule about residents falling?", {"F0689"}),
    ("Do nursing homes have to stop bedsores from forming?", {"F0686"}),
    ("Is there anything about stopping germs from spreading inside the building?", {"F0880"}),
    ("Is there a rule about giving residents the wrong pills?", {"F0760", "F0759"}),
]


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    ps = passages_from_lookup(lookup_frame(ROWS_PLUS))
    return Corpus(version=corpus_version(serialize_passages(ps)), passages=tuple(ps))


def test_the_repo_map_loads():
    qe = load_query_expansion()
    assert qe.terms
    assert all(t.add.strip() for t in qe.terms)


@pytest.mark.parametrize(("question", "tags"), PLAIN)
def test_a_plain_question_gathers_its_tag(corpus, question, tags):
    # the raw question misses its tag: what the expansion fixes
    assert not {h.passage.tag for h in search(corpus, question).hits} & tags
    found = search_passages(corpus, question, None)
    assert {p.tag for p in found.passages} & tags


@pytest.mark.parametrize(("question", "tags"), PLAIN)
def test_the_fallback_uses_the_expansion_too(corpus, question, tags):
    es = fallback_answer(question, corpus)
    assert not es.abstained
    assert {q.evidence_id.split(":")[2] for q in es.quotes} & tags


def test_an_off_topic_question_still_abstains(corpus):
    assert search_passages(corpus, "What is the capital of France?", None).abstained


QE = QueryExpansion(
    version=1,
    terms=[
        ExpansionTerm(when=["bedsore", "bedsores"], add="pressure ulcer"),
        ExpansionTerm(when=["wrong pills"], add="medication errors"),
        ExpansionTerm(when=["pills"], add="medication"),
        ExpansionTerm(when=["sores"], add="pressure ulcer"),
    ],
)


def test_the_words_are_appended_and_the_question_kept():
    q = expand_query("Bedsores and the WRONG  pills?", QE)
    assert q.text == "Bedsores and the WRONG  pills? pressure ulcer medication errors medication"
    assert q.covered == {"bedsore", "wrong", "pill"}


def test_the_same_words_are_added_once():
    assert expand_query("bedsores, sores", QE).text == "bedsores, sores pressure ulcer"


def test_phrases_match_whole_words_only():
    assert expand_query("pillsbury bedsorely", QE).text == "pillsbury bedsorely"
    assert expand_query("no match here", QE).covered == frozenset()


def test_additions_never_take_the_query_past_the_limit():
    long = "x" * (MAX_QUERY_CHARS - 10) + " bedsores"
    q = expand_query(long, QE)
    assert q.text == long and q.covered == frozenset()


def test_the_raw_question_is_kept_when_nothing_matches():
    assert expand_query("infection control program").text == "infection control program"


def test_the_map_digest_changes_with_the_map():
    # part of the answer cache key (D1): two maps, the same question, two digests
    repo = load_query_expansion()
    assert expansion_digest() == expansion_digest(repo) == expansion_digest(load_query_expansion())
    one = QueryExpansion(version=1, terms=[ExpansionTerm(when=["bedsores"], add="pressure ulcer")])
    two = QueryExpansion(version=1, terms=[ExpansionTerm(when=["bedsores"], add="pressure ulcers")])
    assert expansion_digest(one) != expansion_digest(two) != expansion_digest(repo)
    assert expand_query("bedsores?", one).text != expand_query("bedsores?", two).text
