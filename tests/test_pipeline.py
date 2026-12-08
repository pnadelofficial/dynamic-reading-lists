"""
Tests for the riskiest paths: parsing model output, retrying the model
server, tokenising, and turning annotations into pages and DB rows.

No model server or stanza model is needed; both are faked.
Run with:  python -m unittest discover tests
"""

import contextlib
import io
import re
import sqlite3
import tempfile
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import requests
from jinja2 import Environment, FileSystemLoader, select_autoescape

from sanjaya.cli import DEFAULT_TEMPLATES_DIR
from sanjaya.llm import annotations, validator
from sanjaya.llm.annotations import (
    Annotation, ModelUnavailableError, SentenceAnnotator, WordAnnotator, call_model_with_retry,
)
from sanjaya.site.db import AnnotationDB
from sanjaya.site.generator import Generator


def quiet(fn, *args, **kwargs):
    """Run fn with its diagnostic prints swallowed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


# ---------------------------------------------------------------- validator

class ValidatorTest(unittest.TestCase):
    def test_extract_ignores_brackets_inside_strings_and_preamble(self):
        content = 'Sure [see note]: {"comment": "a [sic] reading", "comment_type": "1"} done'
        self.assertEqual(
            validator.extract_json_from_annotation(content),
            '{"comment": "a [sic] reading", "comment_type": "1"}',
        )
        arr = validator.extract_json_from_annotation(
            'Note [x] -> [{"comment": "[lacuna]"}]', regex_pattern=r"\[.*\]")
        self.assertEqual(arr, '[{"comment": "[lacuna]"}]')

    def test_validate_repairs_common_model_slips(self):
        for raw in ('{"gloss": "sing",}', "{'gloss': 'sing'}", '{"gloss": "sing"'):
            self.assertEqual(quiet(validator.validate_annotation, raw), {"gloss": "sing"}, raw)

    def test_validate_rejects_unusable_input(self):
        for raw in (None, "not json at all", "{}", "[]"):
            self.assertIs(quiet(validator.validate_annotation, raw), False, raw)


# ------------------------------------------------------------ model retries

class FakeResponse:
    def __init__(self, status=200, body=None, text=None):
        self.status_code, self._body, self._text = status, body, text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)

    def json(self):
        if self._text is not None:
            raise requests.exceptions.JSONDecodeError("bad", self._text, 0)
        return self._body


def reply(content='{"gloss": "sing"}'):
    return FakeResponse(body={"choices": [{"message": {"content": content}}]})


class RetryTest(unittest.TestCase):
    def run_with(self, *responses):
        """Call the model with requests.post replaying responses (last one repeats)."""
        calls = []

        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append(timeout)
            r = responses[min(len(calls), len(responses)) - 1]
            if isinstance(r, Exception):
                raise r
            return r

        with mock.patch.object(annotations.requests, "post", fake_post), \
             mock.patch.object(annotations.time, "sleep") as sleep:
            try:
                out = quiet(call_model_with_retry, "http://x", [], ["gloss"], max_retries=5)
            except ModelUnavailableError as e:
                out = e
        return out, calls, [c.args[0] for c in sleep.call_args_list]

    def test_server_down_raises_with_backoff_instead_of_returning_none(self):
        out, calls, sleeps = self.run_with(requests.ConnectionError("down"))
        self.assertIsInstance(out, ModelUnavailableError)
        self.assertEqual(len(calls), 5)
        self.assertEqual(sleeps, [5, 10, 20, 40])
        self.assertTrue(all(t == annotations.REQUEST_TIMEOUT for t in calls))

    def test_recovers_after_transient_server_errors(self):
        out, calls, _ = self.run_with(
            requests.ConnectionError("x"), FakeResponse(503, {}),
            FakeResponse(200, text="<html>502</html>"), reply())
        self.assertEqual(out, {"gloss": "sing"})
        self.assertEqual(len(calls), 4)

    def test_request_specific_4xx_skips_without_retrying(self):
        out, calls, _ = self.run_with(FakeResponse(400, {"error": "prompt too long"}))
        self.assertIsNone(out)
        self.assertEqual(len(calls), 1)

    def test_bad_output_retries_without_sleeping_then_returns_none(self):
        out, calls, sleeps = self.run_with(FakeResponse(200, {"choices": []}))
        self.assertIsNone(out)
        self.assertEqual((len(calls), sleeps), (5, []))

    def test_missing_required_key_is_retried(self):
        out, calls, _ = self.run_with(reply('{"lemma": "x"}'), reply())
        self.assertEqual(out, {"gloss": "sing"})
        self.assertEqual(len(calls), 2)


# ---------------------------------------------------------------- tokenizer

class TokenizeTest(unittest.TestCase):
    def test_greek_elision_and_decomposed_accents(self):
        text = unicodedata.normalize("NFD", "οὐδ’ ἄρα· τὸν δ᾽ ἠμείβετ’ ἔπειτα.")
        self.assertEqual(
            WordAnnotator.tokenize(None, text),
            ["οὐδ’", "ἄρα", "·", "τὸν", "δ᾽", "ἠμείβετ’", "ἔπειτα", "."],
        )

    def test_latin_punctuation_split_off(self):
        self.assertEqual(
            WordAnnotator.tokenize(None, "Gallia est omnis divisa; partes tres."),
            ["Gallia", "est", "omnis", "divisa", ";", "partes", "tres", "."],
        )


# ------------------------------------------------------ NLPGlossAnnotator

class NLPGlossTest(unittest.TestCase):
    def test_multiword_tokens_display_as_written_and_failures_are_kept(self):
        from sanjaya.llm import nlp_pipeline_annotators as nlp
        from sanjaya.utils import load_object

        def word(text, lemma, upos, feats=None):
            return SimpleNamespace(id=1, text=text, lemma=lemma, upos=upos, feats=feats,
                                   xpos="X", head=3, deprel="det", deps=None, misc=None)

        def token(text, ids, words):
            return SimpleNamespace(text=text, id=ids, words=words)

        doc = SimpleNamespace(tokens=[
            token("Le", [1], [word("Le", "il", "DET")]),
            token(",", [2], [word(",", ",", "PUNCT")]),
            token("al", [3, 4], [word("a", "a", "ADP"), word("il", "il", "DET", "Gender=Masc")]),
        ])

        def fake_retry(base_url, messages, required_keys, **kwargs):
            w = re.search(r'Word to gloss: "(.*)"', messages[1]["content"]).group(1)
            return None if w == "," else {"gloss": f"<{w}>"}

        annotator = nlp.NLPGlossAnnotator.__new__(nlp.NLPGlossAnnotator)
        annotator.__dict__.update(
            base_url="x", language="Italian", author="A", work="W", model="m", api_key=None,
            max_retries=1, prompt=load_object("sanjaya.llm.prompts.gloss_prompt_no_pos"),
            nlp_pipeline=SimpleNamespace(analyze_str=lambda s: doc),
        )
        with mock.patch.object(nlp, "call_model_with_retry", fake_retry):
            out = quiet(annotator.annotate, "Le, al")

        self.assertEqual([t.text for t in out], ["Le", ",", "al"])
        self.assertIsNone(out[1].annotation)
        self.assertEqual(out[2].annotation["lemma"], "a+il")
        self.assertEqual(out[2].annotation["part_of_speech"], "ADP+DET")
        self.assertEqual(set(out[0].annotation),
                         {"lemma", "part_of_speech", "morphology", "gloss", "label"})


# ---------------------------------------- annotations -> HTML, vocab, DB

class FakeGloss(WordAnnotator):
    role = "gloss"
    failing = {"nocquer"}

    def annotate(self, sentence):
        out = []
        for tok in self.tokenize(sentence):
            if tok in self.failing:
                out.append(Annotation(tok, None))                       # model failure
            elif tok == ";":
                out.append(Annotation(tok, {"gloss": "", "label": ""}))  # empty gloss
            else:
                out.append(Annotation(tok, {"label": f"g-{tok}"}))
        return out


class FakeTranslation(SentenceAnnotator):
    role = "translation"

    def annotate(self, sentence, speaker=None):
        if "Francia" in sentence:
            return None
        return Annotation(sentence, {"summary": f"T:{sentence}"})


class FakeComment(SentenceAnnotator):
    role = "comment"
    optional = True

    def annotate(self, sentence, speaker=None):
        return None


def make_generator(annotator_list):
    """A Generator wired to the bundled templates, skipping TEI chunking."""
    gen = Generator.__new__(Generator)
    gen.annotator_list = annotator_list
    gen.word_annotators = [a for a in annotator_list if isinstance(a, WordAnnotator)]
    gen.sentence_annotators = [a for a in annotator_list if isinstance(a, SentenceAnnotator)]
    gen.work, gen.author = "W", "A"
    gen.env = Environment(loader=FileSystemLoader(DEFAULT_TEMPLATES_DIR),
                          autoescape=select_autoescape(default=True, default_for_string=True))
    gen.chunk_template = gen.env.get_template("chunk-page.html.jinja")
    return gen


class PipelineTest(unittest.TestCase):
    LINES = ["Le donne, i cavallier;", "e in Francia nocquer tanto,", "   ", "le donne."]

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.annotators = [FakeGloss(), FakeTranslation(), FakeComment()]
        self.gen = make_generator(self.annotators)

    def build(self, annotators=None):
        """Annotate LINES into chunk "1", round-tripping through the JSON cache."""
        chunk = self.tmp / "1.xml"
        for a in annotators or self.annotators:
            quiet(a.annotate_and_save, self.LINES, self.tmp / f"1_{a.role}.json")
        annotes = {chunk: {a.role: a.load_annotations_from_json(self.tmp / f"1_{a.role}.json")
                           for a in self.annotators}}
        return self.gen._create_sentences(annotes, {chunk: [None] * len(self.LINES)})

    def test_page_keeps_every_word_and_flags_only_real_failures(self):
        sentences = self.build()
        quiet(self.gen.write_html, sentences, self.tmp / "html")
        html = (self.tmp / "html" / "1.html").read_text()
        visible = re.sub(r"<[^>]+>", " ", html.split("<h1>", 1)[1])

        for word in ("nocquer", ";", "cavallier", "tanto"):
            self.assertIn(word, visible)
        self.assertEqual(html.count('class="unglossed-token"'), 2)   # failed + empty gloss
        self.assertEqual(html.count("Translation unavailable"), 1)    # not for the blank line
        self.assertNotIn("Comment unavailable", html)                  # optional annotator

    def test_vocab_merges_case_variants_and_skips_unglossed(self):
        vocab = self.gen._collect_vocab(self.build())
        self.assertNotIn("Le", vocab)
        self.assertEqual(len(vocab["le"]["occurrences"]), 2)
        self.assertIn("highlight=Le", vocab["le"]["occurrences"][0]["href"])
        self.assertNotIn("nocquer", vocab)

    def test_db_rewrite_replaces_stale_rows(self):
        db_path = self.tmp / "a.db"

        def write(sentences):
            with AnnotationDB(db_path) as db:
                db.create_schema()
                db.register_annotators(self.annotators)
                quiet(self.gen.write_db, sentences, db)

        write(self.build())
        FakeGloss.failing = {"nocquer", "donne"}          # re-annotate with different output
        try:
            write(self.build(annotators=self.annotators[:1]))
        finally:
            FakeGloss.failing = {"nocquer"}

        conn = sqlite3.connect(db_path)
        self.addCleanup(conn.close)
        forms = {r[0] for r in conn.execute("SELECT form FROM tokens")}
        self.assertNotIn("donne", forms)                   # stale row gone
        self.assertIn("cavallier", forms)
        self.assertEqual(conn.execute("SELECT count(*) FROM chunks").fetchone()[0], 1)
        self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "delete")


if __name__ == "__main__":
    unittest.main()
