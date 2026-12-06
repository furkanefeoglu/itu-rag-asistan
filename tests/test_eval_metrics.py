"""eval/run_eval.py: hit ve kapsama metriklerinin testleri."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "run_eval", Path(__file__).resolve().parents[1] / "eval" / "run_eval.py"
)
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)


def chunk(source, page, page_end=None):
    return {"source": source, "page": page, "page_end": page_end or page}


def test_hit_counts_page_inside_chunk_range():
    sources = [chunk("a.pdf", 1), chunk("b.pdf", 5, 7)]
    assert run_eval.first_hit_rank(sources, {("b.pdf", 6)}) == 2
    assert run_eval.first_hit_rank(sources, {("b.pdf", 8)}) is None


def test_coverage_for_multi_source_question():
    row = {"tur": "cok_kaynakli", "kaynak_belge": "a.pdf;b.pdf", "sayfa": "3;9"}
    assert run_eval.coverage([chunk("a.pdf", 3)], row) == 0.5
    assert run_eval.coverage([chunk("a.pdf", 3), chunk("b.pdf", 8, 9)], row) == 1.0


def test_no_answer_questions_have_no_coverage():
    assert run_eval.coverage([], {"tur": "cevapsiz", "kaynak_belge": "-", "sayfa": "-"}) is None


def test_ndcg_rewards_relevant_chunk_at_top():
    row = {"tur": "dogrudan", "kaynak_belge": "a.pdf", "sayfa": "4"}
    top = [chunk("a.pdf", 4), chunk("x.pdf", 1)]
    bottom = [chunk("x.pdf", 1), chunk("a.pdf", 4)]
    assert run_eval.ndcg(top, row) == 1.0
    assert 0 < run_eval.ndcg(bottom, row) < 1.0
    assert run_eval.ndcg([chunk("x.pdf", 1)], row) == 0.0
