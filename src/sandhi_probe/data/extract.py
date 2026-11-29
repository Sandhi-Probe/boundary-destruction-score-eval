"""Issue #23: extract 500 minimal-pair rows from DCS CoNLL-U files.

Reads the Kumārasaṃbhava chapter-1 and chapter-2 dumps listed in
``data/manifest.yaml`` and writes Pair rows (docs/data-format.md) as JSONL and
Parquet into ``data/processed/``. Wired into ``make data``.

Deterministic: no RNG anywhere. SALT is hashed with the sentence id for the
train/dev/test split and with the row id to pick the 500th row cutoff, so a
re-run produces byte-identical files and a sentence never changes split.

Rows come from two places in the CoNLL-U file:

- Multi-word tokens (``4-5<TAB>devatātmā``): DCS's own sandhi-fused forms; the
  sub-token lines after them carry the pre-sandhi words in their ``Unsandhied``
  field. The fused form is written as one word in the text, so junctions inside
  it are typed "compound".
- Adjacent token pairs across a space where sandhi touched the boundary
  (``asty uttarasyāṃ``: asti + uttarasyām, i -> y). The space stays in ``fused``
  (team decision on #22) and those junctions are typed "external".

``UnsandhiedReconstructed=True`` maps to split_provenance "reconstructed";
otherwise "gold". "derived" is unused here: DCS provides every split.

Known limits, each counted and reported at the end, never silently dropped
(the #20 rule):

- junctions whose change window spans two joins of a multi-part fusion are
  skipped as ambiguous;
- pairs where the change sits inside one word and not at the boundary
  (e.g. stem-form ``dogdhari`` from ``dogdhri`` before an untouched neighbour)
  are skipped: no sandhi acts at that join;
- pairs where either word is itself part of a fused token are skipped: the row's
  ``fused`` string would misrepresent the source line;
- external rows keep only the change at their own join in ``fused``: a word's
  change at its far end (caused by the neighbour on its other side) belongs to
  that other row and is reverted, so every row rebuilds from its parts (#24);
- pairs where a word changes in the middle (DCS's ``uttarAyAm`` against the
  printed ``uttarasyAm``) are skipped: no junction can rebuild them;
- rules outside the schema's table get ``rule_ids=[]`` and are counted as
  unmapped, so the rules table can grow (#22, #47);
- frequency is counted over both input files, not just the file a row came from;
  coverage of the whole DCS corpus still needs #21's full download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field, fields
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

from sandhi_probe.data.schema import Junction, Pair, RuleClass, RuleId
from sandhi_probe.paths import PROCESSED_DIR, RAW_DIR, REPO_ROOT

SALT = "sandhi-probe/extract/v1"  # change this and every split reshuffles
SELECT_SALT = f"{SALT}/select/v1"  # change this and the 500-row cutoff reshuffles
DCS_COMMIT = "8aeed5a"  # short sha of the pinned DCS dump (data/manifest.yaml)
RAW_FILES = (
    Path("dcs/conllu/kumarasambhava-01.conllu"),
    Path("dcs/conllu/kumarasambhava-02.conllu"),
)
RELATIVE_RAW = RAW_FILES[0]  # kept for the fixture test; the full run uses RAW_FILES
ANCHOR_FILE = RAW_FILES[0].stem  # all 278 hand-checked test-run rows stay in v0.1
TARGET_ROWS = 500  # issue #23 / #5
DEFAULT_OUT = PROCESSED_DIR / "v0.1.jsonl"
PARQUET_OUT = PROCESSED_DIR / "v0.1.parquet"
CHECKSUM_OUT = PROCESSED_DIR.parent / "v0.1.sha256"  # data/, not ignored like processed/
FIXTURE_PATH = REPO_ROOT / "tests" / "data" / "fixtures" / "kumarasambhava-01-sample.jsonl"
FIXTURE_ROWS = 25

# SLP1 as produced by indic-transliteration 2.3.82 (verified by round trip).
SLP1_VOWELS = frozenset("aAiIuUfFxXeEoO")
SLP1_CONSONANTS = frozenset("kKgGncCjJYtTdDwWqQpPbBmyrlvzSshRNL")
SLP1_MARKS = frozenset("MH")  # anusvāra, visarga
ALLOWED_CHARS = SLP1_VOWELS | SLP1_CONSONANTS | SLP1_MARKS | {" ", "'"}

UNVOICED_STOPS = {"k": "g", "c": "j", "t": "d", "w": "q", "p": "b"}  # word-final voicing
YAN_MAP = {"i": "y", "I": "y", "u": "v", "U": "v", "f": "r", "F": "r", "x": "l", "X": "l"}
GUNA_MAP = {"i": "e", "I": "e", "u": "o", "U": "o"}  # a/ā + i/ī -> e, a/ā + u/ū -> o
SAVARNA_MAP = {
    "a": "A",
    "A": "A",
    "i": "I",
    "I": "I",
    "u": "U",
    "U": "U",
    "f": "F",
    "F": "F",
}  # same vowel twice, short or long, -> long


@dataclass
class Tok:
    """One token occurrence, converted to SLP1."""

    no: int  # token number inside the sentence, as printed by DCS
    form: str  # surface form, SLP1; "" when DCS gives none
    unsandhied: str  # pre-sandhi form, SLP1; "" when DCS gives none
    reconstructed: bool  # DCS flagged the unsandhied form as reconstructed
    occ_id: int | None  # DCS's globally unique occurrence id


@dataclass
class Fusion:
    """One multi-word token: a fused form plus the token numbers of its parts."""

    form: str  # fused form, SLP1
    part_nos: list[int]  # token numbers of the parts, in order


@dataclass
class Sent:
    """One CoNLL-U sentence (a verse half)."""

    text: str  # raw DCS sentence text
    sent_id: int
    verse: int  # sent_counter: both halves of a verse share it
    toks: list[Tok]
    fusions: list[Fusion]


@dataclass
class PendingRow:
    """A row waiting for its frequency and split hash, in file order."""

    id: str
    fused: str
    freq_key: str  # printed form(s) the frequency is counted from
    provenance: Literal["gold", "reconstructed"]  # matches Pair.split_provenance
    sentence_id: str
    is_control: bool
    junctions: list[Junction]
    sent_id: int
    tok_ref: str
    parts: list[str]
    source_key: str  # raw file stem, so ids and source refs stay unique across files


@dataclass
class Stats:
    sentences: int = 0
    skipped_sentences: int = 0
    bad_sentence_examples: list[str] = field(default_factory=list)
    tokens: int = 0
    fused_tokens: int = 0
    rows: int = 0
    controls: int = 0
    boundary_counts: Counter[str] = field(default_factory=Counter)
    rule_class_counts: Counter[str] = field(default_factory=Counter)
    unmapped_rules: int = 0
    skipped_missing_form: int = 0
    skipped_missing_unsandhied: int = 0
    skipped_missing_occid: int = 0
    skipped_ambiguous: int = 0
    skipped_internal_only: int = 0
    skipped_midword_change: int = 0
    skipped_alternate_form: int = 0
    skipped_adjacent_fusion: int = 0
    hiatus_pairs: int = 0
    text_mismatches: int = 0
    duplicate_ids: int = 0


def to_slp1(text: str) -> str:
    """IAST -> SLP1. The ṁ->ṃ pre-map covers the one gap #20 documents."""
    return transliterate(text.replace("\u1e41", "\u1e43"), sanscript.IAST, sanscript.SLP1)


def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def common_suffix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[len(a) - 1 - i] != b[len(b) - 1 - i]:
            return i
    return n


def parse_misc(misc: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for part in misc.split("|"):
        if "=" in part:
            key, value = part.split("=", 1)
            fields[key] = value
    return fields


def parse_conllu(path: Path) -> tuple[list[Sent], Stats]:
    """Parse the file, convert every Sanskrit field to SLP1, drop bad sentences."""
    stats = Stats()
    sents: list[Sent] = []
    text: str | None = None
    sent_id: int | None = None
    verse: int | None = None
    toks: list[Tok] = []
    fusions: list[Fusion] = []
    bad_chars: list[str] = []

    def bad_example() -> str:
        head = ",".join(f"{c!r}" for c in bad_chars[:3])
        return f"sent {sent_id}: {head}"

    def flush() -> None:
        nonlocal text, sent_id, verse, toks, fusions, bad_chars
        if sent_id is None:
            return
        if bad_chars:
            stats.skipped_sentences += 1
            if len(stats.bad_sentence_examples) < 5:
                stats.bad_sentence_examples.append(bad_example())
        else:
            assert text is not None and verse is not None
            stats.sentences += 1
            stats.tokens += len(toks)
            stats.fused_tokens += len(fusions)
            starts = {fusion.part_nos[0]: fusion for fusion in fusions if fusion.form}
            spans = {no for fusion in fusions if fusion.form for no in fusion.part_nos[1:]}
            pieces = []
            for tok in toks:
                if tok.no in spans:
                    continue  # inside a fusion: its form shows up via the fusion
                fusion = starts.get(tok.no)
                pieces.append(fusion.form if fusion is not None else tok.form)
            if " ".join(pieces) != to_slp1(text):
                stats.text_mismatches += 1
            sents.append(Sent(text, sent_id, verse, toks, fusions))
        text, sent_id, verse, toks, fusions, bad_chars = None, None, None, [], [], []

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            flush()
            continue
        if line.startswith("##"):
            continue
        if line.startswith("#"):
            key, _, value = line.removeprefix("#").partition("=")
            key, value = key.strip(), value.strip()
            if key == "text":
                text = value
            elif key == "sent_id":
                sent_id = int(value)
            elif key == "sent_counter":
                verse = int(value)
            continue
        cols = line.split("\t")
        if len(cols) < 10:
            flush()
            continue
        token_no, form_raw, misc_raw = cols[0], cols[1], cols[9]
        misc = parse_misc(misc_raw) if misc_raw != "_" else {}
        if "-" in token_no:  # multi-word token: the fused form, parts follow
            start, end = (int(x) for x in token_no.split("-"))
            fused_form = to_slp1(form_raw) if form_raw != "_" else ""
            fusions.append(Fusion(fused_form, list(range(start, end + 1))))
            continue
        form = to_slp1(form_raw) if form_raw not in ("_", "") else ""
        unsandhied = (
            to_slp1(misc["Unsandhied"]) if misc.get("Unsandhied") not in (None, "_") else ""
        )
        occ_id = int(misc["OccId"]) if "OccId" in misc else None
        for out in (form, unsandhied):
            bad_chars.extend(c for c in out if c not in ALLOWED_CHARS)
        toks.append(
            Tok(
                no=int(token_no),
                form=form,
                unsandhied=unsandhied,
                reconstructed=misc.get("UnsandhiedReconstructed") == "True",
                occ_id=occ_id,
            )
        )
    flush()
    return sents, stats


def visarga_rules(underlying_left: str, underlying_right: str, surface: str) -> list[RuleId]:
    """The schema's visarga keys, matched against the change at the join.

    DCS sometimes leaves the visarga's source as final -s (`as` -> `o`) instead
    of writing `aH`, so both spellings are accepted here.
    """
    visarga_source = ("aH", "AH", "as", "As")
    if surface and set(surface) <= set("sSz"):  # H -> s/ś/ṣ before a voiceless consonant
        return [RuleId.VISARGA_S]
    if (
        surface.replace(" ", "") == "o'"
        and underlying_left.endswith(visarga_source)
        and underlying_right[:1] in "aA"
    ):
        return [RuleId.VISARGA_O_AVAGRAHA]  # aH/a-s + a -> o ' (the avagraha marks the lost a)
    if surface == "o" and underlying_left.endswith(visarga_source):
        return [RuleId.VISARGA_O]  # aH/a-s -> o before a voiced consonant
    if not surface and underlying_left.endswith("H"):  # H drops
        return [RuleId.VISARGA_DROP]
    if surface == "r" and underlying_left.endswith("H"):  # H -> r before a voiced sound
        return [RuleId.VISARGA_R]
    return []


def classify_rule(
    underlying_left: str, underlying_right: str, surface: str, cut: int | None
) -> tuple[RuleClass, list[RuleId]]:
    """rule_class plus any rules the schema's table knows so far."""
    if underlying_left + underlying_right == surface:
        return RuleClass.NONE, []
    if (
        "H" in underlying_left + underlying_right
        or "H" in surface
        or (underlying_left.endswith(("as", "As")) and surface.replace(" ", "").startswith("o"))
    ):
        return RuleClass.VISARGA, visarga_rules(underlying_left, underlying_right, surface)
    # Classify by the letters that actually change. A whole-part compound
    # junction's surface spans the whole part, so testing it wholesale would
    # call any part containing a vowel a vowel change (review on #54).
    underlying = (underlying_left + underlying_right).replace(" ", "")
    surface_letters = surface.replace(" ", "")
    changed = "".join(
        underlying[i1:i2] + surface_letters[j1:j2]
        for tag, i1, i2, j1, j2 in SequenceMatcher(
            None, underlying, surface_letters, autojunk=False
        ).get_opcodes()
        if tag != "equal"
    ).replace("'", "")
    # anusvāra M counts as a consonant for m -> M
    is_consonant = changed and all(c in SLP1_CONSONANTS or c == "M" for c in changed)
    rule_class = RuleClass.CONSONANT if is_consonant else RuleClass.VOWEL

    ids: list[RuleId] = []
    if cut is None and underlying_left and underlying_right:
        left, right, out = underlying_left[-1], underlying_right[0], surface[:1]
        if left in "aA" and right in GUNA_MAP and out == GUNA_MAP[right]:
            ids.append(RuleId.GUNA)
        elif left in SAVARNA_MAP and right == left and out == SAVARNA_MAP[left]:
            ids.append(RuleId.SAVARNA_DIRGHA)
    if cut is not None and underlying_left:
        left, out = underlying_left[-1], surface[:1]
        if (
            rule_class == RuleClass.CONSONANT
            and left in UNVOICED_STOPS
            and out == UNVOICED_STOPS[left]
        ):
            ids.append(RuleId.WORD_FINAL_VOICING)
        elif rule_class == RuleClass.VOWEL and left in YAN_MAP and out == YAN_MAP[left]:
            ids.append(RuleId.YAN)
    return rule_class, ids


def clean_fusion_form(parts: list[Tok], fused: str) -> str:
    """Drop changes at a fusion's two outer edges.

    DCS writes the far-end change into the fused form but not into the
    sub-token forms, so it has to be found by aligning the unsandhied parts
    with the fused word. Those edges belong to the neighbouring rows, as on
    the external path: a compound junction should only label an internal join.
    """
    whole = "".join(p.unsandhied for p in parts)
    blocks = edit_blocks(whole, fused)
    if not blocks:
        return fused
    if len(blocks) == 1:
        i1, i2, j1, j2 = blocks[0]
        if i2 == len(whole) and j2 == len(fused) and (i1 > 0 or j1 > 0):
            return fused[:j1] + whole[i1:]
        if i1 == 0 and j1 == 0 and (i2 < len(whole) or j2 < len(fused)):
            return whole[:i2] + fused[j2:]
        return fused
    head = whole[: blocks[0][1]] if blocks[0][0] == 0 and blocks[0][2] == 0 else ""
    start = blocks[0][3] if head else 0
    last = blocks[-1]
    tail = whole[last[0] :] if last[1] == len(whole) and last[3] == len(fused) else ""
    end = last[2] if tail else len(fused)
    return head + fused[start:end] + tail


def junction_from_parts(parts: list[str], fused: str) -> list[Junction] | None:
    """The junctions between neighbouring parts of a fused form, or None if ambiguous.

    Aligns the unsandhied concatenation with the fused form from both ends; the
    middle stretch is what sandhi replaced. The junction must not reach into a
    neighbouring part, so multi-part fusions with adjacent changes are refused.
    """
    cum = [0]
    for part in parts:
        cum.append(cum[-1] + len(part))
    whole = "".join(parts)
    junctions: list[Junction] = []
    for j in range(len(parts) - 1):
        left_start, join, right_end = cum[j], cum[j + 1], cum[j + 2]
        x_left = common_prefix_len(whole[:join], fused)
        x_right = common_suffix_len(whole[join:], fused)
        if x_left < left_start or x_right < len(whole) - right_end:
            return None  # the change window reaches past this junction's own two parts
        under_left = parts[j][x_left - left_start :]
        covered = max(0, min(len(parts[j + 1]), right_end - (len(whole) - x_right)))
        under_right = parts[j + 1][: len(parts[j + 1]) - covered]
        surface_mid = fused[x_left : len(fused) - x_right]
        overlap = x_left + x_right - len(fused)
        if overlap > 0:  # one letter is claimed by both the prefix and the suffix run
            if surface_mid or overlap > len(parts[j]) or overlap > len(parts[j + 1]):
                return None
            if j + 1 < len(parts) - 1:
                # the merged letter is part of the next part's start: the next
                # junction would count it a second time and could not rebuild
                return None
            span_start = x_left - overlap
            surface = fused[span_start:x_left]
            under_left = parts[j][len(parts[j]) - overlap :]
            under_right = parts[j + 1][:overlap]
            if under_left + under_right == surface:
                return None  # would come out as intact but with no cut: not a real fusion
            rule_class, rule_ids = classify_rule(under_left, under_right, surface, None)
            junctions.append(
                Junction(
                    span=(span_start, x_left),
                    cut=None,
                    underlying_left=under_left,
                    underlying_right=under_right,
                    surface=surface,
                    rule_class=rule_class,
                    rule_ids=rule_ids,
                    type="compound",
                )
            )
            continue
        if not surface_mid:
            if under_left and under_right:
                return None  # both sides lost letters with no surface: unclear
            cut = x_left
            rule_class, rule_ids = classify_rule(under_left, under_right, "", cut)
            junctions.append(
                Junction(
                    span=(x_left, x_left),
                    cut=cut,
                    underlying_left=under_left,
                    underlying_right=under_right,
                    surface="",
                    rule_class=rule_class,
                    rule_ids=rule_ids,
                    type="compound",
                )
            )
            continue
        if not (under_left or under_right):
            return None  # surface material neither word claims: misaligned window
        if under_left and under_right:
            # a single surface vowel shared by both words: the merged case
            if (
                len(surface_mid) == 1
                and surface_mid in SLP1_VOWELS
                and under_right[0] in SLP1_VOWELS
                and (under_left[-1] in SLP1_VOWELS or under_left[-1] in SLP1_MARKS)
            ):
                rule_class, rule_ids = classify_rule(under_left, under_right, surface_mid, None)
                junctions.append(
                    Junction(
                        span=(x_left, x_left + 1),
                        cut=None,
                        underlying_left=under_left,
                        underlying_right=under_right,
                        surface=surface_mid,
                        rule_class=rule_class,
                        rule_ids=rule_ids,
                        type="compound",
                    )
                )
                continue
            return None  # both sides changed with no way to attribute the surface
        cut = x_left + len(surface_mid) if not under_right else x_left
        rule_class, rule_ids = classify_rule(under_left, under_right, surface_mid, cut)
        junctions.append(
            Junction(
                span=(x_left, x_left + len(surface_mid)),
                cut=cut,
                underlying_left=under_left,
                underlying_right=under_right,
                surface=surface_mid,
                rule_class=rule_class,
                rule_ids=rule_ids,
                type="compound",
            )
        )
    for prev, curr in zip(junctions, junctions[1:], strict=False):
        if prev.span[1] > curr.span[0]:
            return None  # two junctions claim the same surface: neither rebuilds
    return junctions


SANDHI_EDGE = 2  # sandhi across a space reaches at most two letters into a word


def edit_blocks(unsandhied: str, printed: str) -> list[tuple[int, int, int, int]]:
    """The differing slices of a word's unsandhied and printed forms.

    Each block is (u_start, u_end, p_start, p_end); equal stretches between
    blocks are unchanged letters.
    """
    matcher = SequenceMatcher(None, unsandhied, printed, autojunk=False)
    return [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal"]


def has_midword_change(left: Tok, right: Tok) -> bool:
    """True when a word changes away from both of its edges.

    A change at the seam is this row's job; a change at the far end belongs to
    the row with the neighbour on that side. A change in the middle cannot be
    rebuilt from any junction, so rows using that word would be broken.
    """
    for i1, i2, _, _ in edit_blocks(left.unsandhied, left.form):
        if i1 > SANDHI_EDGE and i2 != len(left.unsandhied):
            return True
    for i1, i2, _, _ in edit_blocks(right.unsandhied, right.form):
        if i1 != 0 and i2 < len(right.unsandhied) - SANDHI_EDGE:
            return True
    return False


def seam_change(word: Tok, side: Literal["start", "end"]) -> tuple[str, str]:
    """(underlying, printed) letters where this word changes at the seam."""
    blocks = edit_blocks(word.unsandhied, word.form)
    if not blocks:
        return "", ""
    if side == "end":
        i1, i2, j1, j2 = blocks[-1]
        if i2 != len(word.unsandhied) or j2 != len(word.form):
            return "", ""  # the change stops short of the seam
        return word.unsandhied[i1:], word.form[j1:]
    i1, i2, j1, j2 = blocks[0]
    if i1 != 0 or j1 != 0:
        return "", ""
    return word.unsandhied[:i2], word.form[:j2]


def junction_for_pair(left: Tok, right: Tok) -> tuple[Junction, str] | None:
    """The junction between two adjacent words separated by a space, or None.

    Only the change at the seam is kept: fused is rebuilt from the unchanged
    forms with this junction applied, so a word's change at its far end (caused
    by its other neighbour, which is not in this row) is reverted and the row
    rebuilds from its own parts (#24). The space stays in fused; spans may
    include it and cut is always the space position.
    """
    under_left, over_left = seam_change(left, "end")
    under_right, over_right = seam_change(right, "start")
    if not (under_left or over_left or under_right or over_right):
        return None
    clean_left = left.unsandhied[: len(left.unsandhied) - len(under_left)] + over_left
    clean_right = over_right + right.unsandhied[len(under_right) :]
    fused = f"{clean_left} {clean_right}"
    space = len(clean_left)
    span_start = space - len(over_left)
    span_end = space + 1 + len(over_right) if over_right else space
    surface = fused[span_start:span_end]
    rule_class, rule_ids = classify_rule(under_left, under_right, surface, space)
    return (
        Junction(
            span=(span_start, span_end),
            cut=space,
            underlying_left=under_left,
            underlying_right=under_right,
            surface=surface,
            rule_class=rule_class,
            rule_ids=rule_ids,
            type="external",
        ),
        fused,
    )


def provenance_of(reconstructed: bool) -> Literal["gold", "reconstructed"]:
    """Row provenance from DCS's MISC flag: gold unless UnsandhiedReconstructed."""
    return "reconstructed" if reconstructed else "gold"


def assign_split(sentence_id: str) -> Literal["train", "dev", "test"]:
    """train/dev/test from a stable hash of the sentence id (80/10/10)."""
    digest = hashlib.sha256(f"{SALT}/{sentence_id}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "dev"
    return "test"


def count_forms(sents: list[Sent]) -> tuple[Counter[str], Counter[tuple[str, str]]]:
    """Exact-form counts used for `frequency`, shared by every input file."""
    forms: Counter[str] = Counter()
    pair_forms: Counter[tuple[str, str]] = Counter()
    for sent in sents:
        for tok in sent.toks:
            if tok.form:
                forms[tok.form] += 1
        for a, b in zip(sent.toks, sent.toks[1:], strict=False):
            if a.form and b.form:
                pair_forms[(a.form, b.form)] += 1
        for fusion in sent.fusions:
            if fusion.form:
                forms[fusion.form] += 1
    return forms, pair_forms


def extract_rows(
    sents: list[Sent],
    stats: Stats,
    *,
    source_key: str = ANCHOR_FILE,
    counts: tuple[Counter[str], Counter[tuple[str, str]]] | None = None,
) -> list[Pair]:
    """Turn every fusion and every boundary-touching adjacent pair into a Pair row."""
    pending: list[PendingRow] = []
    for sent in sents:
        by_no = {tok.no: tok for tok in sent.toks}
        in_fusion = {no for fusion in sent.fusions for no in fusion.part_nos}
        fusion_of = {no: fusion for fusion in sent.fusions for no in fusion.part_nos}
        sentence_id = f"dcs-{DCS_COMMIT}/{source_key}/verse-{sent.verse}"

        for fusion in sent.fusions:
            parts = [by_no[no] for no in fusion.part_nos if no in by_no]
            if len(parts) != len(fusion.part_nos) or any(not p.unsandhied for p in parts):
                stats.skipped_missing_unsandhied += 1
                continue
            if any(p.occ_id is None for p in parts):
                stats.skipped_missing_occid += 1
                continue
            if not fusion.form:
                stats.skipped_missing_form += 1
                continue
            fused = clean_fusion_form(parts, fusion.form)
            junctions = junction_from_parts([p.unsandhied for p in parts], fused)
            if junctions is None:
                stats.skipped_ambiguous += 1
                continue
            pending.append(
                PendingRow(
                    id=f"dcs-{parts[0].occ_id}",
                    fused=fused,
                    freq_key=fusion.form,
                    provenance=provenance_of(any(p.reconstructed for p in parts)),
                    sentence_id=sentence_id,
                    is_control=all(j.boundary_level == "intact" for j in junctions),
                    junctions=junctions,
                    sent_id=sent.sent_id,
                    tok_ref=f"tok-{fusion.part_nos[0]}-{fusion.part_nos[-1]}",
                    parts=[p.unsandhied for p in parts],
                    source_key=source_key,
                )
            )

        for a, b in zip(sent.toks, sent.toks[1:], strict=False):
            if a.no in in_fusion and b.no in in_fusion and fusion_of[a.no] is fusion_of[b.no]:
                continue  # inside one fusion: covered by the fusion row
            if not a.form or not b.form or not a.unsandhied or not b.unsandhied:
                stats.skipped_missing_form += 1
                continue
            if a.no in in_fusion or b.no in in_fusion:
                if junction_for_pair(a, b) is not None:
                    stats.skipped_adjacent_fusion += 1
                continue
            if a.occ_id is None or b.occ_id is None:
                stats.skipped_missing_occid += 1
                continue
            found = junction_for_pair(a, b)
            if found is None:
                if a.form != a.unsandhied or b.form != b.unsandhied:
                    stats.skipped_internal_only += 1
                else:
                    stats.hiatus_pairs += 1
                continue
            junction, fused = found
            if max(len(junction.underlying_left), len(junction.underlying_right)) > SANDHI_EDGE:
                # e.g. mama -> me: a different form of the word, not sandhi at the join
                stats.skipped_alternate_form += 1
                continue
            if has_midword_change(a, b):
                stats.skipped_midword_change += 1
                continue
            pending.append(
                PendingRow(
                    id=f"dcs-{a.occ_id}",
                    fused=fused,
                    freq_key=f"{a.form} {b.form}",
                    provenance=provenance_of(a.reconstructed or b.reconstructed),
                    sentence_id=sentence_id,
                    is_control=junction.boundary_level == "intact",
                    junctions=[junction],
                    sent_id=sent.sent_id,
                    tok_ref=f"tok-{a.no}",
                    parts=[a.unsandhied, b.unsandhied],
                    source_key=source_key,
                )
            )

    forms, pair_forms = counts if counts is not None else count_forms(sents)

    rows: list[Pair] = []
    seen: set[str] = set()
    for entry in pending:
        row_id = entry.id
        if row_id in seen:  # a token can anchor two rows when it sits in a fusion and changes twice
            stats.duplicate_ids += 1
            row_id = f"{row_id}m"
        seen.add(row_id)
        head, _, tail = entry.freq_key.partition(" ")
        frequency = pair_forms[(head, tail)] if tail else forms[head]
        rows.append(
            Pair(
                id=row_id,
                fused=entry.fused,
                split_parts=entry.parts,
                junctions=entry.junctions,
                source_corpus="DCS",
                source_ref=(
                    f"dcs-{DCS_COMMIT}/{entry.source_key}/sent-{entry.sent_id}/{entry.tok_ref}"
                ),
                sentence_id=entry.sentence_id,
                split_provenance=entry.provenance,
                frequency=frequency,
                is_control=entry.is_control,
                split_assignment=assign_split(entry.sentence_id),
            )
        )
    stats.rows = len(rows)
    stats.controls = sum(1 for row in rows if row.is_control)
    for row in rows:
        for junction in row.junctions:
            stats.boundary_counts[junction.boundary_level.value] += 1
            stats.rule_class_counts[junction.rule_class.value] += 1
            if junction.rule_class != RuleClass.NONE and not junction.rule_ids:
                stats.unmapped_rules += 1
    return rows


def rebuild(row: Pair) -> str:
    """Apply the junctions to the parts, the way #24's check 7 does."""
    out = ""
    for i, part in enumerate(row.split_parts):
        if i > 0:
            part = part.removeprefix(row.junctions[i - 1].underlying_right)
        if i < len(row.junctions):
            junction = row.junctions[i]
            part = part.removesuffix(junction.underlying_left) + junction.surface
        out += part
    return out


def check_row(row: Pair) -> None:
    """The invariants #24 will check, applied to every row as it is built.

    ValueError, not assert: `python -O` must not skip these checks.
    """

    def fail(message: str) -> None:
        raise ValueError(f"{row.id}: {message}")

    if len(row.junctions) != len(row.split_parts) - 1:
        fail(f"{len(row.junctions)} junctions for {len(row.split_parts)} parts")
    for junction in row.junctions:
        start, end = junction.span
        if not 0 <= start <= end <= len(row.fused):
            fail(f"span {junction.span} outside fused {row.fused!r}")
        if row.fused[start:end] != junction.surface:
            fail(f"span {junction.span} is {row.fused[start:end]!r}, not {junction.surface!r}")
        if junction.boundary_level == "intact" and junction.rule_class != RuleClass.NONE:
            fail("intact join with a rule class")
        if junction.boundary_level != "intact" and junction.rule_class == RuleClass.NONE:
            fail("changed join with no rule class")
    if rebuild(row).replace(" ", "") != row.fused.replace(" ", ""):
        fail(f"parts rebuild to {rebuild(row)!r}, fused is {row.fused!r}")
    if row.is_control != all(j.boundary_level == "intact" for j in row.junctions):
        fail("is_control disagrees with the junctions")


def merge_stats(parts: list[Stats]) -> Stats:
    """Add per-file counters so the run reports one set of totals."""
    total = Stats()
    for part in parts:
        for spec in fields(part):
            value = getattr(part, spec.name)
            current = getattr(total, spec.name)
            if isinstance(current, Counter):
                current.update(value)
            elif isinstance(current, list):
                current.extend(value)
            else:
                setattr(total, spec.name, current + value)
    return total


def selection_key(row: Pair) -> str:
    return hashlib.sha256(f"{SELECT_SALT}/{row.id}".encode()).hexdigest()


def select_rows(rows: list[Pair], limit: int = TARGET_ROWS) -> list[Pair]:
    """Keep every row from the anchor file, then fill up to `limit` by hash.

    No RNG: the hash is stable, so a re-run keeps the same rows in the same
    source order. Keeping the whole anchor file leaves the 25 hand-checked
    fixture rows in v0.1; only rows from later files are left out.
    """
    if len(rows) <= limit:
        return rows
    anchored, rest = [], []
    for row in rows:
        (anchored if f"/{ANCHOR_FILE}/" in row.source_ref else rest).append(row)
    chosen = sorted(rest, key=selection_key)[: max(0, limit - len(anchored))]
    kept = {row.id for row in (*anchored, *chosen)}
    return [row for row in rows if row.id in kept]


def load_all(raw_dir: Path = RAW_DIR) -> tuple[list[Pair], Stats]:
    """Parse and extract every manifest-listed file, then select the v0.1 rows."""
    parsed = [(path.stem, *parse_conllu(raw_dir / path)) for path in RAW_FILES]
    all_sents = [sent for _, sents, _ in parsed for sent in sents]
    forms, pair_forms = count_forms(all_sents)
    rows: list[Pair] = []
    parts: list[Stats] = []
    for source_key, sents, stats in parsed:
        rows.extend(extract_rows(sents, stats, source_key=source_key, counts=(forms, pair_forms)))
        parts.append(stats)
    rows = select_rows(rows)
    stats = merge_stats(parts)
    # the per-file totals describe all 507 candidates; report the shipped 500
    stats.rows = len(rows)
    stats.controls = sum(1 for row in rows if row.is_control)
    stats.boundary_counts = Counter(j.boundary_level.value for row in rows for j in row.junctions)
    stats.rule_class_counts = Counter(j.rule_class.value for row in rows for j in row.junctions)
    stats.unmapped_rules = sum(
        1
        for row in rows
        for j in row.junctions
        if j.rule_class != RuleClass.NONE and not j.rule_ids
    )
    return rows, stats


def jsonl_payload(rows: list[Pair]) -> str:
    """The one JSONL serialisation used by the output file, fixture and tests."""
    return "".join(
        json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n" for row in rows
    )


def write_parquet(rows: list[Pair], path: Path) -> None:
    """Write the same rows as a typed Parquet table (the v0.1 release format)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    junction = pa.struct(
        [
            pa.field("span", pa.list_(pa.int64())),
            pa.field("cut", pa.int64()),
            pa.field("underlying_left", pa.string()),
            pa.field("underlying_right", pa.string()),
            pa.field("surface", pa.string()),
            pa.field("rule_class", pa.string()),
            pa.field("rule_ids", pa.list_(pa.string())),
            pa.field("type", pa.string()),
            pa.field("boundary_level", pa.string()),
        ]
    )
    schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("fused", pa.string()),
            pa.field("split_parts", pa.list_(pa.string())),
            pa.field("alt_splits", pa.list_(pa.list_(pa.string()))),
            pa.field("junctions", pa.list_(junction)),
            pa.field("encoding", pa.string()),
            pa.field("source_corpus", pa.string()),
            pa.field("source_ref", pa.string()),
            pa.field("sentence_id", pa.string()),
            pa.field("split_provenance", pa.string()),
            pa.field("frequency", pa.int64()),
            pa.field("frequency_bucket", pa.string()),
            pa.field("is_control", pa.bool_()),
            pa.field("split_assignment", pa.string()),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([row.model_dump(mode="json") for row in rows], schema=schema)
    pq.write_table(table, path)


def check_checksum(paths: list[Path], checksum_path: Path) -> str:
    """Write the committed checksum once, then fail if a rebuild changes it."""
    digest = hashlib.sha256(
        "".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths).encode()
    ).hexdigest()
    if checksum_path.is_file():
        expected = checksum_path.read_text(encoding="utf-8").strip()
        if expected != digest:
            raise SystemExit(f"extract: {checksum_path} says {expected}, rebuilt {digest}")
    else:
        checksum_path.write_text(digest + "\n", encoding="utf-8")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--raw", type=Path, default=None, help="one file only, no 500-row cutoff")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--parquet-out", type=Path, default=PARQUET_OUT)
    parser.add_argument("--checksum-out", type=Path, default=CHECKSUM_OUT)
    parser.add_argument("--fixture-out", type=Path, default=None)
    parser.add_argument("--fixture-rows", type=int, default=FIXTURE_ROWS)
    args = parser.parse_args()

    if args.raw is not None:
        if not args.raw.is_file():
            parser.error(f"--raw: {args.raw} is not a file")
        sents, stats = parse_conllu(args.raw)
        rows = extract_rows(sents, stats)
    else:
        rows, stats = load_all(args.raw_dir)
    for row in rows:
        check_row(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(jsonl_payload(rows), encoding="utf-8")
    print(f"extract: wrote {len(rows)} rows to {args.out}")

    if args.out == DEFAULT_OUT:
        write_parquet(rows, args.parquet_out)
        digest = check_checksum([args.out, args.parquet_out], args.checksum_out)
        print(f"extract: wrote {args.parquet_out}")
        print(f"extract: checksum {digest} in {args.checksum_out}")

    if args.fixture_out is not None:
        args.fixture_out.parent.mkdir(parents=True, exist_ok=True)
        head_rows = rows[: args.fixture_rows]
        args.fixture_out.write_text(jsonl_payload(head_rows), encoding="utf-8")
        print(f"extract: wrote first {len(head_rows)} rows to {args.fixture_out}")

    print(
        f"extract: {stats.sentences} sentences, {stats.tokens} tokens,"
        f" {stats.fused_tokens} fused forms"
    )
    print(
        f"extract: boundaries {dict(stats.boundary_counts)}"
        f" rule_classes {dict(stats.rule_class_counts)}"
    )
    print(
        "extract: skipped:"
        f" ambiguous={stats.skipped_ambiguous}"
        f" internal_only={stats.skipped_internal_only}"
        f" midword_change={stats.skipped_midword_change}"
        f" alternate_form={stats.skipped_alternate_form}"
        f" adjacent_fusion={stats.skipped_adjacent_fusion}"
        f" missing_form={stats.skipped_missing_form}"
        f" missing_unsandhied={stats.skipped_missing_unsandhied}"
        f" missing_occid={stats.skipped_missing_occid}"
        f" bad_sentences={stats.skipped_sentences}"
    )
    print(
        "extract: other:"
        f" controls={stats.controls}"
        f" hiatus_pairs={stats.hiatus_pairs}"
        f" unmapped_rules={stats.unmapped_rules}"
        f" duplicate_ids={stats.duplicate_ids}"
        f" text_mismatches={stats.text_mismatches}"
    )
    for example in stats.bad_sentence_examples:
        print(f"extract: skipped sentence: {example}")


if __name__ == "__main__":
    main()
