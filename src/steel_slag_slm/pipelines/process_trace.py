"""Summarise how one message was answered, for the chat's Process tab (docs/adr/005).

Everything here is read from the prepared evidence: the form, the tools run and what each
returned. Nothing is called again.
"""

from steel_slag_slm.agents.question_form import ColumnFilter, QuestionForm, form_columns
from steel_slag_slm.agents.router import ToolResults
from steel_slag_slm.pipelines.prepare_evidence import PreparedEvidence
from steel_slag_slm.rag.similar_slags import SimilarSlags, SlagProfile
from steel_slag_slm.rag.slag_lookup import SlagLookup, lookup_rows
from steel_slag_slm.schemas import (
    ColumnRole,
    ColumnTrace,
    LookupTrace,
    PassageTrace,
    ProcessTrace,
    ReadTrace,
    SearchTrace,
    SimilarMatchTrace,
    SimilarTrace,
    ToolStep,
)

PREVIEW_CHARS = 240


def describe_filter(condition: ColumnFilter) -> str:
    """One filter as text, e.g. "slag_characteristics.steel_slag_type = BOF"."""
    value = condition.value
    if isinstance(value, list):
        value = " to ".join(f"{number:g}" for number in value)
    elif isinstance(value, float):
        value = f"{value:g}"
    return f"{condition.column} {condition.op} {value}"


def _read_trace(prepared: PreparedEvidence) -> ReadTrace:
    form = prepared.form
    return ReadTrace(
        seconds=round(prepared.read_seconds, 2),
        is_read=prepared.is_read,
        message_type=form.message_type,
        values_only=form.values_only,
        properties=list(form.properties),
        filters=[describe_filter(condition) for condition in form.filters],
        chemistry=dict(form.chemistry),
        about_my_slag=form.about_my_slag,
        missing_fields=list(form.missing_fields),
        search_query=form.search_query,
    )


def _similar_trace(similar: SimilarSlags, profile: SlagProfile | None) -> SimilarTrace:
    return SimilarTrace(
        steel_slag_type=profile.steel_slag_type if profile else "",
        oxide_coverage_pct=similar.profile.oxide_coverage_pct,
        flags=list(similar.profile.flags),
        matches=[
            SimilarMatchTrace(
                label=f"S{number}",
                paper_id=match.entry.source_id,
                material_id=match.entry.material_id,
                steel_slag_type=match.entry.steel_slag_type,
                distance=None if match.distance is None else round(match.distance, 3),
                shared_phases=list(match.shared_phases),
                match=match.match_label,
            )
            for number, match in enumerate(similar.matches, start=1)
        ],
    )


def _column_roles(form: QuestionForm) -> dict[tuple[str, str], ColumnRole]:
    """(sheet, header) -> "asked" or "filter" for the columns the form names."""
    by_name = {column.name: column for column in form_columns()}
    roles: dict[tuple[str, str], ColumnRole] = {}
    named: list[tuple[str, ColumnRole]] = [(c.column, "filter") for c in form.filters]
    named += [(name, "asked") for name in form.properties]
    for name, role in named:  # asked wins over filter for a column that is both
        if name in by_name:
            roles[(by_name[name].sheet, by_name[name].header)] = role
    return roles


def _lookup_trace(lookup: SlagLookup, form: QuestionForm) -> LookupTrace:
    rows = lookup_rows(lookup)
    reads = lookup.reads
    roles = _column_roles(form)
    order: dict[ColumnRole, int] = {"asked": 0, "filter": 1, "other": 2}
    return LookupTrace(
        queries=list(reads.queries) if reads else [],
        is_cached=reads.is_cached if reads else False,
        paper_count=reads.paper_count if reads else None,
        rows_read=reads.rows_read if reads else len(rows),
        slags_considered=reads.slags_considered if reads else len(lookup.slags),
        rows_considered=reads.rows_considered if reads else len(rows),
        slags_kept=len(lookup.slags),
        rows_kept=len(rows),
        papers_kept=len({row.source_id for row in rows}),
        columns=sorted(
            (
                ColumnTrace(
                    sheet=summary.sheet,
                    column=summary.column,
                    unit=summary.unit,
                    low=summary.low,
                    high=summary.high,
                    values=summary.value_count,
                    studies=summary.study_count,
                    role=roles.get((summary.sheet, summary.column), "other"),
                )
                for summary in lookup.summaries
            ),
            key=lambda column: order[column.role],  # stable: workbook order within a role
        ),
        sheets_without_data=list(lookup.sheets_without_data),
    )


def _search_trace(results: ToolResults, evidence: str) -> SearchTrace:
    passages = []
    for number, hit in enumerate(results.passages, start=1):
        chunk = hit.chunk
        text = " ".join(chunk.text.split())
        passages.append(
            PassageTrace(
                label=f"P{number}",
                paper_id=chunk.paper_id,
                title=chunk.paper_title or chunk.paper_id,
                section=chunk.section,
                kind=chunk.kind,
                pages=list(chunk.pages),
                score=round(float(hit.score), 3),
                preview=text[:PREVIEW_CHARS] + ("…" if len(text) > PREVIEW_CHARS else ""),
                is_in_evidence=f"[P{number}]" in evidence,
            )
        )
    return SearchTrace(query=results.search_query, passages=passages)


def build_trace(prepared: PreparedEvidence) -> ProcessTrace:
    """The Process tab's view of one message: the form, the tools in order and their results.

    Built after each step too, so it shows the tools finished so far and the one running.
    """
    results = prepared.results
    # A fallback search runs after the planned tools, so the order is the order they ran
    tools = [ToolStep(tool=name, seconds=round(sec, 2)) for name, sec in results.seconds.items()]
    return ProcessTrace(
        read=_read_trace(prepared),
        planned=[call.tool for call in prepared.plan.calls],
        tools=tools,
        running=prepared.running,
        is_done=bool(prepared.evidence),
        notes=list(results.notes),
        similar=_similar_trace(results.similar, prepared.plan.profile) if results.similar else None,
        lookup=_lookup_trace(results.lookup, prepared.form) if results.lookup else None,
        search=_search_trace(results, prepared.evidence) if results.search_query else None,
        evidence_chars=len(prepared.evidence),
        form=prepared.form.model_dump(mode="json"),
    )
