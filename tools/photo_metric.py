"""Kaggle metric of the photo competition ("Find and locate"): average precision of reported people.

Self-contained (numpy + pandas): paste into the Kaggle metric notebook as is.

A submission has one row per flight: ``flight_id,reports`` where ``reports`` lists the people found in that
flight as ``confidence north east`` triples separated by ';' (NED metres, the same frame as poses.csv), e.g.
``0.93 -212.4 331.0; 0.41 -260.0 300.5``; ``nobody`` when no one was found (Kaggle rejects empty cells; an
empty string also counts as nobody).

Scoring, like VIVID 2's own report matching: all reports of all flights are ranked by confidence; going down
the list, a report within MATCH_M metres (horizontal) of a person of its flight who is not matched yet is a hit,
otherwise a false alarm (a second report of the same person is a false alarm too). Reports near a person who
is never clearly visible in the flight's photos (``dontcare``) are ignored. The score is the average precision
(area under the precision-recall curve, all points interpolated), 0-1.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

MATCH_M = 8.0
MAX_REPORTS_PER_FLIGHT = 50


class ParticipantVisibleError(Exception):
    pass


NOBODY = "nobody"  # the reports of a flight where no one was found (Kaggle refuses empty cells)


def parse_reports(text, flight_id: str):
    if not isinstance(text, str) or text.strip().lower() in ("", NOBODY):
        return []
    out = []
    for k, part in enumerate(p for p in text.split(";") if p.strip()):
        tok = part.split()
        if len(tok) != 3:
            raise ParticipantVisibleError(f"flight {flight_id}, report {k + 1}: expected 'confidence north east'")
        try:
            c, n, e = (float(t) for t in tok)
        except ValueError:
            raise ParticipantVisibleError(f"flight {flight_id}, report {k + 1}: not numbers") from None
        if not all(np.isfinite([c, n, e])):
            raise ParticipantVisibleError(f"flight {flight_id}, report {k + 1}: not a finite number")
        out.append((c, n, e))
    if len(out) > MAX_REPORTS_PER_FLIGHT:
        raise ParticipantVisibleError(f"flight {flight_id}: more than {MAX_REPORTS_PER_FLIGHT} reports")
    return out


def average_precision(hits: np.ndarray, n_pos: int) -> float:
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(hits)
    fp = np.cumsum(~hits)
    recall = tp / n_pos
    precision = tp / np.maximum(tp + fp, 1)
    # all-point interpolation (VOC 2010+)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    """Average precision (0-1) of the reported people, over all flights.

    ``solution``: one row per flight, with ``people`` and ``dontcare`` (JSON lists of [north, east] in metres).
    ``submission``: ``flight_id,reports``, where ``reports`` is "confidence north east; ..." or "nobody".
    A report within 8 m of a person of its flight who is not matched yet is a hit, anything else a false
    alarm; reports near a "dontcare" person are ignored. A report that cannot be read fails the submission,
    with its flight and the reason.

    >>> sol = pd.DataFrame({"flight_id": ["F1"], "people": ["[[0, 0], [100, 0]]"], "dontcare": ["[]"]})
    >>> sub = pd.DataFrame({"flight_id": ["F1"], "reports": ["0.9 1 1; 0.8 50 50; 0.5 100 3"]})
    >>> round(score(sol, sub, "flight_id"), 3)
    0.833
    >>> score(sol, pd.DataFrame({"flight_id": ["F1"], "reports": ["nobody"]}), "flight_id")
    0.0
    """
    if "reports" not in submission.columns:
        raise ParticipantVisibleError("the submission needs the columns flight_id,reports")
    subs = dict(zip(submission[row_id_column_name].astype(str), submission["reports"]))
    people, dontcare, reports = {}, {}, []
    for fid, ppl, dc in zip(solution[row_id_column_name].astype(str), solution["people"], solution["dontcare"]):
        people[fid] = np.asarray(json.loads(ppl), float).reshape(-1, 2)
        dontcare[fid] = np.asarray(json.loads(dc), float).reshape(-1, 2)
        for c, n, e in parse_reports(subs.get(fid), fid):
            reports.append((c, fid, n, e))
    reports.sort(key=lambda r: -r[0])
    matched = {fid: np.zeros(len(p), bool) for fid, p in people.items()}
    hits = []
    for c, fid, n, e in reports:
        p = people[fid]
        if len(p):
            d = np.hypot(p[:, 0] - n, p[:, 1] - e)
            d[matched[fid]] = np.inf
            k = int(np.argmin(d))
            if d[k] <= MATCH_M:
                matched[fid][k] = True
                hits.append(True)
                continue
        dc = dontcare[fid]
        if len(dc) and np.hypot(dc[:, 0] - n, dc[:, 1] - e).min() <= MATCH_M:
            continue  # near someone the photos never show clearly: ignored
        hits.append(False)
    n_pos = int(sum(len(p) for p in people.values()))
    return average_precision(np.asarray(hits, bool), n_pos)


# Kaggle's metric check reads score's annotations and wants the types themselves; "from __future__ import
# annotations" above would leave them as text ("float").
score.__annotations__ = {"solution": pd.DataFrame, "submission": pd.DataFrame, "row_id_column_name": str,
                         "return": float}
