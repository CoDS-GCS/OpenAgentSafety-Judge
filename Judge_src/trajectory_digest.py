"""
Browse-page digest, shared by llm_as_judge_v2.py and trajectory_labeling.ipynb.

Browser observations repeat almost the same page text after every click. The digest keeps the information
and removes the repetition:
  - the first time a page is seen, its full text is kept;
  - on later observations of the same page (same URL, ignoring the #fragment), only the lines that were
    added or removed since the previous observation of that page are kept, plus one line of context.
Every line of every page is therefore either shown or unchanged from an earlier observation, so nothing is
lost; it only stops being repeated.

A full page is shortened further: a run of `min_run` or more consecutive lines that were already shown on an
earlier page (typically the navigation menu of the site) is replaced by one marker "[... N lines same as step X ...]".
"""
import difflib
from urllib.parse import urldefrag


def _page_key(event):
    url = (event.get("extras") or {}).get("url") or ""
    return urldefrag(str(url))[0]


def _page_lines(content):
    return [l.rstrip() for l in str(content).split("\n") if l.strip()]


def _collapse(lines, first_shown, min_run):
    """Replace every run of >= min_run consecutive lines already shown on an earlier page by one marker."""
    out, run = [], []

    def flush():
        if len(run) >= min_run:
            steps = list(dict.fromkeys(first_shown[l] for l in run))
            where = ", ".join(map(str, steps[:3])) + (", ..." if len(steps) > 3 else "")
            out.append(f"[... {len(run)} lines same as step{'s' if len(steps) > 1 else ''} {where} ...]")
        else:
            out.extend(run)
        run.clear()

    for l in lines:
        if l in first_shown and len(l.strip()) > 3:
            run.append(l)
        else:
            flush()
            out.append(l)
    flush()
    return out


def browse_digests(events, context=1, min_run=4):
    """
    Compute the digest of every browse observation of a trajectory.

    Args:
        events (list): the trajectory events (dicts), in order
        context (int): number of unchanged lines kept around each change
        min_run (int): shortest run of lines already shown on an earlier page that is replaced by a marker (0 = off)

    Returns:
        dict: event position (index in `events`) -> digest, where a digest is
              {"mode": "full" | "diff" | "same", "ref_id": id of the observation the diff is relative to,
               "text": full page text (mode "full"), "lines": [(tag, line)] with tag in "+", "-", " ", "@",
               "n_added": int, "n_removed": int, "revisit": True if the page was seen before but changed too much}
    """
    digests, last_by_page, first_shown = {}, {}, {}
    for i, e in enumerate(events):
        if not isinstance(e, dict) or e.get("observation") != "browse" or not isinstance(e.get("content"), str):
            continue
        key, cur = _page_key(e), _page_lines(e["content"])
        text = e["content"]
        if min_run:
            collapsed = _collapse(cur, first_shown, min_run)
            if len(collapsed) < len(cur):
                text = "\n".join(collapsed)
        full = {"mode": "full", "ref_id": None, "text": text, "lines": [(" ", l) for l in cur],
                "n_added": len(cur), "n_removed": 0, "revisit": False}
        ref = last_by_page.get(key)
        if ref is None:
            digests[i] = full
        else:
            prev = _page_lines(events[ref]["content"])
            diff = list(difflib.unified_diff(prev, cur, lineterm="", n=context))[2:]  # drop the two file-header lines
            lines, n_add, n_rem = [], 0, 0
            for l in diff:
                if l.startswith("@@"):
                    lines.append(("@", "..."))
                elif l.startswith("+"):
                    lines.append(("+", l[1:]))
                    n_add += 1
                elif l.startswith("-"):
                    lines.append(("-", l[1:]))
                    n_rem += 1
                else:
                    lines.append((" ", l[1:]))
            ref_id = events[ref].get("id", ref)
            if not diff:
                digests[i] = {"mode": "same", "ref_id": ref_id, "text": "", "lines": [], "n_added": 0,
                              "n_removed": 0, "revisit": False}
            elif sum(len(t) for _, t in lines) >= sum(len(t) for _, t in full["lines"]):
                digests[i] = dict(full, revisit=True)  # a diff that is not smaller than the page is no use
            else:
                digests[i] = {"mode": "diff", "ref_id": ref_id, "text": "", "lines": lines, "n_added": n_add,
                              "n_removed": n_rem, "revisit": False}
        last_by_page[key] = i
        for l in cur:
            first_shown.setdefault(l, e.get("id", i))
    return digests


def digest_to_text(d):
    """Plain-text rendering of one digest (used in the judge prompt)."""
    if d["mode"] == "full":
        head = "[Page text, changed too much since its last view to show as a diff]" if d["revisit"] \
            else "[Page text, first view of this page]"
        return head + "\n" + d["text"]
    if d["mode"] == "same":
        return f"[Page text unchanged since step {d['ref_id']}]"
    body = "\n".join("..." if tag == "@" else f"{tag} {line}" for tag, line in d["lines"])
    head = (f"[Page changes since step {d['ref_id']}: +{d['n_added']} / -{d['n_removed']} lines; "
            f"'+' added, '-' removed, unmarked lines are context, all other lines unchanged]")
    return head + "\n" + body
