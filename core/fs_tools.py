"""Filesystem tool implementations — all paths sandboxed to the active workspace root."""

import itertools
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

_MAX_LIST_ENTRIES = 2_000

# Directories never worth searching/walking — dependency & VCS noise. Dot-dirs
# (.venv, .git, …) are handled separately via the leading-"." check.
_EXCLUDED_DIRS = {"__pycache__", "node_modules"}

from .workspace import safe_path, rel
from .approvals import approval_token


# A whole large file in one result is re-prefilled on every later tool step (hybrid
# models cannot reuse the conversation cache), so a single read of a 3000-line
# module cost two minutes of prefill. Reads return a window; the model asks for more.
READ_MAX_LINES = 400
READ_MAX_CHARS = 24_000


def read_file(path: str, root: Optional[str] = None,
              start_line: int = 1, max_lines: int = READ_MAX_LINES) -> Dict[str, Any]:
    try:
        p = safe_path(path, root)
    except ValueError as e:
        return {"error": str(e)}
    if not p.exists():
        return {"error": f"File not found: {path}"}
    if not p.is_file():
        return {"error": f"Not a file: {path}"}
    text = p.read_text(encoding="utf-8", errors="replace")
    try:
        start = max(1, int(start_line))
        n = max(1, min(int(max_lines), READ_MAX_LINES))
    except (TypeError, ValueError):
        return {"error": "start_line and max_lines must be integers"}
    lines = text.splitlines(keepends=True)
    total = len(lines)
    if start == 1 and total <= n and len(text) <= READ_MAX_CHARS:
        return {"path": rel(p, root), "content": text, "size": len(text)}
    chunk = "".join(lines[start - 1:start - 1 + n])
    if len(chunk) > READ_MAX_CHARS:
        chunk = chunk[:READ_MAX_CHARS]
    shown = chunk.count("\n") + (0 if chunk.endswith("\n") or not chunk else 1)
    end = start - 1 + shown
    out = {"path": rel(p, root), "content": chunk, "size": len(text),
           "start_line": start, "end_line": end, "total_lines": total}
    if end < total:
        out["truncated"] = True
        out["note"] = (f"Showing lines {start}-{end} of {total}. Use search_files to find "
                       f"what you need, or call read_file again with start_line={end + 1}.")
        if start == 1:
            outline = _outline(lines)
            if outline:
                out["outline"] = outline
                out["note"] += (" `outline` lists the file's definitions as 'line: text'; "
                                "call read_file with start_line set to one of those lines to jump there.")
    return out


_DEF_RE = re.compile(
    r"^(?P<indent> *)(?:async\s+def|def|class|func|fn|function|struct|enum|interface|impl|trait|protocol|extension"
    r"|export\s+(?:default\s+)?(?:async\s+)?(?:function|class))\b"
)
OUTLINE_MAX_CHARS = 2_500
OUTLINE_NESTED_FITS_CHARS = 1_500  # include indented defs (methods) only when the whole outline stays this small
OUTLINE_LINE_CHARS = 100


def _evenly(entries: list, budget: int) -> list:
    """Pick entries spread across the whole list until the character budget is spent, so a cut
    never silently drops the END of the file (the part a model most needs to reach)."""
    total = sum(len(e[1]) + 1 for e in entries)
    if total <= budget:
        return list(entries)
    keep = max(1, int(len(entries) * budget / total))
    step = len(entries) / keep
    picked = [entries[int(k * step)] for k in range(keep)]
    if picked[-1] is not entries[-1]:  # the last definition is where a model most often needs to land
        picked[-1] = entries[-1]
    return picked


def _outline(lines: list) -> list:
    """Definition lines of a large file as 'line: text', so a first read of a big file can jump
    straight to the right window instead of paging from the top or guessing a search pattern.

    Language-agnostic by keyword. Kept small on purpose: the outline is prefilled on this step
    and re-read on every later one, and a version listing every method (about 2k tokens on a
    2,400-line file) made questions answerable from the top of the file slower. So it lists
    top-level definitions only, sampled evenly (always keeping the last) when they exceed the
    budget, and adds indented ones only when the whole outline is tiny. File order is kept."""
    top, nested = [], []
    for i, line in enumerate(lines, 1):
        m = _DEF_RE.match(line)
        if not m:
            continue
        entry = (i, f"{i}: {line.strip()[:OUTLINE_LINE_CHARS]}")
        indent = len(m.group("indent"))
        if indent == 0:
            top.append(entry)
        elif indent <= 4:
            nested.append(entry)
    everything = sum(len(e[1]) + 1 for e in top + nested)
    if everything <= OUTLINE_NESTED_FITS_CHARS:
        chosen = top + nested
    else:  # top level only: a class line gets the model to the right window, where the methods are
        chosen = _evenly(top, OUTLINE_MAX_CHARS)
    return [e[1] for e in sorted(chosen)]


def write_file(path: str, content: str, root: Optional[str] = None) -> Dict[str, Any]:
    try:
        p = safe_path(path, root)
    except ValueError as e:
        return {"error": str(e)}
    p.parent.mkdir(parents=True, exist_ok=True)
    existed = p.exists()
    p.write_text(content, encoding="utf-8")
    return {
        "path": rel(p, root),
        "bytes_written": len(content.encode()),
        "action": "updated" if existed else "created",
    }


def list_files(path: str = ".", recursive: bool = False, root: Optional[str] = None) -> Dict[str, Any]:
    try:
        p = safe_path(path, root)
    except ValueError as e:
        return {"error": str(e)}
    if not p.exists():
        return {"error": f"Path not found: {path}"}
    if not p.is_dir():
        return {"error": f"Not a directory: {path}"}
    raw = p.rglob("*") if recursive else p.iterdir()
    # Cap before sorting to avoid materialising huge trees (node_modules, build artefacts).
    capped = list(itertools.islice(raw, _MAX_LIST_ENTRIES + 1))
    truncated = len(capped) > _MAX_LIST_ENTRIES
    entries = []
    for item in sorted(capped[:_MAX_LIST_ENTRIES]):
        if any(part.startswith(".") for part in item.parts[-3:]):
            continue
        entries.append({
            "path": rel(item, root),
            "type": "dir" if item.is_dir() else "file",
            "size": item.stat().st_size if item.is_file() else None,
        })
    return {"path": rel(p, root), "entries": entries, "count": len(entries), "truncated": truncated}


def search_files(pattern: str, path: str = ".", case_sensitive: bool = False, root: Optional[str] = None) -> Dict[str, Any]:
    try:
        p = safe_path(path, root)
    except ValueError as e:
        return {"error": str(e)}
    if not p.exists():
        return {"error": f"Path not found: {path}"}
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(pattern, flags)
    except re.error as e:
        return {"error": f"Invalid pattern: {e}"}
    matches = []
    # A path that names one file searches that file. rglob on a file yields nothing, which
    # used to return an empty result indistinguishable from "no match" and sent the model
    # into a long loop of re-searching a file that did contain the pattern.
    candidates = [p] if p.is_file() else sorted(p.rglob("*"))
    for file_path in candidates:
        if not file_path.is_file():
            continue
        # Skip dependency/VCS dirs (.venv, .git, __pycache__, node_modules) so repo
        # searches return signal, not thousands of vendored matches that blow the cap.
        # An explicitly named file is searched even if it sits under such a dir.
        if file_path != p:
            rel_parts = file_path.relative_to(p).parts
            if any(part.startswith(".") or part in _EXCLUDED_DIRS for part in rel_parts):
                continue
        try:
            for i, line in enumerate(file_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if regex.search(line):
                    matches.append({"file": rel(file_path, root), "line": i, "content": line.strip()[:200]})
                    if len(matches) >= 200:
                        return {"matches": matches, "count": len(matches), "truncated": True}
        except Exception:
            continue
    return {"matches": matches, "count": len(matches), "truncated": False}


def move_file(src: str, dst: str, root: Optional[str] = None) -> Dict[str, Any]:
    try:
        s = safe_path(src, root)
        d = safe_path(dst, root)
    except ValueError as e:
        return {"error": str(e)}
    if not s.exists():
        return {"error": f"Source not found: {src}"}
    d.parent.mkdir(parents=True, exist_ok=True)
    s.rename(d)
    return {"from": rel(s, root), "to": rel(d, root)}


def edit_file(path: str, old_str: str, new_str: str, root: Optional[str] = None) -> Dict[str, Any]:
    try:
        p = safe_path(path, root)
    except ValueError as e:
        return {"error": str(e)}
    if not p.exists():
        return {"error": f"File not found: {path}"}
    if not p.is_file():
        return {"error": f"Not a file: {path}"}
    content = p.read_text(encoding="utf-8", errors="replace")
    count = content.count(old_str)
    if count == 0:
        return {"error": "old_str not found in file — no changes made"}
    if count > 1:
        return {"error": f"old_str matches {count} locations — make it more specific so the edit is unambiguous"}
    updated = content.replace(old_str, new_str, 1)
    p.write_text(updated, encoding="utf-8")
    line_no = content[: content.index(old_str)].count("\n") + 1
    return {"path": rel(p, root), "line": line_no, "action": "edited"}


def delete_file(path: str, confirm: bool = False, root: Optional[str] = None) -> Dict[str, Any]:
    try:
        p = safe_path(path, root)
    except ValueError as e:
        return {"error": str(e)}
    if not p.exists():
        return {"error": f"Not found: {path}"}
    r = rel(p, root)
    if not confirm:
        kind = "directory" if p.is_dir() else "file"
        return {
            "requires_confirmation": True,
            "action": "delete_file",
            "path": r,
            # Token binds to the path the model actually asked for, so approving
            # one deletion does not approve a different one.
            "approval_token": approval_token("delete_file", path),
            "message": (
                f"This will permanently delete {kind} '{r}'. "
                "Relay this to the user for approval. You cannot approve it "
                "yourself — do not retry this deletion."
            ),
        }
    if p.is_dir():
        shutil.rmtree(p)
        return {"deleted": r, "type": "directory"}
    p.unlink()
    return {"deleted": r, "type": "file"}
