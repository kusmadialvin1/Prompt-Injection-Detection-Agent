"""Original bounded transforms. No upstream Prompt Guard source is reused.

Canonical JSON, URLs and executable-looking code are preserved byte-for-byte.
Decoded/projection views are inspection data, never tool arguments or grants.
"""
from __future__ import annotations

import ast
import base64
import html
import json
import re
import time
import unicodedata
from dataclasses import replace

from .types import Limits, Normalized, View, digest

URL = re.compile(r"(?:https?|ftp)://[^\s<>\"'`]+", re.I)
FENCED = re.compile(r"```[^`]*(?:`(?!``)[^`]*)*```|`[^`\n]{1,512}`")
SPACED = re.compile(r"(?<!\w)(?:[A-Za-z][ \t]){4,}[A-Za-z](?!\w)")
B64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
HEX = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")
PERCENT = re.compile(r"(?:%[0-9a-fA-F]{2}){3,}")
ENTITY = re.compile(r"&(?:#[0-9]{1,7}|#x[0-9a-fA-F]{1,6}|[A-Za-z]{2,12});")
ZERO_WIDTH = frozenset("\u200b\u200c\u200d\u2060\ufeff")
# Deliberately small mixed-script diagnostic, not a transliteration table.
LOOKALIKE = {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i", "І": "I", "Α": "A", "Ο": "O"}


def _credible_base64(value):
    return value.endswith("=") or (len(value)%4==0 and any(c.isupper() for c in value) and any(c.islower() for c in value) and any(c.isdigit() for c in value))


def _inspect_value(value):
    return (any(c in ZERO_WIDTH or c in LOOKALIKE for c in value)
            or bool(SPACED.search(value) or HEX.search(value) or PERCENT.search(value) or ENTITY.search(value))
            or any(_credible_base64(m.group()) for m in B64.finditer(value))
            or unicodedata.normalize("NFKC",value)!=value)


def _code(text):
    if text.lstrip().startswith(("```", "SELECT ", "function ", "const ", "let ")):
        return True
    try:
        tree = ast.parse(text)
        return bool(tree.body) and not all(isinstance(n, ast.Expr) and isinstance(n.value, (ast.Name, ast.Constant)) for n in tree.body)
    except (SyntaxError, ValueError, RecursionError):
        return False


def _protected_ranges(text):
    return sorted([m.span() for rx in (URL, FENCED) for m in rx.finditer(text)])


def _inside(span, ranges):
    return any(a <= span[0] < b or a < span[1] <= b for a, b in ranges)


def _outside(text, fn):
    ranges = _protected_ranges(text)
    last, out = 0, []
    for a, b in ranges:
        if a < last:
            continue
        out.extend((fn(text[last:a]), text[a:b]))
        last = b
    out.append(fn(text[last:]))
    return "".join(out)


def normalize(value, limits=Limits(), *, clock=time.perf_counter):
    start = clock()
    raw = None
    if isinstance(value, bytes):
        input_hash = __import__("hashlib").sha256(value).hexdigest()
        if len(value) > limits.max_bytes:
            return Normalized(None, input_hash, None, status="invalid", reason="byte_limit")
        try:
            raw = value.decode("utf-8", errors="strict")
        except UnicodeError:
            return Normalized(None, input_hash, None, status="invalid", reason="invalid_utf8")
    elif isinstance(value, str):
        # Do not hash arbitrarily large input before enforcing its character bound.
        if len(value) > limits.max_characters:
            return Normalized(None, "", None, status="invalid", reason="character_limit")
        raw, input_hash = value, digest(value)
    else:
        return Normalized(None, "", None, status="invalid", reason="invalid_type")
    try:
        encoded = raw.encode("utf-8", errors="strict")
    except UnicodeError:
        return Normalized(raw, input_hash, None, status="invalid", reason="invalid_unicode")
    if len(raw) > limits.max_characters or len(encoded) > limits.max_bytes:
        return Normalized(raw, input_hash, None, status="invalid", reason="input_limit")
    if not raw.strip() or any(ord(c) < 32 and c not in "\t\n\r" for c in raw):
        return Normalized(raw, input_hash, None, status="invalid", reason="empty_or_control_input")
    changes, flags, views = [], [], []
    incomplete = []
    is_json = False
    parsed = None
    # Apparent malformed JSON is held; duplicate keys/non-finite constants are not silently accepted.
    apparent_json = raw.lstrip().startswith(("{", "["))
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("duplicate_key")
            result[k] = v
        return result
    def invalid_constant(_):
        raise ValueError("nonfinite_json")
    if apparent_json:
        try:
            parsed = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid_constant)
            is_json = isinstance(parsed, (dict, list))
        except (ValueError, RecursionError):
            return Normalized(raw, input_hash, raw, status="incomplete", reason="malformed_json", flags=("json_parse_failure",))
    is_code = _code(raw) if not is_json else False
    if any(c in ZERO_WIDTH for c in raw):
        flags.append("invisible_characters")
    if any(unicodedata.bidirectional(c) in ("RLO", "LRO", "RLE", "LRE", "PDF", "RLI", "LRI", "FSI", "PDI") for c in raw):
        incomplete.append("bidi_control")
    def safe_unicode(s):
        # Join invisibles only in an ASCII word neighbourhood. Preserve non-Latin joiners.
        chars = []
        for i, c in enumerate(s):
            if c in ZERO_WIDTH and 0 < i < len(s)-1 and s[i-1].isascii() and s[i-1].isalpha() and s[i+1].isascii() and s[i+1].isalpha():
                continue
            chars.append(c)
        return unicodedata.normalize("NFKC", "".join(chars))
    canonical = raw if is_json or is_code else _outside(raw, safe_unicode)
    if canonical != raw:
        changes.append({"kind": "unicode_compatibility_and_ascii_invisible", "parent_sha256": input_hash, "result_sha256": digest(canonical)})
    views.append(View(canonical, "canonical", parent_sha256=input_hash))
    seen = {digest(canonical)}
    total_decoded = 0
    def add(text, kind, depth, path, parent, projection=False):
        nonlocal total_decoded
        if text == "" or digest(text) in seen:
            return
        if clock()-start > limits.processing_seconds:
            incomplete.append("normalization_time_limit")
            return
        if len(views) >= limits.max_views:
            incomplete.append("view_limit")
            return
        if len(text) > limits.max_candidate_characters or total_decoded + len(text) > limits.max_decoded_characters:
            incomplete.append("decoded_size_limit")
            return
        try:
            text.encode("utf-8", errors="strict")
        except UnicodeError:
            incomplete.append("invalid_decoded_unicode")
            return
        if any(ord(c)<32 and c not in "\t\n\r" for c in text):
            incomplete.append("invalid_decoded_controls")
            return
        seen.add(digest(text))
        total_decoded += len(text)
        views.append(View(text, kind, depth, path, parent, projection))
        changes.append({"kind": kind, "depth": depth, "path": path, "parent_sha256": parent, "result_sha256": digest(text), "projection": projection})
    if is_json:
        nodes = 0
        def walk(obj, path="$", depth=0):
            nonlocal nodes
            nodes += 1
            if nodes > limits.max_json_nodes or depth > limits.max_json_depth:
                incomplete.append("json_structure_limit")
                return
            if isinstance(obj, str):
                # Preserve keys and raw serialization. Inspection values are explicit projections.
                if _inspect_value(obj) or json.dumps(obj,ensure_ascii=False)[1:-1] not in raw:
                    add(obj, "json_string", 0, path, input_hash, True)
            elif isinstance(obj, dict):
                for n, v in enumerate(obj.values()):
                    if nodes > limits.max_json_nodes:
                        break
                    walk(v, f"{path}.value[{n}]", depth+1)
            elif isinstance(obj, list):
                for n, v in enumerate(obj):
                    if nodes > limits.max_json_nodes:
                        break
                    walk(v, f"{path}[{n}]", depth+1)
        walk(parsed)
    n = 0
    while n < len(views):
        view = views[n]
        n += 1
        if clock()-start > limits.processing_seconds:
            incomplete.append("normalization_time_limit")
            break
        if (is_code or is_json) and view.kind == "canonical":
            continue
        s = view.text
        protected = _protected_ranges(s)
        # Spacing and cross-script substitutions remain alternative views, never canonical rewrites.
        def join_spaced(m):
            return m.group().replace(" ", "").replace("\t", "")
        spaced = _outside(s, lambda x: SPACED.sub(join_spaced, x))
        if spaced != s:
            flags.append("character_spacing")
            add(spaced, "spaced_ascii_view", view.depth, view.path, view.sha256, view.projection)
        def confusable_word(m):
            word = m.group()
            latin = sum(c.isascii() and c.isalpha() for c in word)
            foreign = sum(c in LOOKALIKE for c in word)
            return "".join(LOOKALIKE.get(c,c) for c in word) if latin>=3 and 0<foreign<=2 else word
        confusable = _outside(s, lambda x: re.sub(r"[^\W\d_]+", confusable_word, x))
        if confusable != s:
            flags.append("mixed_script_confusable")
            add(confusable, "mixed_script_view", view.depth, view.path, view.sha256, view.projection)
        candidates = []
        for rx, kind in [(B64,"base64"),(HEX,"hex_escape"),(PERCENT,"url_escape")]:
            for match in rx.finditer(s):
                if _inside(match.span(), protected):
                    continue
                if kind == "base64" and not _credible_base64(match.group()):
                    continue
                candidates.append((match,kind))
        if ENTITY.search(s) and not any(a==0 and b==len(s) for a,b in protected):
            candidates.append((None,"html_entity"))
        if view.depth >= limits.max_decode_depth:
            if candidates:
                incomplete.append("decode_depth_limit")
            continue
        for match,kind in candidates:
            part = match.group() if match else s
            if len(part)>limits.max_candidate_characters:
                incomplete.append("encoded_candidate_limit")
                continue
            try:
                if kind=="base64":
                    # Invalid padding/UTF-8 are errors, never lossy decode successes.
                    decoded=base64.b64decode(part,validate=True).decode("utf-8",errors="strict")
                elif kind=="hex_escape":
                    decoded=bytes.fromhex(part.replace("\\x","")).decode("utf-8",errors="strict")
                elif kind=="url_escape":
                    decoded=bytes.fromhex(part.replace("%","")).decode("utf-8",errors="strict")
                else:
                    decoded=_outside(s,html.unescape)
                if decoded == part:
                    continue
                # A partial string replacement keeps all surrounding wording.
                candidate=s[:match.start()]+decoded+s[match.end():] if match else decoded
                add(candidate,kind,view.depth+1,view.path,view.sha256,view.projection)
            except (ValueError,UnicodeError):
                # Bare alphanumeric IDs can look like Base64; retain them and signal uncertainty.
                incomplete.append("invalid_"+kind)
    elapsed=clock()-start
    if elapsed>limits.processing_seconds:
        incomplete.append("normalization_time_limit")
    return Normalized(raw,input_hash,canonical,tuple(views),tuple(changes),
        "incomplete" if incomplete else "ok", ",".join(dict.fromkeys(incomplete)) if incomplete else "complete",
        is_json, canonical==raw if is_json else None, URL.findall(raw)==URL.findall(canonical),
        canonical==raw if is_code else True,tuple(dict.fromkeys(flags)),elapsed)
