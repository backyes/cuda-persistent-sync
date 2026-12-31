"""Zero-GPU pre-evaluation canonical PTX & CUDA IR fingerprint deduplicator.

Synthesizes two survey insights:
1. Meta KernelAgent (`ptx_fingerprint.py`, Ch. 9.2): Strip debug/meta directives and
   densely renumber PTX registers & basic-block labels in first-appearance order to
   collapse pseudo-diverse candidates producing identical GPU instruction streams.
2. Sakana AI ShinkaEvolve (ICLR 2026, Sec. 5 ablation, Ch. 6.1): Cheap pre-eval
   similarity/fingerprint rejection delivers the bulk of sample-efficiency gains without
   paying token overhead for an LLM-as-a-Novelty-Judge.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable, Dict, Optional

from rsi.interface import FingerprintDeduplicatorProtocol


_PTX_STRIP_PREFIXES = (
    ".version",
    ".target",
    ".address_size",
    ".file",
    ".loc",
    ".section .debug",
)
_PTX_REG_RE = re.compile(r"%(rd|rs|fd|r|f|p)\d+\b")
_PTX_LABEL_RE = re.compile(r"\$L__[A-Za-z0-9_]+")
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", flags=re.DOTALL)


def normalize_ptx_text(ptx_text: str) -> str:
    """KernelAgent-style PTX normalization: strip metadata/comments + dense register renumbering."""
    no_block = _BLOCK_COMMENT_RE.sub("", ptx_text)
    cleaned_lines = []
    for raw_line in no_block.splitlines():
        line = _LINE_COMMENT_RE.sub("", raw_line).strip()
        if not line:
            continue
        if any(line.startswith(pref) for pref in _PTX_STRIP_PREFIXES):
            continue
        cleaned_lines.append(line)

    reg_maps: Dict[str, Dict[str, str]] = {}
    label_map: Dict[str, str] = {}

    def _renumber_reg(match: re.Match[str]) -> str:
        full = match.group(0)
        cls = match.group(1)
        table = reg_maps.setdefault(cls, {})
        if full not in table:
            table[full] = f"%{cls}{len(table)}"
        return table[full]

    def _renumber_label(match: re.Match[str]) -> str:
        lbl = match.group(0)
        if lbl not in label_map:
            label_map[lbl] = f"$L{len(label_map)}"
        return label_map[lbl]

    norm_lines = []
    for line in cleaned_lines:
        line = _PTX_REG_RE.sub(_renumber_reg, line)
        line = _PTX_LABEL_RE.sub(_renumber_label, line)
        line = re.sub(r"\s+", " ", line)
        norm_lines.append(line)
    return "\n".join(norm_lines)


def normalize_cuda_source(cuda_source: str) -> str:
    """Strip comments, metadata headers, and whitespace variance from emitted CUDA C++."""
    no_block = _BLOCK_COMMENT_RE.sub("", cuda_source)
    lines = []
    for raw in no_block.splitlines():
        line = _LINE_COMMENT_RE.sub("", raw).strip()
        if not line:
            continue
        lines.append(re.sub(r"\s+", " ", line))
    return "\n".join(lines)


class CanonicalFingerprintDeduplicator(FingerprintDeduplicatorProtocol):
    """Pre-evaluation deduplicator collapsing semantically equivalent candidates at zero eval cost."""

    def __init__(
        self,
        *,
        source_renderer: Optional[Callable[[Any], str]] = None,
        ptx_compiler: Optional[Callable[[Any], Optional[str]]] = None,
    ) -> None:
        self.source_renderer = source_renderer
        self.ptx_compiler = ptx_compiler
        self._seen: Dict[str, str] = {}
        self.total_checked: int = 0
        self.duplicates_rejected: int = 0

    def compute_fingerprint(self, genome: Any) -> str:
        """Compute canonical hash combining PTX (if available) or normalized CUDA + effective semantics."""
        parts: Dict[str, Any] = {}
        canon_genome = genome

        # Canonicalize inactive genes that cannot alter behavior in the chosen paradigm
        if hasattr(genome, "structural_dict"):
            s = dict(genome.structural_dict())
            if s.get("paradigm") != "P3_cdp2_tail":
                s["cdp_epoch_us"] = 50
            if s.get("sm_partition_mode") == "none":
                s["green_ctx_side_sms"] = 0
            if isinstance(s.get("max_inflight_signals"), int) and s["max_inflight_signals"] >= 16:
                s["max_inflight_signals"] = 16
            parts["effective_genes"] = s
            if hasattr(genome, "clone"):
                canon_genome = genome.clone()
                for k, v in s.items():
                    setattr(canon_genome, k, v)

        if self.ptx_compiler is not None:
            ptx = self.ptx_compiler(canon_genome)
            if ptx:
                parts["ptx_sha"] = hashlib.sha256(
                    normalize_ptx_text(ptx).encode("utf-8")
                ).hexdigest()

        if "ptx_sha" not in parts and self.source_renderer is not None:
            src = self.source_renderer(canon_genome)
            parts["cuda_sha"] = hashlib.sha256(
                normalize_cuda_source(src).encode("utf-8")
            ).hexdigest()

        raw = json.dumps(parts, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def is_duplicate(self, fingerprint: str) -> bool:
        self.total_checked += 1
        if fingerprint in self._seen:
            self.duplicates_rejected += 1
            return True
        return False

    def register(self, fingerprint: str, genome_id: str) -> None:
        self._seen.setdefault(fingerprint, genome_id)

    def stats(self) -> Dict[str, int]:
        return {
            "unique_registered": len(self._seen),
            "total_checked": self.total_checked,
            "duplicates_rejected": self.duplicates_rejected,
        }
