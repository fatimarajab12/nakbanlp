"""
Load metadata from tabular data (CSV/Excel) and merge into document/chunk metadata.
Uses: categorized_stories_dominant_ruled.xlsx, Nakba-Annotations_for testing.xlsx
"""

import re
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
TABULAR_DIR = ROOT / "data" / "tabular"

# PDF stem → story_num when number not in filename (e.g. EN)
SOURCE_STEM_TO_STORY: Dict[str, int] = {
    "intro_ar": 1, "intro": 1, "shehabi": 2, "daoud": 3, "jomaa": 4,
    "sukari_a": 5, "sukari_ah": 6, "sukari_al": 5, "abou_naaseh": 7, "taha": 8,
}


def _story_num_from_source(source_file: str) -> Optional[int]:
    """Derive story number (1–8) from PDF filename."""
    if not source_file:
        return None
    stem = Path(source_file).stem.lower()
    m = re.search(r"[_\-](\d+)$", stem)
    if m:
        return int(m.group(1))
    stem_clean = re.sub(r"[\-\s]", "_", stem).replace("-en", "")
    for key, num in SOURCE_STEM_TO_STORY.items():
        if key in stem_clean or stem_clean.startswith(key):
            return num
    return None


def _find_story_column(df) -> Optional[Any]:
    """Find column that holds story number (1–20)."""
    for c in df.columns:
        s = str(c).lower()
        if ("story" in s and ("num" in s or "id" in s or "number" in s)):
            return c
    for c in df.columns:
        try:
            if df[c].dtype in ("int64", "float64"):
                mn, mx = df[c].min(), df[c].max()
                if 1 <= mn <= mx <= 20:
                    return c
        except Exception:
            pass
    return None


def _safe_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and (val != val or val < 1)):
        return ""
    return str(val).strip()


class TabularMetadataStore:
    """Load Excel metadata once; look up by story_num or source_file."""

    def __init__(self, tabular_dir: Optional[Path] = None):
        self.tabular_dir = tabular_dir or TABULAR_DIR
        self._by_story: Dict[int, Dict[str, Any]] = {}
        self._loaded = False

    def load(self) -> "TabularMetadataStore":
        if self._loaded:
            return self
        self._load_excel(self.tabular_dir / "categorized_stories_dominant_ruled.xlsx", prefix="")
        self._load_excel(self.tabular_dir / "Nakba-Annotations_for testing.xlsx", prefix="annot_")
        self._loaded = True
        return self

    def _load_excel(self, path: Path, prefix: str) -> None:
        if not path.exists():
            return
        try:
            import pandas as pd
            df = pd.read_excel(path)
        except Exception:
            return
        story_col = _find_story_column(df)
        if story_col is None:
            return
        for _, row in df.iterrows():
            sn = row.get(story_col)
            if sn is None or (isinstance(sn, float) and (sn != sn or sn < 1)):
                continue
            try:
                story_num = int(sn)
            except (ValueError, TypeError):
                continue
            self._by_story.setdefault(story_num, {})
            for col in df.columns:
                if col == story_col:
                    continue
                val = row[col]
                if val is None or (isinstance(val, float) and val != val):
                    continue
                key = prefix + str(col).strip().lower().replace(" ", "_")[: (50 - len(prefix))]
                if len(key) > len(prefix):
                    self._by_story[story_num][key] = _safe_str(val)

    def get_story_num_from_source(self, source_file: str) -> Optional[int]:
        return _story_num_from_source(source_file)

    def get_metadata_for_source(self, source_file: str) -> Dict[str, Any]:
        """Metadata for this source (includes story_num). Empty if unknown source."""
        sn = self.get_story_num_from_source(source_file)
        if sn is None:
            return {}
        self.load()
        out = {k: v for k, v in (self._by_story.get(sn) or {}).items() if v}
        out["story_num"] = str(sn)
        return out

    def merge_into_document_metadata(self, source_file: str, existing: Dict[str, Any]) -> Dict[str, Any]:
        """Merge tabular metadata into existing; tabular overwrites when key exists."""
        tab = self.get_metadata_for_source(source_file)
        if not tab:
            return dict(existing)
        merged = dict(existing)
        for k, v in tab.items():
            if k != "story_num":
                merged[k] = v
        return merged


_store: Optional[TabularMetadataStore] = None


def get_tabular_store() -> TabularMetadataStore:
    global _store
    if _store is None:
        _store = TabularMetadataStore().load()
    return _store
