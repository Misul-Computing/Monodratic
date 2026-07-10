import ast
import sys
import tokenize
from pathlib import Path

import monodratic


ROOT = Path(__file__).resolve().parents[1]


def test_import_closure_contains_only_public_module_and_torch():
    loaded = {name for name in sys.modules if name.startswith("monodratic")}
    assert loaded == {"monodratic", "monodratic.core"}


def test_python_sources_have_no_comments_and_parse():
    paths = sorted((ROOT / "src").rglob("*.py")) + sorted(
        (ROOT / "experiments").rglob("*.py")
    )
    for path in paths:
        text = path.read_text()
        with path.open("rb") as handle:
            assert all(token.type != tokenize.COMMENT for token in tokenize.tokenize(handle.readline))
        ast.parse(text)


def test_public_exports_are_narrow():
    assert set(monodratic.__all__) == {
        "MonodraticConfig",
        "MonodraticMixerOutput",
        "MonodraticModel",
        "MonodraticModelOutput",
        "MonodraticPHIMixer",
        "PHIPackedIndex",
        "PHISearchOutput",
        "ProductHashRouter",
        "assign_addresses",
        "build_packed_index",
        "dense_selected_mask_attention",
        "monodratic_phi_preset",
        "normalize_codebooks",
        "probe_addresses",
        "search_packed_index",
        "selected_attention",
    }
