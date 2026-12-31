"""Offline checks for the HydraDB graph-expanded retrieval script."""

import importlib.util
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "all_rag_techniques_runnable_scripts", "graph_rag_hydradb.py")


def load_script():
    spec = importlib.util.spec_from_file_location("graph_rag_hydradb", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["graph_rag_hydradb"] = module
    spec.loader.exec_module(module)
    return module


hydradb = load_script()


def test_relation_endpoints_get_mentions_when_entities_list_is_empty():
    fingerprint = hydradb.corpus_fingerprint(["Harborline Logistics stores cargo in Bergen."])
    chunk = {
        "id": hydradb.chunk_node_id(fingerprint, 0),
        "chunk_index": 0,
        "text": "Harborline Logistics stores cargo in Bergen.",
    }
    extractions = [
        {
            "entities": [],
            "relations": [
                {
                    "source": "Harborline Logistics",
                    "predicate": "stores_in",
                    "target": "Bergen",
                }
            ],
        }
    ]
    entities, mentions, related = hydradb.build_graph([chunk], extractions)
    pairs = {(row["src"], row["dst"]) for row in mentions}
    assert (chunk["id"], hydradb.entity_node_id("harborline logistics")) in pairs
    assert (chunk["id"], hydradb.entity_node_id("bergen")) in pairs
    assert len(mentions) == 2
    assert len(related) == 1
    assert {entity["name"] for entity in entities} == {
        "harborline logistics",
        "bergen",
    }


def test_duplicate_entity_and_relation_endpoint_write_one_mention():
    fingerprint = hydradb.corpus_fingerprint(["Bergen is a city."])
    chunk = {
        "id": hydradb.chunk_node_id(fingerprint, 0),
        "chunk_index": 0,
        "text": "Bergen is a city.",
    }
    extractions = [
        {
            "entities": [{"name": "Bergen", "kind": "place"}],
            "relations": [
                {"source": "Bergen", "predicate": "is_a", "target": "city"}
            ],
        }
    ]
    _, mentions, _ = hydradb.build_graph([chunk], extractions)
    bergen = hydradb.entity_node_id("bergen")
    assert mentions.count({"src": chunk["id"], "dst": bergen}) == 1


def test_graph_budget_skips_missing_and_entry_chunks():
    class FakeClient:
        def column(self, cypher, parameters=None):
            if cypher == hydradb.CHUNKS_FOR_ENTITY:
                return {1: [10, 20, 30], 2: [20, 40]}.get(parameters["eid"], [])
            return []

        def rows(self, cypher, parameters=None):
            names = {1: "alpha", 2: "beta"}
            if cypher == hydradb.ENTITY_NAME:
                return [[names.get(parameters["id"])]]
            return []

    chunks_by_id = {
        20: {"id": 20, "chunk_index": 1, "text": "entry"},
        30: {"id": 30, "chunk_index": 2, "text": "graph-a"},
        40: {"id": 40, "chunk_index": 3, "text": "graph-b"},
    }
    picked = hydradb.graph_chunks(
        FakeClient(),
        [1, 2],
        chunks_by_id,
        1,
        exclude_ids={20},
    )
    assert [item["chunk"]["id"] for item in picked] == [30]


def test_edited_corpus_changes_chunk_ids():
    original = hydradb.corpus_fingerprint(hydradb.PARAGRAPHS)
    edited = list(hydradb.PARAGRAPHS)
    edited[-1] = edited[-1].replace("Bergen", "Trondheim")
    changed = hydradb.corpus_fingerprint(edited)
    assert original != changed
    assert hydradb.chunk_node_id(original, 3) != hydradb.chunk_node_id(changed, 3)


def test_self_test_passes():
    assert hydradb.self_test() == 0
