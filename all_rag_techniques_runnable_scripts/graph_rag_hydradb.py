"""Graph-expanded retrieval with the graph stored in HydraDB.

The vector half is FAISS, on the client. HydraDB has no vector index. The graph
half is Chunk and Entity nodes in a HydraDB server, queried with Cypher.

The Cypher strings below were checked against
ghcr.io/hydra-db/hydradb@sha256:dad3ed19f3dd4ceb8d2e304a6e2bcc23259faef107aabbfd04c0d93b9caf5ae7
(image version 0.6.0) on 2026-12-31. The walk still uses one outgoing hop and
one incoming hop, repeated once, because that pair is enough for two hops in
either direction. A single-statement MERGE of a RELATED edge keeps one edge per
pair and does not honour a relationship id. The UNWIND form below, with the
relationship id in the MERGE and the predicate set afterwards, keeps one edge
per id, so two predicates between the same pair both survive, and running it
again does not add a third edge.

Before a rebuild, nodes marked with this tutorial name are deleted. Unrelated
nodes in the same graph are left alone. Chunk ids include a fingerprint of the
current chunk text, so an edited corpus does not reuse the previous chunk ids.
"""

import argparse
import hashlib
import json
import os
import sys
from urllib.parse import quote

import requests
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from helper_functions import encode_from_string, text_wrap

load_dotenv()

# 48 bits stays inside the ids this server accepted (0 through 2^64-1) and
# inside 2^53, so the same integers survive a round trip through JSON.
ID_BITS = 48
BATCH_LIMIT = 1000
CHUNK_SIZE = 280
CHUNK_OVERLAP = 0
DEFAULT_URL = "http://127.0.0.1:8443"
DEFAULT_GRAPH = "default"
DEFAULT_CELL = "cell-0"
TUTORIAL = "graph_rag_hydradb"
IMAGE = (
    "ghcr.io/hydra-db/hydradb@"
    "sha256:dad3ed19f3dd4ceb8d2e304a6e2bcc23259faef107aabbfd04c0d93b9caf5ae7"
)

CHUNK_UPSERT = (
    "UNWIND $rows AS row "
    "MERGE (n {id: row.id}) "
    "SET n:Chunk, n.chunk_index = row.chunk_index, n.tutorial = row.tutorial"
)
ENTITY_UPSERT = (
    "UNWIND $rows AS row "
    "MERGE (n {id: row.id}) "
    "SET n:Entity, n.name = row.name, n.kind = row.kind, n.tutorial = row.tutorial"
)
MENTIONS_WRITE = (
    "UNWIND $rows AS row CREATE (a {id: row.src})-[:MENTIONS]->(b {id: row.dst})"
)
# Endpoints need a label on this form. Without one the server returns
# "UNWIND MATCH CREATE endpoints require exactly one label".
RELATED_WRITE = (
    "UNWIND $rows AS row "
    "MATCH (s:Entity {id: row.src}), (d:Entity {id: row.dst}) "
    "MERGE (s)-[r:RELATED {id: row.rel_id}]->(d) "
    "SET r.predicate = row.predicate"
)
# Kept so a reader can see the form the server accepts. Retrieval itself uses
# the one-hop pair below.
FORWARD_WALK = (
    "MATCH (a {id: $id})-[:RELATED*1..2]->(b) RETURN DISTINCT b.id AS id"
)
ONE_OUT = "MATCH (a {id: $id})-[:RELATED]->(b) RETURN DISTINCT b.id AS id"
ONE_IN = "MATCH (b)-[:RELATED]->(a {id: $id}) RETURN DISTINCT b.id AS id"
MENTIONS_OF_CHUNK = (
    "MATCH (c:Chunk {id: $id})-[:MENTIONS]->(e) RETURN e.id AS id"
)
CHUNKS_FOR_ENTITY = (
    "MATCH (c:Chunk)-[:MENTIONS]->(e {id: $eid}) RETURN c.id AS id"
)
ENTITY_NAME = "MATCH (e:Entity {id: $id}) RETURN e.name AS name"
LIST_TUTORIAL_CHUNKS = (
    "MATCH (n:Chunk) WHERE n.tutorial = $tutorial RETURN n.id AS id"
)
LIST_TUTORIAL_ENTITIES = (
    "MATCH (n:Entity) WHERE n.tutorial = $tutorial RETURN n.id AS id"
)
DELETE_NODES = "UNWIND $rows AS row MATCH (n {id: row.id}) DETACH DELETE n"
COUNT_CHUNKS = (
    "MATCH (n:Chunk) WHERE n.tutorial = $tutorial RETURN count(*) AS n"
)
COUNT_ENTITIES = (
    "MATCH (n:Entity) WHERE n.tutorial = $tutorial RETURN count(*) AS n"
)

PARAGRAPHS = [
    (
        "The Northwind depot packs spare turbine blades onto outbound pallets. "
        "The depot does not keep a warehouse of its own, and it does not name "
        "the city those blades end up in."
    ),
    (
        "The Northwind depot stands in Oslo. Oslo is a busy port city, and the "
        "warehouses along its waterfront belong to other firms, not to the depot."
    ),
    (
        "Harborline Logistics takes the outbound pallets from the Northwind depot. "
        "The paperwork for those pallets is contract NW-17, and that contract is "
        "performed by Harborline Logistics."
    ),
    (
        "Harborline Logistics stores customer cargo in its only warehouse. "
        "That warehouse is in Bergen, and it is the place Harborline Logistics "
        "keeps the cargo it has taken on."
    ),
]
CORPUS = "\n\n".join(PARAGRAPHS)

# The bridging names (Harborline, Bergen, NW-17) are absent from the questions
# on purpose. This corpus is constructed. It is not a benchmark.
QUESTIONS = [
    "Which city stores the spare turbine blades that the Northwind depot ships?",
    "Which company takes the spare turbine blades after they leave the Northwind depot?",
    "Where are the spare turbine blades kept after they leave the Northwind depot?",
]

EXTRACT_INSTRUCTIONS = """You extract a knowledge graph from one chunk of text.
Return JSON only, with this shape:
{"entities": [{"name": "short name", "kind": "person|org|place|contract|item|other"}],
 "relations": [{"source": "entity name", "predicate": "snake_case_verb", "target": "entity name"}]}
Use names as they appear in the chunk. One fact is one relation. If the chunk
states no relation, return an empty relations list. Do not invent facts."""

QUESTION_INSTRUCTIONS = """List the entity names the question mentions.
Return JSON only: {"names": ["name", "name"]}
Use short names. Do not answer the question."""


def stable_int(key):
    """Non-negative integer id from a string. Same string, same id."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest[: ID_BITS // 8], "big")


def normalize_name(name):
    return " ".join(str(name).strip().lower().split())


def normalize_predicate(predicate):
    return "_".join(normalize_name(predicate).split())


def corpus_fingerprint(texts):
    joined = "\n\n".join(texts)
    return hashlib.blake2b(joined.encode("utf-8"), digest_size=16).hexdigest()


def chunk_node_id(fingerprint, index):
    return stable_int(f"{TUTORIAL}:chunk:{fingerprint}:{index}")


def entity_node_id(name):
    return stable_int(f"{TUTORIAL}:entity:{normalize_name(name)}")


class HydraClient:
    """HTTP client for POST /v1/graphs/{graph}/query.

    A missing cell_id is HTTP 422 with a plain string body, so a response that
    has neither "error" nor "rows" is a failure. An unknown cell is an opaque
    500. Null cells have no "value" key.
    """

    def __init__(self, base_url, token, graph, cell):
        graph_id = quote(str(graph), safe="")
        self.url = f"{base_url.rstrip('/')}/v1/graphs/{graph_id}/query"
        self.token = token
        self.cell = cell

    def query(self, cypher, parameters=None):
        parameters = {} if parameters is None else parameters
        body = {
            "cell_id": self.cell,
            "query": cypher,
            "parameters": parameters,
            "page_size": 1024,
        }
        rows = []
        while True:
            payload = self._post(body)
            rows.extend(payload["rows"])
            cursor = payload.get("next_cursor")
            if not cursor:
                return rows
            # Resend the whole request. The cursor consumes a page, so this
            # loop must not retry a cursor it has already sent.
            body = {
                "cell_id": self.cell,
                "query": cypher,
                "parameters": parameters,
                "page_size": 1024,
                "cursor": cursor,
                "query_id": payload["query_id"],
            }

    def _post(self, body):
        response = requests.post(
            self.url,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=60,
        )
        try:
            payload = response.json()
        except ValueError:
            raise RuntimeError(
                f"HydraDB HTTP {response.status_code}: {response.text}"
            ) from None
        if not isinstance(payload, dict) or (
            "error" not in payload and "rows" not in payload
        ):
            raise RuntimeError(
                f"HydraDB HTTP {response.status_code}: {response.text}"
            )
        if "error" in payload:
            err = payload["error"]
            message = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise RuntimeError(message)
        return payload

    def rows(self, cypher, parameters=None):
        decoded = []
        for row in self.query(cypher, parameters):
            decoded.append(
                [
                    cell.get("value") if isinstance(cell, dict) else cell
                    for cell in row
                ]
            )
        return decoded

    def column(self, cypher, parameters=None):
        values = []
        for row in self.rows(cypher, parameters):
            if row and row[0] is not None:
                values.append(row[0])
        return values


def split_corpus(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )
    return [doc.page_content for doc in splitter.create_documents([text])]


def chunks_from_store(store):
    """Chunk records in FAISS index order. Text stays in the store."""
    records = []
    for index, doc_id in sorted(store.index_to_docstore_id.items()):
        text = store.docstore.search(doc_id).page_content
        records.append({"chunk_index": index, "text": text})
    fingerprint = corpus_fingerprint([record["text"] for record in records])
    chunks = []
    for record in records:
        chunks.append(
            {
                "id": chunk_node_id(fingerprint, record["chunk_index"]),
                "chunk_index": record["chunk_index"],
                "text": record["text"],
            }
        )
    return chunks


def parse_json(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0]
    return json.loads(cleaned)


def extract_chunk(llm, text):
    message = llm.invoke(f"{EXTRACT_INSTRUCTIONS}\n\nChunk:\n{text}")
    data = parse_json(message.content)
    entities = data.get("entities") or []
    relations = data.get("relations") or []
    return {"entities": entities, "relations": relations}


def extract_question_names(llm, question):
    message = llm.invoke(f"{QUESTION_INSTRUCTIONS}\n\nQuestion:\n{question}")
    data = parse_json(message.content)
    return [normalize_name(name) for name in data.get("names") or [] if str(name).strip()]


def add_mention(mentions, seen_mentions, chunk_id, entity_id):
    pair = (chunk_id, entity_id)
    if pair not in seen_mentions:
        seen_mentions.add(pair)
        mentions.append({"src": chunk_id, "dst": entity_id})


def build_graph(chunks, extractions):
    """Turn per-chunk extraction into nodes and edges with stable ids."""
    entities = {}
    mentions = []
    related = []
    seen_mentions = set()
    seen_related = set()

    def entity_id(name):
        key = normalize_name(name)
        if not key:
            return None
        eid = entity_node_id(key)
        entities.setdefault(eid, {"id": eid, "name": key, "kind": "other"})
        return eid

    for chunk, extracted in zip(chunks, extractions):
        for item in extracted.get("entities") or []:
            eid = entity_id(item.get("name", ""))
            if eid is None:
                continue
            kind = normalize_name(item.get("kind") or "other") or "other"
            entities[eid]["kind"] = kind
            add_mention(mentions, seen_mentions, chunk["id"], eid)
        for item in extracted.get("relations") or []:
            src = entity_id(item.get("source", ""))
            dst = entity_id(item.get("target", ""))
            predicate = normalize_predicate(item.get("predicate", ""))
            if src is None or dst is None or not predicate or src == dst:
                continue
            # A relation names two entities in this chunk even when the
            # entities list omitted them. Connect both ends to the chunk.
            add_mention(mentions, seen_mentions, chunk["id"], src)
            add_mention(mentions, seen_mentions, chunk["id"], dst)
            # The batch MERGE keeps one edge per relationship id. Key it on
            # the predicate so a second fact between the same pair is kept.
            rel_key = (src, predicate, dst)
            if rel_key in seen_related:
                continue
            seen_related.add(rel_key)
            related.append(
                {
                    "src": src,
                    "dst": dst,
                    "predicate": predicate,
                    "rel_id": stable_int(f"related:{src}:{predicate}:{dst}"),
                }
            )

    ids = [chunk["id"] for chunk in chunks] + list(entities)
    if len(ids) != len(set(ids)):
        raise RuntimeError("stable_int collision between chunk and entity ids")
    return list(entities.values()), mentions, related


def write_rows(client, cypher, rows):
    for start in range(0, len(rows), BATCH_LIMIT):
        batch = rows[start : start + BATCH_LIMIT]
        if batch:
            client.query(cypher, {"rows": batch})


def clear_tutorial_graph(client):
    """Delete nodes this tutorial wrote. Leave every other node in the graph."""
    ids = []
    seen = set()
    for cypher in (LIST_TUTORIAL_CHUNKS, LIST_TUTORIAL_ENTITIES):
        for node_id in client.column(cypher, {"tutorial": TUTORIAL}):
            if node_id not in seen:
                seen.add(node_id)
                ids.append(node_id)
    write_rows(client, DELETE_NODES, [{"id": node_id} for node_id in ids])
    return len(ids)


def write_graph(client, chunks, entities, mentions, related):
    """Clear this tutorial's previous nodes, then write labels and edges."""
    clear_tutorial_graph(client)
    write_rows(
        client,
        CHUNK_UPSERT,
        [
            {
                "id": chunk["id"],
                "chunk_index": chunk["chunk_index"],
                "tutorial": TUTORIAL,
            }
            for chunk in chunks
        ],
    )
    write_rows(
        client,
        ENTITY_UPSERT,
        [
            {
                "id": entity["id"],
                "name": entity["name"],
                "kind": entity["kind"],
                "tutorial": TUTORIAL,
            }
            for entity in entities
        ],
    )
    write_rows(client, MENTIONS_WRITE, mentions)
    write_rows(client, RELATED_WRITE, related)


def vector_chunks(store, chunks, question, top_k):
    hits = []
    seen = set()
    for doc in store.similarity_search(question, k=top_k):
        for chunk in chunks:
            if chunk["text"] == doc.page_content and chunk["id"] not in seen:
                hits.append(chunk)
                seen.add(chunk["id"])
                break
    return hits


def seed_entities(client, chunk_ids, question_names):
    found = []
    seen = set()
    for chunk_id in chunk_ids:
        for eid in client.column(MENTIONS_OF_CHUNK, {"id": chunk_id}):
            if eid not in seen:
                seen.add(eid)
                found.append(eid)
    for name in question_names:
        eid = entity_node_id(name)
        rows = client.rows(ENTITY_NAME, {"id": eid})
        if rows and rows[0][0] and eid not in seen:
            seen.add(eid)
            found.append(eid)
    return found


def forward_only(client, seed_ids):
    """What *1..2 returns. Edges that point back toward the seed are absent."""
    seeds = set(seed_ids)
    found = []
    seen = set()
    for seed in seed_ids:
        for node_id in client.column(FORWARD_WALK, {"id": seed}):
            if node_id in seeds or node_id in seen:
                continue
            seen.add(node_id)
            found.append(node_id)
    return found


def expand_entities(client, seed_ids, hops=2):
    """Entities within `hops` RELATED steps, treating each edge as traversable either way.

    Each round sends two directed queries: one outgoing hop and one incoming
    hop. The start ids are excluded: a cycle would otherwise return them.
    """
    seeds = set(seed_ids)
    seen = set(seeds)
    frontier = list(seeds)
    found = []
    for _ in range(hops):
        nxt = []
        for node_id in frontier:
            for cypher in (ONE_OUT, ONE_IN):
                for reached in client.column(cypher, {"id": node_id}):
                    if reached in seen:
                        continue
                    seen.add(reached)
                    nxt.append(reached)
                    found.append(reached)
        frontier = nxt
    return found


def graph_chunks(client, expanded_ids, chunks_by_id, limit, exclude_ids=None):
    """Chunks that mention an expanded entity, ranked by how many they mention.

    Ids missing from the current chunk store, and ids already chosen as FAISS
    entry chunks, are dropped before `limit` is applied.
    """
    exclude_ids = set(exclude_ids or [])
    hits = {}
    for eid in expanded_ids:
        for cid in client.column(CHUNKS_FOR_ENTITY, {"eid": eid}):
            hits.setdefault(cid, set()).add(eid)
    ranked = sorted(
        hits.items(),
        key=lambda item: (
            -len(item[1]),
            chunks_by_id.get(item[0], {}).get("chunk_index", 0),
        ),
    )
    eligible = [
        (cid, eids)
        for cid, eids in ranked
        if cid in chunks_by_id and cid not in exclude_ids
    ]
    picked = []
    for cid, eids in eligible[:limit]:
        chunk = chunks_by_id[cid]
        names = []
        for eid in eids:
            rows = client.rows(ENTITY_NAME, {"id": eid})
            if rows and rows[0][0]:
                names.append(rows[0][0])
        picked.append({"chunk": chunk, "entities": names})
    return picked


def answer_from(llm, question, chunks):
    context = "\n\n".join(chunk["text"] for chunk in chunks)
    message = llm.invoke(
        "Answer the question using only the context. "
        "If the context does not say, say that it does not say.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    return message.content


def retrieve(client, store, chunks, llm, question, top_k, graph_k):
    chunks_by_id = {chunk["id"]: chunk for chunk in chunks}
    entry = vector_chunks(store, chunks, question, top_k)
    names = extract_question_names(llm, question)
    seeds = seed_entities(client, [chunk["id"] for chunk in entry], names)
    expanded = expand_entities(client, seeds)
    forward = forward_only(client, seeds)
    extra = graph_chunks(
        client,
        expanded,
        chunks_by_id,
        graph_k,
        exclude_ids={chunk["id"] for chunk in entry},
    )
    combined = entry + [item["chunk"] for item in extra]
    return {
        "entry": entry,
        "question_names": names,
        "seeds": seeds,
        "forward": forward,
        "expanded": expanded,
        "extra": extra,
        "combined": combined,
        "vector_answer": answer_from(llm, question, entry),
        "graph_answer": answer_from(llm, question, combined),
    }


def show_result(question, result):
    print("\n" + "=" * 72)
    print(text_wrap(f"Question: {question}"))
    print("\nVector chunks:")
    for chunk in result["entry"]:
        print(f"  [{chunk['chunk_index']}] {text_wrap(chunk['text'])}")
    print("\nVector answer:")
    print(text_wrap(result["vector_answer"]))
    print("\nForward-only entity ids (*1..2, arrows pointing away from the seed):")
    print(" ", result["forward"])
    print("Entity ids within two hops in either direction:")
    print(" ", result["expanded"])
    print("\nGraph chunks added:")
    if not result["extra"]:
        print("  none")
    for item in result["extra"]:
        chunk = item["chunk"]
        joined = ", ".join(item["entities"]) or "(no entity name)"
        print(f"  [{chunk['chunk_index']}] via {joined}")
        print(f"      {text_wrap(chunk['text'])}")
    print("\nGraph-expanded answer:")
    print(text_wrap(result["graph_answer"]))


def client_from_env():
    token = os.getenv("HYDRADB_TOKEN")
    if not token:
        raise RuntimeError(
            "Set HYDRADB_TOKEN. The local development token is the one you "
            "wrote into the HydraDB auth-token file. Do not hardcode it."
        )
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY.")
    return HydraClient(
        os.getenv("HYDRADB_URL", DEFAULT_URL),
        token,
        os.getenv("HYDRADB_GRAPH", DEFAULT_GRAPH),
        os.getenv("HYDRADB_CELL", DEFAULT_CELL),
    )


def run(questions, top_k, graph_k):
    client = client_from_env()
    llm = ChatOpenAI(model="gpt-5.4-mini", temperature=0)
    store = encode_from_string(CORPUS, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = chunks_from_store(store)
    texts = split_corpus(CORPUS)
    if [chunk["text"] for chunk in chunks] != texts:
        raise RuntimeError("FAISS chunk order does not match the splitter.")
    extractions = [extract_chunk(llm, chunk["text"]) for chunk in chunks]
    entities, mentions, related = build_graph(chunks, extractions)
    write_graph(client, chunks, entities, mentions, related)
    print(
        f"Wrote {len(chunks)} chunks, {len(entities)} entities, "
        f"{len(mentions)} mentions, {len(related)} relations."
    )
    counts = (
        client.rows(COUNT_CHUNKS, {"tutorial": TUTORIAL})[0][0],
        client.rows(COUNT_ENTITIES, {"tutorial": TUTORIAL})[0][0],
    )
    print(f"Server now has {counts[0]} Chunk nodes and {counts[1]} Entity nodes.")
    for question in questions:
        show_result(question, retrieve(client, store, chunks, llm, question, top_k, graph_k))


def self_test():
    """Offline checks: ids, collisions, and the query strings. No server, no key."""
    assert stable_int("chunk:0") == stable_int("chunk:0")
    assert stable_int("chunk:0") != stable_int("chunk:1")
    assert 0 <= stable_int("entity:bergen") < 2**ID_BITS

    texts = split_corpus(CORPUS)
    assert texts == list(PARAGRAPHS), texts
    fingerprint = corpus_fingerprint(texts)
    edited = list(texts)
    edited[0] = edited[0] + " Extra sentence."
    assert corpus_fingerprint(edited) != fingerprint

    ids = [chunk_node_id(fingerprint, index) for index in range(len(texts))]
    names = [
        "northwind depot",
        "spare turbine blades",
        "oslo",
        "contract nw-17",
        "harborline logistics",
        "bergen",
    ]
    for name in names:
        ids.append(entity_node_id(name))
    for src in names:
        for dst in names:
            if src == dst:
                continue
            src_id = entity_node_id(src)
            dst_id = entity_node_id(dst)
            ids.append(stable_int(f"related:{src_id}:stores_in:{dst_id}"))
    assert len(ids) == len(set(ids)), "stable_int collision on the sample corpus"
    assert chunk_node_id(fingerprint, 0) != stable_int("chunk:0")
    assert entity_node_id("bergen") != stable_int("entity:bergen")

    chunks = [
        {"id": chunk_node_id(fingerprint, index), "chunk_index": index, "text": text}
        for index, text in enumerate(texts)
    ]
    extractions = [
        {"entities": [], "relations": [
            {"source": "Harborline Logistics", "predicate": "stores_in", "target": "Bergen"}
        ]},
    ]
    entities, mentions, related = build_graph(chunks[:1], extractions)
    mention_pairs = {(row["src"], row["dst"]) for row in mentions}
    harborline = entity_node_id("harborline logistics")
    bergen = entity_node_id("bergen")
    assert (chunks[0]["id"], harborline) in mention_pairs
    assert (chunks[0]["id"], bergen) in mention_pairs
    assert len(mentions) == 2
    assert len(related) == 1
    assert {entity["name"] for entity in entities} == {
        "harborline logistics",
        "bergen",
    }

    class FakeClient:
        def column(self, cypher, parameters=None):
            if cypher == CHUNKS_FOR_ENTITY:
                return {
                    1: [10, 20, 30],
                    2: [20, 40],
                }.get(parameters["eid"], [])
            return []

        def rows(self, cypher, parameters=None):
            names = {1: "alpha", 2: "beta"}
            if cypher == ENTITY_NAME:
                return [[names.get(parameters["id"])]]
            return []

    chunks_by_id = {
        20: {"id": 20, "chunk_index": 1, "text": "entry"},
        30: {"id": 30, "chunk_index": 2, "text": "graph-a"},
        40: {"id": 40, "chunk_index": 3, "text": "graph-b"},
    }
    picked = graph_chunks(
        FakeClient(),
        [1, 2],
        chunks_by_id,
        1,
        exclude_ids={20},
    )
    assert [item["chunk"]["id"] for item in picked] == [30]

    assert normalize_name("  Harborline   Logistics ") == "harborline logistics"
    assert normalize_predicate("Stores In") == "stores_in"

    assert "UNWIND $rows AS row" in CHUNK_UPSERT
    assert "SET n:Chunk" in CHUNK_UPSERT
    assert "n.tutorial = row.tutorial" in CHUNK_UPSERT
    assert "SET n:Entity" in ENTITY_UPSERT
    assert MENTIONS_WRITE.startswith("UNWIND $rows AS row CREATE")
    assert "MERGE (s)-[r:RELATED {id: row.rel_id}]->(d)" in RELATED_WRITE
    assert "SET r.predicate = row.predicate" in RELATED_WRITE
    assert "*1..2" in FORWARD_WALK
    assert "*1..2" not in ONE_OUT
    assert "*1..2" not in ONE_IN
    assert ONE_IN.index("$id") > ONE_IN.index("]->")
    assert "-[:RELATED]->" in ONE_OUT
    assert "DETACH DELETE" in DELETE_NODES
    assert "n.tutorial = $tutorial" in LIST_TUTORIAL_CHUNKS
    assert IMAGE.endswith(
        "sha256:dad3ed19f3dd4ceb8d2e304a6e2bcc23259faef107aabbfd04c0d93b9caf5ae7"
    )
    assert BATCH_LIMIT <= 1024
    print("self-test ok")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Graph-expanded retrieval with a HydraDB graph and a FAISS index."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Check ids and query strings. Does not call HydraDB or OpenAI.",
    )
    parser.add_argument("--query", action="append", default=None, help="Question to ask. Repeatable.")
    parser.add_argument("--top-k", type=int, default=2, help="FAISS chunks used as entry points.")
    parser.add_argument("--graph-k", type=int, default=4, help="Extra chunks taken from the graph.")
    args = parser.parse_args()
    if args.top_k <= 0 or args.graph_k <= 0:
        parser.error("top-k and graph-k must be positive.")
    return args


def main():
    args = parse_args()
    if args.self_test:
        return self_test()
    questions = args.query or QUESTIONS
    run(questions, args.top_k, args.graph_k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
