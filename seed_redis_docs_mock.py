"""Seed the system with the six Redis example documents.

This script uses the normal ingestion pipeline so that documents end up in
ChromaDB (mock 6-dim collection) and the graph. Run it once after starting
with the new mock embedding configuration.
"""
from backend.services.ingest_service import ingest_document


DOCS = {
    "doc1": """Redis became the default choice for caching mostly because people like avoiding slow databases.
There are the usual headaches: eviction policies like LRU vs LFU, memory pressure, and when
someone forgets to set TTLs and wonders why servers fall over. A funny incident last month:
our checkout service kept missing prices because a stale cache key survived a deploy.
""",
    "doc2": """The RedisGraph module promises a weird marriage: pretend your cache is also a graph database.
Honestly, it works better than expected. You can store relationships like user -> viewed -> product
and then still query it with cypher-like syntax. Someone even built a PageRank demo over it.
""",
    "doc3": """Distributed systems are basically long-distance relationships. Nodes drift apart, messages get lost,
and during network partitions everyone blames everyone else. Leader election decides who gets
boss privileges until the next heartbeat timeout. Caching across a cluster is especially fun because
one stale node ruins the whole party.
""",
    "doc4": """A short note on cache invalidation: you think you understand it until your application grows. Patterns
like write-through, write-behind, and cache-aside all behave differently under load. Versioned keys
help, but someone will always ship code that forgets to update them. The universe trends toward chaos.
""",
    "doc5": """Graph algorithms show up in real life more than people notice. Social feeds rely on BFS for exploring
connections, recommendations rely on random walks, and PageRank still refuses to die. Even your
team's on-call rotation effectively forms a directed cycle, complete with its own failure modes.
""",
    "doc6": """README draft: to combine Redis with a graph database, you start by defining nodes for each entity,
like articles, users, or configuration snippets. Then you create edges describing interactions: mentions,
references, imports, or even blame (use sparingly). The magic happens when semantic search embeddings
overlay this structure and suddenly the system feels smarter than it is.
""",
}


def main() -> None:
    for doc_id, text in DOCS.items():
        print(f"Ingesting {doc_id}...")
        result = ingest_document(doc_id=doc_id, text=text, metadata={"title": doc_id})
        if result.get("success"):
            print(f"  ✓ Success: entities_extracted={result.get('entities_extracted')} dim={result.get('embedding_dim')}")
        else:
            print(f"  ✗ Failed: {result.get('error')}")


if __name__ == "__main__":
    main()
