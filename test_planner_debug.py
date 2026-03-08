"""Quick diagnostic script to test hierarchical planner task generation."""

import sys
sys.path.insert(0, '.')

from src.core.llm_client import LLMClient
from src.agents.hierarchical_planner import HierarchicalPlannerAgent

def test_planner():
    print("Initializing LLM client...")
    llm = LLMClient()
    print(f"LLM provider: {llm.provider}")
    
    print("\nInitializing hierarchical planner...")
    planner = HierarchicalPlannerAgent(llm)
    
    print("\nGenerating task graph for test query...")
    query = "What are the latest developments in quantum computing?"
    prefs = {"mode": "quick", "top_k": 3}
    
    task_graph = planner.hierarchical_plan(query, preferences=prefs)
    
    print(f"\n=== RESULTS ===")
    print(f"Total nodes in graph: {len(task_graph.nodes)}")
    print(f"\nNode types:")
    for node_id, node in task_graph.nodes.items():
        print(f"  - {node.type.value}: {node_id[:8]}...")
    
    print(f"\nReady nodes: {len(task_graph.get_ready_nodes())}")
    
    if len(task_graph.nodes) == 0:
        print("\n❌ PROBLEM: No nodes were generated!")
    else:
        print(f"\n✅ SUCCESS: {len(task_graph.nodes)} nodes generated")

if __name__ == "__main__":
    test_planner()
