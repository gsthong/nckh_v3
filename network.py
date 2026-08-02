import networkx as nx
import numpy as np
from typing import Tuple, Dict, Optional
from agent import BaseAgent, HonestAgent, StrategicManipulator, SybilManipulator, AdaptiveManipulator, InfluenceHubAgent, WMSRAgent

def build_network(topology: str, n_agents: int, p_adversarial: float, epsilon: float = 0.15, alpha: float = 0.3, seed: int = 42, hub_targeted: bool = False, sybil_ratio: float = 0.0, agent_type: str = 'strategic', damping: float = 0.5, wmsr_f: int = 0) -> Tuple[nx.Graph, Dict[int, BaseAgent]]:
    np.random.seed(seed)
    if topology == 'erdos_renyi': G = nx.erdos_renyi_graph(n_agents, p=0.15, seed=seed)
    elif topology == 'scale_free': G = nx.barabasi_albert_graph(n_agents, m=3, seed=seed)
    elif topology == 'lattice':
        side = int(np.ceil(np.sqrt(n_agents)))
        G = nx.relabel_nodes(nx.grid_2d_graph(side, side), {n: i for i, n in enumerate(nx.grid_2d_graph(side, side).nodes())})
        if G.number_of_nodes() > n_agents: G.remove_nodes_from(list(G.nodes())[n_agents:])
    elif topology == 'echo_chambers':
        cs = n_agents // 3
        sizes = [cs, cs, n_agents - 2 * cs]
        c1, c2, c3 = nx.erdos_renyi_graph(sizes[0], 0.3, seed=seed), nx.erdos_renyi_graph(sizes[1], 0.3, seed=seed+1), nx.erdos_renyi_graph(sizes[2], 0.3, seed=seed+2)
        c2 = nx.relabel_nodes(c2, {i: i + sizes[0] for i in range(sizes[1])})
        c3 = nx.relabel_nodes(c3, {i: i + sizes[0] + sizes[1] for i in range(sizes[2])})
        G = nx.compose_all([c1, c2, c3])
        n1, n2, n3 = list(c1.nodes()), list(c2.nodes()), list(c3.nodes())
        for u, v in [(n1[0], n2[0]), (n1[1], n2[1]), (n2[2], n3[0]), (n2[3], n3[1]), (n3[2], n1[2]), (n3[3], n1[3])]:
            if u in G and v in G: G.add_edge(u, v)
    elif topology == 'small_world': G = nx.watts_strogatz_graph(n_agents, k=6, p=0.1, seed=seed)
    elif topology == 'hierarchical':
        G = nx.Graph()
        G.add_node(0)
        mid = list(range(1, 6))
        G.add_nodes_from(mid)
        for m in mid: G.add_edge(0, m, weight=2.0)
        lpm = (n_agents - 6) // 5
        for i, m in enumerate(mid):
            start = 6 + i * lpm
            end = start + lpm if i < 4 else n_agents
            for leaf in range(start, end):
                G.add_node(leaf)
                G.add_edge(m, leaf, weight=1.0)
    else: raise ValueError(f"Unknown topology: {topology}")
    
    for u, v in G.edges():
        if 'weight' not in G[u][v]: G[u][v]['weight'] = 1.0
        
    n_manipulators = int(round(p_adversarial * n_agents))
    nodes = list(G.nodes())
    if hub_targeted and topology in ['scale_free', 'hierarchical']:
        deg = dict(G.degree())
        manipulator_ids = set(sorted(deg.keys(), key=lambda x: deg[x], reverse=True)[:n_manipulators])
    else:
        manipulator_ids = set(np.random.choice(nodes, size=n_manipulators, replace=False))
        
    agents = {}
    next_node_id = max(G.nodes()) + 1
    n_sybil = int(round(sybil_ratio * n_manipulators))
    sybil_assigned = 0
    deg = dict(G.degree())
    max_deg = max(deg.values()) if deg else 1
    
    for node_id in nodes:
        if node_id in manipulator_ids:
            initial_belief = np.random.beta(5, 2)
            if sybil_assigned < n_sybil:
                agent = SybilManipulator(node_id, initial_belief, alpha, epsilon)
                for _ in range(agent.k):
                    ghost_id = next_node_id
                    next_node_id += 1
                    agent.sybil_ids.append(ghost_id)
                    G.add_node(ghost_id)
                    for neighbor in list(G.neighbors(node_id)): G.add_edge(ghost_id, neighbor, weight=1.0)
                agents[node_id] = agent
                sybil_assigned += 1
            elif agent_type == 'adaptive':
                agents[node_id] = AdaptiveManipulator(node_id, initial_belief, alpha, epsilon)
            else:
                agents[node_id] = StrategicManipulator(node_id, initial_belief, alpha, epsilon)
        else:
            initial_belief = np.random.beta(3, 2)  # biased toward ground truth=1
            if deg[node_id] > max_deg * 0.8 and topology in ['scale_free', 'hierarchical']:
                agent = InfluenceHubAgent(node_id, initial_belief, alpha)
                agent.influence_weight = 1.0 + (deg[node_id] / max_deg) * 0.5
                agents[node_id] = agent
            elif wmsr_f > 0:
                agents[node_id] = WMSRAgent(node_id, initial_belief, alpha, f_trim=wmsr_f)
            else:
                agents[node_id] = HonestAgent(node_id, initial_belief, alpha)
                
    clustering = nx.clustering(G)
    for node_id, agent in agents.items():
        G.nodes[node_id]['agent_type'] = agent.__class__.__name__
        if isinstance(agent, HonestAgent):
            agent.damping = damping
            agent.clustering_coeff = clustering.get(node_id, 0.0)
        if isinstance(agent, SybilManipulator):
            for ghost_id in agent.sybil_ids: G.nodes[ghost_id]['agent_type'] = 'GhostNode'
            
    return G, agents

def rewire_network(G: nx.Graph, agents: Dict[int, BaseAgent], rewire_prob: float = 0.05, seed: Optional[int] = None) -> nx.Graph:
    if seed is not None: np.random.seed(seed)
    from metrics import detect_manipulation
    scores = detect_manipulation(agents, G)
    honest = [n for n, a in agents.items() if not a.is_manipulator]
    if not honest: return G
    to_remove, to_add = [], []
    for node_id in honest:
        if np.random.rand() < rewire_prob:
            neighbors = list(G.neighbors(node_id))
            if not neighbors: continue
            most_suspicious, max_score = None, -1.0
            for n in neighbors:
                if scores.get(n, 0.0) > max_score:
                    max_score, most_suspicious = scores.get(n, 0.0), n
            if most_suspicious is not None and max_score > 0:
                to_remove.append((node_id, most_suspicious))
                new_n = np.random.choice(honest)
                if new_n != node_id and new_n not in neighbors: to_add.append((node_id, new_n))
    for u, v in to_remove:
        if G.has_edge(u, v): G.remove_edge(u, v)
    for u, v in to_add: G.add_edge(u, v, weight=1.0)
    return G
