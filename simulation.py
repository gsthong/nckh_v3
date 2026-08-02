import pandas as pd
import networkx as nx
import numpy as np
from typing import Dict
from agent import BaseAgent, AdaptiveManipulator, SybilManipulator
from metrics import compute_all_metrics, detect_manipulation
from network import rewire_network

class Simulation:
    def __init__(self, G: nx.Graph, agents: Dict[int, BaseAgent], timesteps: int = 50, ground_truth: float = 1.0, dynamic_rewiring: bool = False):
        self.G, self.agents, self.timesteps, self.ground_truth, self.dynamic_rewiring = G, agents, timesteps, ground_truth, dynamic_rewiring
        self.history, self.converged, self.convergence_step, self.rewiring_count = [], False, -1, 0

    def inject_truth_signal(self, fraction: float = 0.1, step: int = None) -> None:
        self._intervention_step = step if step is not None else self.timesteps // 2
        self._intervention_fraction = fraction

    def add_stubborn_agents(self, fraction: float = 0.05) -> None:
        honest = [n for n, a in self.agents.items() if not a.is_manipulator]
        if int(len(honest) * fraction) > 0:
            for n in np.random.choice(honest, size=int(len(honest) * fraction), replace=False):
                self.agents[n].is_stubborn, self.agents[n].q, self.agents[n].L = True, 0.9, self.agents[n].logit(0.9)

    def run(self, verbose: bool = False) -> pd.DataFrame:
        m = compute_all_metrics(self.agents, self.G)
        m.update({'step': 0, 'rewiring_count': self.rewiring_count, 'intervention_step': False, 'mode_stealth': 0, 'mode_normal': 0, 'mode_aggressive': 0})
        self.history.append(m)
        int_step = getattr(self, '_intervention_step', -1)
        for t in range(1, self.timesteps + 1):
            if self.converged: break
            if verbose and t % 10 == 0: print(f"Step {t}/{self.timesteps}")
            is_int = False
            if t == int_step:
                honest = [n for n, a in self.agents.items() if not a.is_manipulator]
                n_inj = int(len(honest) * getattr(self, '_intervention_fraction', 0.1))
                if n_inj > 0:
                    for n in np.random.choice(honest, size=n_inj, replace=False):
                        self.agents[n].q, self.agents[n].L = 0.9, self.agents[n].logit(0.9)
                is_int = True
            if self.dynamic_rewiring and t % 10 == 0:
                old_e = self.G.number_of_edges()
                self.G = rewire_network(self.G, self.agents)
                self.rewiring_count += abs(self.G.number_of_edges() - old_e)
            
            msgs, sybil_msgs = {}, {}
            for nid, a in self.agents.items():
                if not a.is_manipulator: msgs[nid] = a.get_message()
                else:
                    h_nbrs = [self.agents[n].q for n in self.G.neighbors(nid) if n in self.agents and not self.agents[n].is_manipulator]
                    msgs[nid] = a.get_message(h_nbrs)
                    if isinstance(a, SybilManipulator):
                        s_m = a.get_sybil_messages(h_nbrs)
                        for i, gid in enumerate(a.sybil_ids):
                            if i < len(s_m): sybil_msgs[gid] = s_m[i]
            for nid, a in self.agents.items():
                n_msgs, w = [], []
                for n in self.G.neighbors(nid):
                    if n in msgs: n_msgs.append(msgs[n]); w.append(self.G[nid][n].get('weight', 1.0))
                    elif n in sybil_msgs: n_msgs.append(sybil_msgs[n]); w.append(self.G[nid][n].get('weight', 1.0))
                a.update_belief(n_msgs, w)
            
            # Phase 2.5 - Update AdaptiveManipulator strategies
            adaptive_modes = {'stealth': 0, 'normal': 0, 'aggressive': 0}
            if any(isinstance(a, AdaptiveManipulator) for a in self.agents.values()):
                suspicion_scores = detect_manipulation(self.agents, self.G)
                for node_id, agent in self.agents.items():
                    if isinstance(agent, AdaptiveManipulator):
                        score = suspicion_scores.get(node_id, 0.0)
                        agent.update_strategy(score)
                        adaptive_modes[agent.mode] += 1

            m = compute_all_metrics(self.agents, self.G)
            m.update({'step': t, 'rewiring_count': self.rewiring_count, 'intervention_step': is_int, 'mode_stealth': adaptive_modes['stealth'], 'mode_normal': adaptive_modes['normal'], 'mode_aggressive': adaptive_modes['aggressive']})
            if len(self.history) >= 5 and np.std([h['honest_consensus_rate'] for h in self.history[-4:]] + [m['honest_consensus_rate']]) < 0.001:
                self.converged, self.convergence_step, m['convergence_step'] = True, t, t
            self.history.append(m)
        return pd.DataFrame(self.history)
