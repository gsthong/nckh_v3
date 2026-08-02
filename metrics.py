import numpy as np
import networkx as nx
import scipy.stats
from sklearn.metrics import mutual_info_score
from typing import Dict, Any, Optional
from agent import BaseAgent

def system_entropy(agents: Dict[int, BaseAgent], G: Optional[nx.Graph] = None) -> float:
    beliefs = np.array([a.q for a in agents.values()])
    hist, _ = np.histogram(beliefs, bins=10, range=(0.0, 1.0))
    return float(scipy.stats.entropy(hist / (np.sum(hist) + 1e-10) + 1e-10, base=2))

def kl_from_truth(agents: Dict[int, BaseAgent], G: Optional[nx.Graph] = None, ground_truth: float = 1.0) -> float:
    beliefs = np.array([a.q for a in agents.values()])
    hist, _ = np.histogram(beliefs, bins=10, range=(0.0, 1.0))
    truth_dist = np.zeros(10); truth_dist[-1] = 1.0
    return float(scipy.stats.entropy(hist / (np.sum(hist) + 1e-10) + 1e-10, truth_dist + 1e-10, base=2))

def avg_mutual_information(agents: Dict[int, BaseAgent], G: Optional[nx.Graph] = None) -> float:
    honest = [a.q for a in agents.values() if not a.is_manipulator]
    if len(honest) < 4: return 0.0
    d = np.clip(np.digitize(honest, bins=np.linspace(0, 1, 11)) - 1, 0, 9)
    mid = len(d) // 2
    return float(mutual_info_score(d[:mid], d[mid:2*mid]))

def consensus_rate(agents: Dict[int, BaseAgent], G: Optional[nx.Graph] = None, threshold: float = 0.7) -> float:
    return float(np.mean([a.q > threshold for a in agents.values()])) if agents else 0.0

def honest_consensus_rate(agents: Dict[int, BaseAgent], G: Optional[nx.Graph] = None, threshold: float = 0.7) -> float:
    honest = [a.q for a in agents.values() if not a.is_manipulator]
    return float(np.mean(np.array(honest) > threshold)) if honest else 0.0

def detect_manipulation(agents: Dict[int, BaseAgent], G: nx.Graph) -> Dict[int, float]:
    devs = {}
    for nid, a in agents.items():
        if not a.message_history: continue
        nbrs = [agents[n].q for n in G.neighbors(nid) if n in agents]
        if nbrs: devs[nid] = abs(a.message_history[-1] - np.mean(nbrs))
    if not devs: return {}
    std_dev = np.std(list(devs.values()))
    return {nid: d for nid, d in devs.items() if d > 2 * std_dev}

def transfer_entropy(agents: Dict[int, BaseAgent], G: nx.Graph, lag: int = 1, n_bins: int = 8) -> float:
    """
    Estimate TE(manipulators -> honest) using symbolic/binned estimator.
    
    Method: Discretize belief histories into n_bins symbols.
    TE(X->Y) = H(Y_t | Y_{t-1}) - H(Y_t | Y_{t-1}, X_{t-lag})
    
    Estimated via:
    - Joint histogram of (Y_t, Y_{t-1}) -> conditional entropy H(Y|Y_prev)  
    - Joint histogram of (Y_t, Y_{t-1}, X_{t-lag}) -> H(Y|Y_prev, X_prev)
    - TE = difference, clipped to [0, inf)
    
    Requires belief_history length > lag + 2.
    Returns 0.0 if insufficient history.
    """
    honest = [a for a in agents.values() if not a.is_manipulator]
    min_history = min((len(a.belief_history) for a in honest), default=0)
    if not honest or min_history <= lag + 2: return 0.0
    
    te_vals = []
    for h in honest:
        m_nbrs = [n for n in G.neighbors(h.node_id) if n in agents and agents[n].is_manipulator]
        if not m_nbrs: continue
        
        y_hist = np.array(h.belief_history)
        x_hist = np.mean([agents[n].belief_history for n in m_nbrs], axis=0)
        
        y_sym = np.clip(np.digitize(y_hist, bins=np.linspace(0, 1, n_bins+1)) - 1, 0, n_bins-1)
        x_sym = np.clip(np.digitize(x_hist, bins=np.linspace(0, 1, n_bins+1)) - 1, 0, n_bins-1)
        
        y_t = y_sym[lag:]
        y_prev = y_sym[:-lag]
        x_prev = x_sym[:-lag]
        
        # H(Y_t | Y_{t-1}) = H(Y_t, Y_{t-1}) - H(Y_{t-1})
        joint_yy, _, _ = np.histogram2d(y_t, y_prev, bins=n_bins, range=[[0, n_bins-1], [0, n_bins-1]])
        p_yy = joint_yy / np.sum(joint_yy)
        h_yy = scipy.stats.entropy(p_yy.flatten() + 1e-10, base=2)
        
        hist_y_prev, _ = np.histogram(y_prev, bins=n_bins, range=(0, n_bins-1))
        p_y_prev = hist_y_prev / np.sum(hist_y_prev)
        h_y_prev = scipy.stats.entropy(p_y_prev + 1e-10, base=2)
        
        h_y_cond_y = h_yy - h_y_prev
        
        # H(Y_t | Y_{t-1}, X_{t-lag}) = H(Y_t, Y_{t-1}, X_{t-lag}) - H(Y_{t-1}, X_{t-lag})
        joint_yyx, _ = np.histogramdd((y_t, y_prev, x_prev), bins=(n_bins, n_bins, n_bins), range=[(0, n_bins-1), (0, n_bins-1), (0, n_bins-1)])
        p_yyx = joint_yyx / np.sum(joint_yyx)
        h_yyx = scipy.stats.entropy(p_yyx.flatten() + 1e-10, base=2)
        
        joint_yx, _, _ = np.histogram2d(y_prev, x_prev, bins=n_bins, range=[[0, n_bins-1], [0, n_bins-1]])
        p_yx = joint_yx / np.sum(joint_yx)
        h_yx = scipy.stats.entropy(p_yx.flatten() + 1e-10, base=2)
        
        h_y_cond_yx = h_yyx - h_yx
        
        te = max(0.0, h_y_cond_y - h_y_cond_yx)
        te_vals.append(te)
        
    return float(np.mean(te_vals)) if te_vals else 0.0

def te_sensitivity(agents: Dict[int, BaseAgent], G: nx.Graph) -> Dict[str, float]:
    te_6 = transfer_entropy(agents, G, n_bins=6)
    te_8 = transfer_entropy(agents, G, n_bins=8)
    te_10 = transfer_entropy(agents, G, n_bins=10)
    return {
        'te_6': te_6,
        'te_8': te_8,
        'te_10': te_10,
        'te_std': float(np.std([te_6, te_8, te_10]))
    }

def fisher_information(agents: Dict[int, BaseAgent]) -> float:
    b = np.array([a.q for a in agents.values()])
    return float(np.mean(1.0 / (b * (1.0 - b) + 1e-10))) if len(b) > 0 else 0.0

def information_bottleneck_score(agents: Dict[int, BaseAgent], G: nx.Graph) -> float:
    honest = [a for a in agents.values() if not a.is_manipulator]
    if not honest: return 0.0
    ib = []
    for a in honest:
        nbrs = [agents[n].q for n in G.neighbors(a.node_id) if n in agents]
        if len(nbrs) < 2: continue
        b_i = np.digitize([a.q], bins=np.linspace(0, 1, 11))[0] - 1
        b_n = np.clip(np.digitize(nbrs, bins=np.linspace(0, 1, 11)) - 1, 0, 9)
        hist, _ = np.histogram(b_n, bins=10, range=(0, 9))
        h_n = scipy.stats.entropy(hist / (np.sum(hist) + 1e-10) + 1e-10, base=2)
        if h_n < 1e-5: ib.append(1.0)
        else: ib.append(mutual_info_score([b_i]*len(b_n), b_n) / h_n)
    return float(np.mean(ib)) if ib else 0.0

def polarization_index(agents: Dict[int, BaseAgent]) -> float:
    b = np.array([a.q for a in agents.values()])
    if len(b) < 4: return 0.0
    try: return float(np.std(b) * scipy.stats.kurtosis(b, fisher=False) / 3.0)
    except: return float((scipy.stats.skew(b)**2 + 1) / (np.mean((b - np.mean(b))**4) / (np.var(b)**2 + 1e-10) + 1e-10))

def compute_all_metrics(agents: Dict[int, BaseAgent], G: Optional[nx.Graph] = None) -> Dict[str, Any]:
    m = {'entropy': system_entropy(agents, G), 'kl_divergence': kl_from_truth(agents, G), 'avg_mi': avg_mutual_information(agents, G), 'consensus_rate': consensus_rate(agents, G), 'honest_consensus_rate': honest_consensus_rate(agents, G), 'fisher_information': fisher_information(agents), 'polarization_index': polarization_index(agents)}
    if G is not None:
        m['transfer_entropy'] = transfer_entropy(agents, G)
        m['information_bottleneck'] = information_bottleneck_score(agents, G)
    return m
