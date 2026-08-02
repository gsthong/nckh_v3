import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional
from scipy.optimize import minimize_scalar

class BaseAgent(ABC):
    def __init__(self, node_id: int, initial_belief: float, alpha: float = 0.3):
        self.node_id = node_id
        self.q = np.clip(initial_belief, 0.01, 0.99)
        self.L = self.logit(self.q)
        self.alpha = alpha
        self.is_manipulator = False
        self.message_history: List[float] = []
        self.belief_history: List[float] = [self.q]
        self.is_stubborn = False

    @staticmethod
    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

    @staticmethod
    def logit(x: float) -> float:
        x = np.clip(x, 0.01, 0.99)
        return np.log(x / (1.0 - x + 1e-10))

    @abstractmethod
    def get_message(self, honest_neighbor_beliefs: Optional[List[float]] = None) -> float: pass

    @abstractmethod
    def update_belief(self, neighbor_msgs: List[float], weights: Optional[List[float]] = None) -> None: pass

class HonestAgent(BaseAgent):
    def __init__(self, node_id: int, initial_belief: float, alpha: float = 0.3):
        super().__init__(node_id, initial_belief, alpha)
        self.is_manipulator = False
        self.damping: float = 0.5
        self.clustering_coeff: float = 0.0

    def get_message(self, honest_neighbor_beliefs: Optional[List[float]] = None) -> float:
        self.message_history.append(self.q)
        return self.q

    def update_belief(self, neighbor_msgs: List[float], weights: Optional[List[float]] = None) -> None:
        if not neighbor_msgs or self.is_stubborn:
            self.belief_history.append(self.q)
            return
        weights = weights or [1.0] * len(neighbor_msgs)
        psi_m = [self.logit(np.clip(m, 0.01, 0.99)) for m in neighbor_msgs]
        weighted_mean = sum(w * p for w, p in zip(weights, psi_m)) / (sum(weights) + 1e-10)
        
        effective_alpha = self.alpha / (1 + self.clustering_coeff + 1e-10)
        delta_L = effective_alpha * self.damping * weighted_mean
        self.L = np.clip(self.L + delta_L, -10, 10)
        self.q = self.sigmoid(self.L)
        self.belief_history.append(self.q)

class StrategicManipulator(BaseAgent):
    def __init__(self, node_id: int, initial_belief: float, alpha: float = 0.3, epsilon: float = 0.15):
        super().__init__(node_id, initial_belief, alpha)
        self.is_manipulator = True
        self.epsilon = epsilon
        self.objective_values: List[float] = []

    def update_belief(self, neighbor_msgs: List[float], weights: Optional[List[float]] = None) -> None:
        if not neighbor_msgs:
            self.belief_history.append(self.q)
            return
        weights = weights or [1.0] * len(neighbor_msgs)
        psi_m = [self.logit(np.clip(m, 0.01, 0.99)) for m in neighbor_msgs]
        weighted_mean = sum(w * p for w, p in zip(weights, psi_m)) / (sum(weights) + 1e-10)
        self.L = np.clip(self.L + self.alpha * weighted_mean, -10, 10)
        self.q = self.sigmoid(self.L)
        self.belief_history.append(self.q)

    def get_message(self, honest_neighbor_beliefs: Optional[List[float]] = None, neighbor_weights: Optional[List[float]] = None) -> float:
        if not honest_neighbor_beliefs:
            self.message_history.append(self.q)
            return self.q
        
        lb, ub = np.clip(self.q - self.epsilon, 0.01, 0.99), np.clip(self.q + self.epsilon, 0.01, 0.99)
        if lb >= ub:
            self.message_history.append(lb)
            return lb
            
        def objective(m: float) -> float:
            psi_m = self.logit(np.clip(m, 0.01, 0.99))
            weights = neighbor_weights if neighbor_weights else [1.0] * len(honest_neighbor_beliefs)
            return sum(w * (psi_m ** 2) for w in weights)
            
        res = minimize_scalar(objective, bounds=(lb, ub), method='bounded')
        msg = np.clip(float(res.x) if res.success else self.q, lb, ub)
        self.objective_values.append(res.fun if res.success else objective(msg))
        self.message_history.append(msg)
        return msg

class SybilManipulator(StrategicManipulator):
    def __init__(self, node_id: int, initial_belief: float, alpha: float = 0.3, epsilon: float = 0.15, k: int = 3):
        super().__init__(node_id, initial_belief, alpha, epsilon)
        self.k = k
        self.sybil_ids: List[int] = []

    def get_sybil_messages(self, honest_neighbor_beliefs: Optional[List[float]] = None, neighbor_weights: Optional[List[float]] = None) -> List[float]:
        lb, ub = np.clip(self.q - self.epsilon, 0.01, 0.99), np.clip(self.q + self.epsilon, 0.01, 0.99)
        if lb >= ub: return [lb] * self.k
        return list(np.linspace(lb, ub, self.k))

    def get_message(self, honest_neighbor_beliefs: Optional[List[float]] = None, neighbor_weights: Optional[List[float]] = None) -> float:
        if not honest_neighbor_beliefs:
            self.message_history.append(self.q)
            return self.q
        lb, ub = np.clip(self.q - self.epsilon, 0.01, 0.99), np.clip(self.q + self.epsilon, 0.01, 0.99)
        msg = np.clip(0.5, lb, ub)
        self.message_history.append(msg)
        return msg

class AdaptiveManipulator(StrategicManipulator):
    def __init__(self, node_id: int, initial_belief: float, alpha: float = 0.3, epsilon: float = 0.15):
        super().__init__(node_id, initial_belief, alpha, epsilon)
        self.base_epsilon = epsilon
        self.mode = 'normal'

    def update_strategy(self, detection_score: float) -> None:
        if detection_score > 0.3:
            self.mode, self.epsilon = 'stealth', self.base_epsilon * 0.3
        elif detection_score < 0.1:
            self.mode, self.epsilon = 'aggressive', min(self.base_epsilon * 1.5, 0.4)
        else:
            self.mode, self.epsilon = 'normal', self.base_epsilon

class InfluenceHubAgent(HonestAgent):
    def __init__(self, node_id: int, initial_belief: float, alpha: float = 0.3):
        super().__init__(node_id, initial_belief, alpha)
        self.influence_weight = 1.0

    def get_message(self, honest_neighbor_beliefs: Optional[List[float]] = None) -> float:
        msg = np.clip(self.q * self.influence_weight, 0.01, min(self.q * 1.5, 0.99))
        self.message_history.append(msg)
        return msg

class WMSRAgent(HonestAgent):
    """
    W-MSR resilient agent: before updating, removes the f highest and 
    f lowest neighbor messages (trims outliers), then averages the rest.
    f = floor(fraction of expected Byzantine neighbors)
    
    This is the W-MSR algorithm (LeBlanc et al. 2013).
    """
    def __init__(self, node_id: int, initial_belief: float, alpha: float = 0.3, f_trim: int = 1):
        super().__init__(node_id, initial_belief, alpha)
        self.f_trim = f_trim

    def update_belief(self, neighbor_msgs: List[float], weights: Optional[List[float]] = None) -> None:
        if len(neighbor_msgs) <= 2 * self.f_trim:
            super().update_belief(neighbor_msgs, weights)
            return
        sorted_msgs = sorted(neighbor_msgs)
        trimmed = sorted_msgs[self.f_trim : len(sorted_msgs) - self.f_trim]
        super().update_belief(trimmed, None)
