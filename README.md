# Strategic Information Manipulation in Belief Networks

In a network of Bayesian belief-updating agents, if a fraction *p* of agents act as Strategic Manipulators (optimizing their outgoing message to minimize mutual information among honest pairs), what is the critical threshold *p_c* at which the network loses the ability to converge to ground truth — and how does graph topology modulate *p_c*? This project simulates these dynamics across various network topologies to test hypotheses regarding scale-free vulnerability, echo chamber resilience, and targeted manipulation.

## Mathematical Formulation

**Honest Agent Update Rule (Log-Likelihood Ratio):**
$$L_{i,t+1} = L_{i,t} + \alpha \sum_{j \in N(i)} w_{ij} \psi(m_{j \to i, t})$$
Where $L_{i,t} = \log(q_{i,t} / (1 - q_{i,t}))$ is the log-odds, $q_{i,t} = \text{sigmoid}(L_{i,t})$ is the belief, and $\psi(m) = \log(m / (1-m))$ is the log-likelihood of the received message.

**Strategic Manipulator Objective:**
$$m^*_{j \to i} = \text{argmin}_{m \in [q_j-\epsilon, q_j+\epsilon]} \text{MI\_proxy}(m, \text{honest\_neighbor\_beliefs})$$
Where $\text{MI\_proxy}(m, \text{beliefs}) = |m - 0.5| \cdot \text{mean}(|\text{beliefs} - 0.5|)$. The manipulator seeks to send a message that minimizes mutual information (pushing beliefs toward 0.5) while staying within an $\epsilon$ budget of their true belief to avoid detection.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

Run the full experiment suite:
```bash
python experiment.py
```
This will generate simulation data and output results to `results/experiment_results.csv`.

## File Structure

- `agent.py`: Defines `BaseAgent`, `HonestAgent`, and `StrategicManipulator` classes with their respective update and message generation rules.
- `network.py`: Handles the construction of various graph topologies (Erdos-Renyi, Scale-Free, Lattice, Echo Chambers) and agent placement.
- `metrics.py`: Contains functions to compute system entropy, KL divergence, mutual information, consensus rates, and manipulation detection.
- `simulation.py`: Implements the synchronous simulation loop for message generation and belief updating.
- `experiment.py`: Orchestrates the parameter sweep across topologies, liar ratios, and learning rates, and calculates critical thresholds.
- `visualize.py`: Generates high-resolution plots for time series, phase transitions, heatmaps, and network states.

## Metric Definitions

- **System Entropy**: Shannon entropy of the belief distribution across all agents.
- **KL Divergence**: Kullback-Leibler divergence between the current belief distribution and the ground truth (all mass at 1.0).
- **Average Mutual Information**: Mutual information score between two halves of the honest agents' beliefs.
- **Consensus Rate**: Fraction of agents with a belief greater than 0.7.

## Interpreting the Phase Transition Plot

The phase transition plot (`results/plots/phase_transition.png`) shows the honest consensus rate as a function of the fraction of manipulators ($p$). A sharp drop in consensus rate indicates the critical threshold $p_c$ where the network collapses and fails to converge to the truth. Different lines represent different topologies, illustrating how network structure affects resilience.

## Citation

```bibtex
@article{strategic_manipulation_2026,
  title={Strategic Information Manipulation in Belief Networks},
  author={Anonymous},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```
