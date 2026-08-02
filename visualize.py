import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import networkx as nx
import numpy as np
from typing import Dict
from agent import BaseAgent, SybilManipulator, InfluenceHubAgent

os.makedirs('results/plots', exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
CB = ['#0077BB', '#EE7733', '#009988', '#CC3311', '#33BBEE', '#EE3377']
sns.set_palette(CB)

def plot_time_series(sim_df: pd.DataFrame, title: str) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(title, fontsize=16)
    for i, (c, n, ax) in enumerate([('entropy', 'System Entropy', axs[0, 0]), ('kl_divergence', 'KL Divergence', axs[0, 1]), ('avg_mi', 'Average MI', axs[1, 0]), ('honest_consensus_rate', 'Honest Consensus', axs[1, 1])]):
        ax.plot(sim_df['step'], sim_df[c], color=CB[i], linewidth=2); ax.set_title(n); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(f"results/plots/{title.lower().replace(' ', '_')}_timeseries.png"); plt.close()

def plot_phase_transition(experiment_df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    df = experiment_df[experiment_df['hub_targeted'] == False]
    ycol = 'honest_consensus_rate_mean' if 'honest_consensus_rate_mean' in df.columns else 'honest_consensus_rate'
    for i, topo in enumerate(df['topology'].unique()):
        t_df = df[df['topology'] == topo]
        agg = t_df.groupby('p_liar')[ycol].mean().reset_index()
        plt.plot(agg['p_liar'], agg[ycol], marker='o', label=topo, color=CB[i % len(CB)])
        if 'honest_consensus_rate_ci_low' in t_df.columns:
            ci_low = t_df.groupby('p_liar')['honest_consensus_rate_ci_low'].mean().reset_index()
            ci_high = t_df.groupby('p_liar')['honest_consensus_rate_ci_high'].mean().reset_index()
            plt.fill_between(agg['p_liar'], ci_low['honest_consensus_rate_ci_low'], ci_high['honest_consensus_rate_ci_high'], alpha=0.2, color=CB[i % len(CB)])
    plt.title('Phase Transition: Consensus Collapse under Manipulation')
    plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7, label='Consensus Threshold')
    plt.annotate('Critical Threshold $p_c$', xy=(0.2, 0.5), xytext=(0.3, 0.6), arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))
    plt.grid(True, alpha=0.3); plt.legend(title='Topology'); plt.tight_layout(); plt.savefig('results/plots/phase_transition.png'); plt.close()

def plot_heatmap(experiment_df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    ycol = 'honest_consensus_rate_mean' if 'honest_consensus_rate_mean' in experiment_df.columns else 'honest_consensus_rate'
    sns.heatmap(experiment_df[experiment_df['hub_targeted'] == False].pivot_table(values=ycol, index='topology', columns='p_liar', aggfunc='mean'), annot=True, cmap='RdYlGn', vmin=0, vmax=1, fmt=".2f")
    plt.title('Heatmap: Honest Consensus Rate'); plt.tight_layout(); plt.savefig('results/plots/heatmap.png'); plt.close()

def plot_network_state(G: nx.Graph, agents: Dict[int, BaseAgent], title: str) -> None:
    plt.figure(figsize=(10, 10))
    pos = nx.kamada_kawai_layout(G)
    b, s, sh = [], [], []
    for n in G.nodes():
        b.append(agents[n].q if n in agents else 0.5)
        if n not in agents: s.append(50); sh.append('o')
        elif isinstance(agents[n], SybilManipulator): s.append(400); sh.append('D')
        elif agents[n].is_manipulator: s.append(300); sh.append('s')
        else: s.append(100); sh.append('o')
    nx.draw_networkx_edges(G, pos, alpha=0.2)
    for shape in set(sh):
        nl = [n for i, n in enumerate(G.nodes()) if sh[i] == shape]
        nx.draw_networkx_nodes(G, pos, nodelist=nl, node_color=[b[i] for i, n in enumerate(G.nodes()) if sh[i] == shape], cmap=plt.cm.RdYlGn, vmin=0, vmax=1, node_size=[s[i] for i, n in enumerate(G.nodes()) if sh[i] == shape], node_shape=shape)
    plt.title(title); plt.axis('off'); plt.tight_layout(); plt.savefig(f"results/plots/{title.lower().replace(' ', '_')}_network.png"); plt.close()

def plot_targeted_vs_random(experiment_df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    ycol = 'honest_consensus_rate_mean' if 'honest_consensus_rate_mean' in experiment_df.columns else 'honest_consensus_rate'
    sns.lineplot(data=experiment_df[experiment_df['topology'] == 'scale_free'], x='p_liar', y=ycol, hue='hub_targeted', marker='s')
    plt.title('Scale-Free Network: Targeted vs Random Manipulation'); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig('results/plots/targeted_vs_random.png'); plt.close()

def plot_information_flow(sim_df: pd.DataFrame, title: str) -> None:
    fig, axs = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(title, fontsize=16)
    for i, (c, n, ax) in enumerate([('entropy', 'System Entropy', axs[0, 0]), ('kl_divergence', 'KL Divergence', axs[0, 1]), ('avg_mi', 'Average MI', axs[1, 0]), ('honest_consensus_rate', 'Honest Consensus', axs[1, 1]), ('fisher_information', 'Fisher Information', axs[2, 0]), ('polarization_index', 'Polarization Index', axs[2, 1])]):
        if c in sim_df.columns:
            ax.plot(sim_df['step'], sim_df[c], color=CB[i % len(CB)], linewidth=2); ax.set_title(n); ax.grid(True, alpha=0.3)
            if c == 'honest_consensus_rate': ax.axhspan(0, 0.5, color='red', alpha=0.1)
    plt.tight_layout(); plt.savefig(f"results/plots/{title.lower().replace(' ', '_')}_info_flow.png"); plt.close()

def plot_agent_trajectories(sim_history: list, agents: Dict[int, BaseAgent], n_sample: int = 20) -> None:
    plt.figure(figsize=(12, 6))
    for nid in np.random.choice(list(agents.keys()), size=min(n_sample, len(agents)), replace=False):
        a = agents[nid]
        plt.plot(range(len(a.belief_history)), a.belief_history, color='blue' if isinstance(a, InfluenceHubAgent) else ('red' if a.is_manipulator else 'green'), alpha=0.3, linewidth=1)
    plt.title('Agent Belief Trajectories'); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig('results/plots/agent_trajectories.png'); plt.close()

def plot_sybil_comparison(sybil_df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    xcol = 'p_liar' if 'p_liar' in sybil_df.columns else 'p_adversarial'
    sns.barplot(data=sybil_df, x=xcol, y='honest_consensus_rate', hue='is_sybil', palette=[CB[0], CB[3]])
    plt.title('Sybil Attack vs Standard Manipulation'); plt.tight_layout(); plt.savefig('results/plots/sybil_comparison.png'); plt.close()

def plot_intervention_effect(intervention_df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=intervention_df, x='p_liar', y='honest_consensus_rate', hue='intervention', marker='o')
    plt.title('Effect of Truth Injection Intervention'); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig('results/plots/intervention_effect.png'); plt.close()

def plot_epsilon_sweep(epsilon_df: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    sns.lineplot(data=epsilon_df, x='epsilon', y='honest_consensus_rate', hue='topology', marker='o', ax=axs[0])
    axs[0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.7)
    axs[0].set_title('Manipulation Budget vs Network Resilience')
    sns.lineplot(data=epsilon_df, x='epsilon', y='polarization_index', hue='topology', marker='s', ax=axs[1])
    axs[1].set_title('Polarization vs Manipulation Budget')
    plt.tight_layout(); plt.savefig('results/plots/epsilon_sweep.png'); plt.close()

def plot_adaptive_vs_strategic(adaptive_df: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    sns.lineplot(data=adaptive_df, x='p_adversarial', y='honest_consensus_rate', hue='manipulator_type', marker='o', ax=axs[0])
    axs[0].set_title('Strategic vs Adaptive Manipulator')
    adapt_only = adaptive_df[adaptive_df['manipulator_type'] == 'adaptive']
    if not adapt_only.empty:
        mode_cols = [c for c in ['mode_stealth', 'mode_normal', 'mode_aggressive'] if c in adapt_only.columns]
        if mode_cols:
            mode_df = adapt_only.groupby('p_adversarial')[mode_cols].mean()
            mode_df = mode_df.div(mode_df.sum(axis=1), axis=0)
            mode_df.plot(kind='bar', stacked=True, ax=axs[1], color=[CB[2], CB[0], CB[3]])
            axs[1].set_title('Adaptive Manipulator Modes')
            axs[1].set_ylabel('Fraction of Time in Mode')
    plt.tight_layout(); plt.savefig('results/plots/adaptive_vs_strategic.png'); plt.close()

def plot_wmsr_defense(wmsr_df: pd.DataFrame) -> None:
    topologies = wmsr_df['topology'].unique()
    fig, axs = plt.subplots(1, len(topologies), figsize=(5 * len(topologies), 5))
    if len(topologies) == 1: axs = [axs]
    for i, topo in enumerate(topologies):
        sub = wmsr_df[wmsr_df['topology'] == topo]
        sns.lineplot(data=sub, x='p_liar', y='honest_consensus_rate', hue='wmsr_f', marker='o', ax=axs[i], palette=CB[:len(sub['wmsr_f'].unique())])
        axs[i].set_title(f'W-MSR Defense: {topo}')
        axs[i].axhline(y=0.5, color='gray', linestyle='--', alpha=0.7)
    plt.tight_layout(); plt.savefig('results/plots/wmsr_defense.png'); plt.close()
