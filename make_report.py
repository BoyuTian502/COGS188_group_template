from pathlib import Path
import base64,json,re
import nbformat as nb
import pandas as pd
import mistune
from weasyprint import HTML,CSS
P=Path(__file__).resolve().parent;R=P/'results';F=P/'figures';s=pd.read_csv(R/'summary.csv');t=pd.read_csv(R/'tuning.csv')
cells=[]
def add(txt):cells.append(nb.v4.new_markdown_cell(txt.strip()))
def fig(name,caption):
 c=nb.v4.new_markdown_cell(f'![Report figure](attachment:{name})\n\n{caption}');c['attachments']={name:{'image/png':base64.b64encode((F/name).read_bytes()).decode()}};cells.append(c)
add('''# Risk-Aware Robot Navigation in Dynamic and Stochastic Environments
### A Comparative Study of A*, First-Visit Monte Carlo Control, and Tabular Q-Learning
**COGS 188 — Final Project**  
**Repository:** [COGS188_group_template](https://github.com/BoyuTian502/COGS188_group_template)

**Group members:** Sanchez Johanna · Boyu Tian · Sirui Chen

> **Implementation status:** This report uses an independently implemented, executed version of the uploaded proposal. The original repository's main branch contained the proposal and course templates, but no experiment code or results when checked. The accompanying project archive contains the new implementation and actual logs. The team must review the implementation, verify authorship and course requirements, and publish the code and data to the repository before submission.''')
add('''# Abstract
This study compares heuristic planning and reinforcement learning for navigation in a dynamic, stochastic grid environment. A 24 × 24 simulator with 17 actions and four-phase moving hazards generates state transitions, episode outcomes, rewards, and timing measurements. We evaluated A* with replanning, first-visit Monte Carlo control, and tabular Q-learning across five conditions, five independent seeds, and 7,500 held-out evaluation episodes. Each reinforcement learning run received 250,000 training transitions. On the medium-hazard map, A* and Q-learning both reached 100% success without movement noise. At 20% noise, Q-learning achieved 58.8% success with 34.4% collisions, compared with A* at 35.2% success and 64.8% collisions. Monte Carlo failed to reach the goal within the training budget and timed out in every final evaluation. A* produced shorter successful paths, whereas trained tabular policies required less online decision time. These results indicate a trade-off between nominal planning efficiency, learned risk-sensitive behavior, and the difficulty of exploration; they do not establish real-world robotic safety.''')
add('''# Background
Reliable navigation requires more than minimizing geometric distance: uncertainty and changing hazards can make nominally short routes unsafe. A* combines accumulated path cost with a heuristic estimate of the remaining cost and is a useful benchmark for known maps [1]. Motion planning research emphasizes the importance of modeling motion constraints and uncertainty [2].

Reinforcement learning (RL) instead estimates action values from interaction with an environment [3]. First-visit Monte Carlo (MC) control averages complete-episode returns, whereas Q-learning uses temporal-difference bootstrapping after individual transitions [3, 4]. The latter may propagate information through the state space with less dependence on successful complete trajectories. Potential-based reward shaping can help address sparse feedback, while preserving optimal policies under the conditions of the shaping theorem [5]. In this experiment we use shaping during training only and acknowledge that finite trajectory truncation complicates its invariance guarantee.

Our proposed simulator follows the interaction principles of custom Gymnasium environments [6], but the actual independent implementation uses a lightweight Python/NumPy transition simulator with Numba-compiled algorithms instead of a registered Gymnasium environment. This keeps the comparison reproducible without requiring external simulator packages. The combination of 17 actions, four hazard phases, collision checks for intermediate cells, and stochastic execution provides a richer task than elementary maze search.''')
add('''# Problem Statement
**Research question:** How do A*, first-visit Monte Carlo control, and Q-learning differ in navigation success, safety, travel efficiency, and computational cost as action uncertainty and dynamic-hazard difficulty increase?

The problem is an episodic navigation task with a fixed start and goal in each scenario. The underlying state is (x, y, φ), where φ = t mod 4 is the hazard phase. The maximum number of state-action entries is 24 × 24 × 4 × 17 = **39,168**, including invalid/unreachable positions. Episode time limits are imposed externally; remaining time is not included in the state representation. Policies are map-specific and are not evaluated for transfer to unseen maps.

| Environment component | Actual experimental specification |
|---|---|
| Map and endpoints | 24 × 24; start (1,1), goal (22,22); 48 static wall cells |
| Actions | Eight directions × one or two cells, plus wait (17) |
| Hazard schedule | Four phases; 3, 6 or 9 hazard cells per phase |
| Movement noise | p = 0, 0.10 or 0.20; on a movement error, fail to move or rotate ±45° with equal probability; wait is not noisy |
| Episode ending | Goal, any collision, or 250-action time limit |
| Cost and reward | Negative intended Euclidean movement length; wait costs 0.5; goal +100; collision −100 |
| Discount | γ = 0.99 |

A two-cell action advances the phase once and checks each traversed cell against walls and current-phase hazards. Diagonal movement cannot cut through wall corners. The destination is also checked against the next hazard phase. The goal must be reached at the end of the action without a collision. A collision is terminal and includes out-of-bounds, wall, or hazard contact. These reward, noise, and timing rules are explicit implementation choices for the proposal, rather than parameters previously confirmed by the group.

**Hypotheses:** (H1) A* is effective and path-efficient with reliable movement. (H2) learned policies may reduce collision frequency under uncertainty at the expense of training and route length. (H3) Q-learning may learn more effectively than complete-episode MC with a fixed transition budget. These are evaluated against observed outcomes, not assumed to be true.''')
add('''# Data
All data were generated from the accompanying simulator, not from a human-subject or external dataset. Map configurations and random seeds are recorded in `results/config.json`. The actual code and CSV logs are included in the accompanying project archive; the repository above is their intended publication location.

| Dataset / file | Actual observations | Variables |
|---|---:|---:|
| `training_episodes.csv` | 1,330,920 training episodes; 12,500,000 final-training transitions | 9 |
| `evaluation_episodes.csv` | 7,500 held-out episodes across runs | 11 |
| `evaluation_transitions.csv` | 840,520 evaluation transitions | 12 |
| `tuning.csv` | 14 development runs, 700 evaluation episodes; 3,500,000 training steps | 7 |
| `training_cost.csv` | 50 final RL training runs | 6 |

The episode is the unit for success, collision, return, and route length; the independent training/evaluation seed is the unit for variability. Transition records include the density, noise, algorithm, seed, episode, step, current state, action, sampled outcome, successor state, base reward, and event. State IDs encode position and phase as ((φ × 24 + y) × 24 + x). Event codes are 0 (nonterminal or timeout at episode level), 1 (goal), and 2 (collision). Movement outcomes are 0 (intended), 1 (failure), 2 (clockwise), and 3 (counterclockwise). Training logs store episode summaries rather than all individual training transitions, to reduce storage requirements.

**Quality checks.** We checked transition-table dimensions, wait and two-cell movement, intermediate hazard detection, wall collisions, failure transitions, goal termination, heuristic consistency, a successful deterministic A* rollout, and nonzero updates for both RL algorithms. The analysis additionally checks episode key uniqueness, the 12.5 million final training-step total, mutually exclusive episode outcomes, and agreement between the evaluation-transition count and episode step counts. All checks passed. Trajectories are correlated, and transitions are not treated as independent statistical replicates.''')
add('''# Proposed Solution / Methods
### A* with replanning
The benchmark searches the time-expanded graph over (x, y, φ). Each search expands nominal (no-error) actions, excludes predicted collision transitions, and uses f(n) = g(n) + h(n), where g is accumulated intended movement cost and h is Euclidean distance to the goal. Since each legal movement costs at least its Euclidean displacement, the heuristic is a lower bound for the nominal cost; wait has positive cost. We checked heuristic consistency over the nominal transition table. The planner selects the first action of the least-cost route, observes the realized successor, and recomputes the route at every decision. If no nominal route exists, it waits. A* knows the fixed wall and hazard schedules, but does not know which random movement outcome will occur. It does not optimize the full stochastic MDP.

### First-visit Monte Carlo control
For each fixed condition and seed, Q-values start at zero. An ε-greedy policy with random tie-breaking generates episodes. For each state-action pair's first occurrence in the episode, MC computes the discounted shaped return G and updates its sample average: Q ← Q + (G − Q)/N(s,a), where N counts first visits across episodes. The capped or budget-truncated trajectory is used as the observed return, without a bootstrap. During evaluation, the greedy policy is frozen. MC does not access the transition model for its action-value updates.

### Tabular Q-learning
Q-learning also starts from a zero table and uses ε-greedy exploration with random tie-breaking during training. It updates after each observed transition using

**Q(s,a) ← Q(s,a) + α [r′ + γ max Q(s′,a′) − Q(s,a)].**

The target excludes bootstrapping at a goal or collision. At an artificial step or training-budget limit, the next-state estimate is retained. The greedy policy is frozen for evaluation, with deterministic first-index tie-breaking for both RL methods.

### Training reward and exploration
Both RL methods receive the same training-only potential-based shaping: r′ = r + γΦ(s′) − Φ(s), with Φ(s) = −2 d(s, goal) and Euclidean distance d. The terminal potential is zero for goal and collision. For truncated episodes the successor potential is not forced to zero; MC still uses the finite observed shaped return. Thus exact shaping invariance is not asserted for the truncated learning procedures. All reported returns use the original, unshaped reward. A* plans on nominal movement costs and known collision constraints, not on the shaped reward.''')
add('''### Experimental protocol and model selection
We trained independently for each of five conditions: medium hazards at p = 0, 0.10, 0.20, plus low and high hazards at p = 0.10. The three hazard densities share one wall layout and differ in the number of moving hazards. The optional 30 × 30 map was not implemented. Each final RL run used exactly 250,000 simulator transitions; the last trajectory may be truncated at that budget. The five final training seeds were 11, 22, 33, 44, and 55. Evaluation used the same fixed start, phase zero, and independent random streams (seed + 20,000), with 100 episodes per seed and condition for each algorithm. The noise draws were aligned by episode and decision index across algorithms, even if their paths diverged.

Hyperparameters were selected on the medium-hazard, 10%-noise condition using two disjoint development seeds (101 and 102), with 50 held-out development episodes each. MC tested ε = 0.10, 0.20, 0.30; Q-learning tested four (α, ε) combinations. γ was fixed at 0.99. Selection maximized average development success, then minimized collisions, then maximized base return. Final evaluation seeds were not used for selection. The search was intentionally limited and no claim of globally optimal hyperparameters is made.

Implementation uses Python, NumPy, Numba and Matplotlib/Pandas. Reproducibility commands are `python experiment.py` followed by `python analyze.py`. The simulation uses precomputed transition tables internally for efficiency, but MC and Q-learning receive one sampled transition per interaction; only A* uses the nominal model for planning.''')
add('''# Evaluation Metrics
| Metric | Definition and aggregation |
|---|---|
| Goal success rate ↑ | Number of goal-terminal episodes / all episodes |
| Collision rate ↓ | Number of collision-terminal episodes / all episodes |
| Timeout rate ↓ | Number of episodes ending at the 250-action cap without goal or collision / all episodes |
| Mean discounted base return ↑ | Mean across episodes of Σ γ^t r_t, excluding shaping |
| Successful path efficiency ↓ | Mean number of actions and actual traveled distance, conditional on success; not defined when no episode succeeds |
| Decision latency ↓ | Sum of decision wall-clock milliseconds / decisions within each seed; then average across seeds |
| Training cost ↓ | Fixed simulator transition budget and measured training-kernel wall-clock time per seed |

For success and collision rates, we report the mean and sample standard deviation across five seed-level rates. This reflects run-to-run variability, not a confidence interval or a significance test. Return and timeout rates also average across seeds. Successful path statistics pool successful episodes, so they are interpreted together with goal success. A* additionally records expanded nodes per decision. Training timing excludes simulator construction, Numba compilation, tuning, file output, and analysis; evaluation latency includes the action-selection call but excludes environment stepping. Timing is specific to the measured CPU implementation and is not a portable deployment benchmark.''')
add('''# Results
### 1. Environment and deterministic benchmark
Figure 1 shows the actual medium-hazard map at phase zero and the successful trajectory produced by A* under deterministic movement. The route demonstrates that the full 24 × 24 task is solvable with the implemented action definitions. Hazards move through four phases; the figure is a snapshot, not a claim that the hazard cells remain fixed along the path.''')
fig('map.png','Figure 1. Actual map and observed A* trajectory from seed 11, medium hazards, zero noise. Positions of hazards are shown at phase zero.')
add('''### 2. Learning curves and hyperparameter selection
The main learning comparison uses equal numbers of simulator transitions rather than equal numbers of episodes, because algorithms may terminate episodes at different times. Figure 2 shows behavior-policy training statistics on the medium-hazard map at 10% movement noise. Q-learning achieved some successful training episodes, while MC never reached the goal in any final training condition. Both methods experienced many terminal collisions during exploration. The frozen greedy evaluation therefore provides a separate measure of deployment behavior, not a direct continuation of the exploratory training curve.''')
fig('learning.png','Figure 2. Mean training base return and success across five seeds in 25,000-step bins; shaded bands show one sample standard deviation. Episodes are assigned to bins by their ending transition count.')
rows=[]
for (alg,a,eps),x in t.groupby(['algorithm','alpha','epsilon']):
 sel=(alg=='MC' and eps==.3) or (alg=='Q-Learning' and a==.1 and eps==.1)
 rows.append(f"| {alg} | {'—' if alg=='MC' else f'{a:.2f}'} | {eps:.2f} | {x.success.mean()*100:.1f}% | {x.collision.mean()*100:.1f}% | {x['return'].mean():.2f} | {'Yes' if sel else 'No'} |")
add('''**Table 1. Development-set hyperparameter selection (two seeds per configuration).**

| Method | α | ε | Success | Collision | Return | Selected |
|---|---:|---:|---:|---:|---:|---|
'''+ '\n'.join(rows)+'''

Q-learning selected α = 0.10, ε = 0.10, with 84% mean development success. MC selected ε = 0.30 by the tie-breaking criteria, but none of its tested settings achieved goal success. Thus its selected configuration is the best among these unsuccessful development candidates, not a validated navigation solution. The MC learning rate is not a constant hyperparameter: the implementation uses 1/N(s,a).''')
add('''### 3. Main comparison: robustness to movement noise
**Table 2. Medium-hazard evaluation outcomes (500 episodes per algorithm per noise level).**

| Noise | Algorithm | Success (mean ± SD) | Collision (mean ± SD) | Timeout | Mean return |
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(f"| {r.noise*100:.0f}% | {r.algorithm} | {100*r.success:.1f} ± {100*r.success_sd:.1f}% | {100*r.collision:.1f} ± {100*r.collision_sd:.1f}% | {r.timeout*100:.1f}% | {r.ret:.2f} |" for r in s.query("density=='medium'").itertuples())+'''

At zero noise A* and Q-learning both achieved 100% success and no collisions; A* obtained a higher return. As noise increased, A* success fell from 100% to 60.4% and then 35.2%, with corresponding collision increases. At 10% noise, Q-learning reduced collisions to 13.0% versus 39.6% for A*, but its success was lower (49.0%) because 38.0% timed out. At 20% noise, Q-learning achieved 58.8% success and 34.4% collisions versus A* at 35.2% and 64.8%. The large across-seed variation for Q-learning (44.6 percentage points of success SD at 10% noise) prevents a claim of uniformly reliable performance. The nonmonotonic Q-learning success pattern may reflect independent map-specific training and seed variability, not a causal benefit from adding noise.''')
fig('noise.png','Figure 3. Success and collision versus movement noise on the medium-hazard map. Error bars are one sample SD across five seeds, not confidence intervals.')
add('''### 4. Hazard density and failure modes
At fixed 10% movement noise, Q-learning success was 82.8%, 49.0%, and 72.0% at low, medium, and high hazard density, respectively. A* success was 60.2%, 60.4%, and 51.8%. The hazard layouts are not independent random maps, so density should be interpreted as a change in these specific configurations, not a general density-performance law. MC timed out in all 2,500 final evaluations across the five conditions; its zero evaluation collision rate does not demonstrate successful or safe navigation. The training log shows no goal-terminal MC episodes, which is consistent with a difficult exploration problem and a policy favoring low-cost inaction or cycling. We do not infer that first-visit MC is intrinsically incapable of the task.''')
fig('density.png','Figure 4. Actual success, collision, and timeout proportions for the three hazard densities at 10% movement noise (500 episodes per algorithm and density).')
add('''### 5. Task and computational efficiency
**Table 3. Medium-hazard path and computation metrics.** Decision times average per-seed milliseconds per action; successful path metrics are pooled across successful episodes. A* has no learning phase; MC and Q-learning each train on 250,000 transitions per seed.

| Noise | Method | Successful actions | Distance (cells) | Decision (ms/action) | Training (s/run) |
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(f"| {r.noise*100:.0f}% | {r.algorithm} | {'—' if pd.isna(r.successful_steps) else f'{r.successful_steps:.1f}'} | {'—' if pd.isna(r.successful_distance) else f'{r.successful_distance:.1f}'} | {r.latency_ms:.4f} | {'N/A' if pd.isna(r.training_seconds) else f'{r.training_seconds:.4f}'} |" for r in s.query("density=='medium'").itertuples())+'''

A* took 21.0 actions on successful deterministic routes, compared with 24.0 for Q-learning. At 20% noise, successful A* routes averaged 24.1 actions while Q-learning averaged 54.7. The latter's extra movement may reflect risk avoidance or inefficient learned behavior; path length alone cannot distinguish them. A* expanded approximately 237, 269, and 309 nodes per decision as medium-map noise increased. The trained Q-table uses a direct lookup and argmax rather than search; at 10% noise, A* decision latency was approximately 0.1115 ms compared with 0.0015 ms for Q-learning. However, the RL methods spent 250,000 interactions per training run, so inference speed is not total computational cost. The unusually short measured training times are compiled simulator/kernel times, not end-to-end experimental duration. Runs used an Intel Xeon Platinum 8573C CPU; the timing excludes initial JIT compilation and table construction.''')
add('''# Discussion
### Interpreting the results
**Planning is a strong deterministic baseline, but collision avoidance under uncertain movement is harder.** H1 is supported by A*'s 100% deterministic success, shortest observed successful paths, and higher deterministic return. Its nominal graph search can replan after a deviation but cannot undo a terminal collision that happens during the deviation. This explains why replanning alone does not guarantee stochastic safety.

**Q-learning trades route efficiency and training cost for potentially improved collision avoidance.** H2 is partially supported: at 20% noise Q-learning had higher success and fewer collisions than A*. At 10% medium-hazard noise, however, fewer collisions coexisted with lower success and more timeouts. The high variability makes it inappropriate to claim universal superiority. A more informative safety comparison reports success, collision, timeout, and return together.

**Complete-episode learning struggled in this sparse-success setting.** H3 is supported for the implemented configurations and training budget: Q-learning reached the goal in training and evaluation, whereas MC did not. MC averages sampled returns under an exploratory policy; frequent collisions and no successful trajectories provide little evidence about useful routes. Q-learning bootstraps and was more effective here, but the result also reflects exploration, initialization, shaping, and truncation choices. It is not a proof of general superiority of TD methods.

### Limitations
Only one static wall layout with three hazard schedules was tested; the policies were trained separately and no unseen-map transfer was measured. The simulator simplifies physical robot dynamics and treats phase as observable. The external 250-step limit is not part of the state and MC handles finite returns differently from Q-learning at truncation. The reward coefficients, shaping scale, fixed start, and limited hyperparameter grid may favor some behaviors over others. We did not compare a no-shaping ablation, an explicitly stochastic risk-aware planner, or a 30 × 30 map. Five seeds provide useful variability estimates, but the study does not establish statistical significance. The timing benchmarks measure optimized code on one machine and omit startup and data-output costs. The independent implementation uses a lightweight simulator rather than the proposed registered Gymnasium interface.

### Future work
Evaluate more procedurally generated maps, use a validation set of map configurations, and increase or vary training budgets. For MC, test exploring starts, curriculum learning, decaying exploration, and alternative shaping/timeout treatments before concluding that it is unsuitable. For planning, compare an explicitly stochastic planner or risk-aware expected-cost model against nominal A*. Evaluate a no-shaping control and a risk-penalty sensitivity study. A continuous robotics simulator and explicit safety constraints could provide more realistic evidence before any physical deployment.

### Ethics & Privacy
All observations are synthetic; no human subjects, personal records, or identifiable user data are collected. The main concern is overstating safety. Reporting collision and timeout rates independently of reward helps expose policies that avoid danger by failing to make progress. These results cannot establish safety for real robots: deployment would require validated dynamics, sensing, fault handling, human oversight, and safety controls. Publishing settings, seeds, failures, and evaluation scripts supports transparency and reproducibility. The repository should include the actual implementation and results, not only the original proposal.

### Conclusion
In this implementation, A* was an effective deterministic planner with short routes, while Q-learning sometimes achieved better success and fewer collisions under stochastic movement at a substantial interaction budget and with seed-dependent performance. First-visit MC did not solve the task under the tested configuration. These findings illustrate that nominal path efficiency, stochastic safety, and computational requirements must be evaluated jointly. Future work should focus on exploration improvements, stronger stochastic planning baselines, and validation across more realistic and diverse environments.''')
# preserve all reference details from source, use citation numbers as inline refs.
add('''# Footnotes / References
[1] Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics, 4*(2), 100–107. [DOI](https://doi.org/10.1109/TSSC.1968.300136).

[2] LaValle, S. M. (2006). *Planning Algorithms*. Cambridge University Press. [Book](https://lavalle.pl/planning/).

[3] Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. [Book](https://mitpress.mit.edu/9780262039246/reinforcement-learning/).

[4] Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*, 279–292. [DOI](https://doi.org/10.1007/BF00992698).

[5] Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *Proceedings of the 16th International Conference on Machine Learning*, 278–287. [Paper](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).

[6] Farama Foundation. (n.d.). *Gymnasium Documentation: Create a Custom Environment*. [Documentation](https://gymnasium.farama.org/introduction/create_custom_env/).''')
# Escape literal A* tokens so Markdown never interprets the asterisk as emphasis.
for c in cells:
    c.source=c.source.replace('A*', r'A\*')
# Notebook is self-contained for reading, figures embedded.
notebook=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
nb.validate(notebook);nb.write(notebook,P/'FinalProject_RiskAwareNavigation.ipynb')
# HTML/PDF use same notebook content; numbered citations are linked to bibliography.
md=mistune.create_markdown(plugins=['table'],escape=False)
parts=[]
for i,c in enumerate(cells):
 txt=c.source
 if i!=len(cells)-1:txt=re.sub(r'(?<!\[)\[([1-6])\](?!\()',r'<a href="#ref\1">[\1]</a>',txt)
 else:txt=re.sub(r'^\[([1-6])\]',r'<span id="ref\1">[\1]</span>',txt,flags=re.M)
 txt=txt.replace('attachment:','figures/')
 body=md(txt)
 parts.append(f'<section class="cell {"title" if i==0 else ""}">{body}</section>')
html='<!doctype html><html lang="en"><meta charset="utf-8"><body>'+''.join(parts)+'</body></html>'
css='''@page {size: Letter; margin: 0.68in 0.72in 0.72in; @bottom-left {content: "COGS 188  |  Risk-Aware Navigation"; color:#596674; font-size:8pt;} @bottom-right {content: "Page " counter(page);color:#596674;font-size:8pt;}} body{font-family:"DejaVu Sans",sans-serif;font-size:9.6pt;line-height:1.39;color:#182330;} h1{font-size:17pt;color:#153a55;margin:17pt 0 7pt;break-after:avoid;} h3{font-size:12pt;color:#214c68;margin:12pt 0 5pt;break-after:avoid;} .title h1{font-size:25pt;line-height:1.15;margin:0 0 8pt;} .title h3{font-size:13pt;font-weight:normal;} p{margin:0 0 7pt;orphans:3;widows:3;} a{color:#15617d;text-decoration:none;} blockquote{margin:10pt 0;padding:7pt 10pt;border-left:3pt solid #b67527;background:#f5f1e7;font-size:8.6pt;} blockquote p{margin:0;} table{break-inside:avoid;width:100%;border-collapse:collapse;font-size:8.25pt;line-height:1.3;margin:8pt 0 10pt;} th{background:#24485e;color:white;font-weight:bold;text-align:left;} th,td{padding:5pt 5pt;border-bottom:0.55pt solid #cad5de;vertical-align:top;} tr:nth-child(even) td{background:#f2f6f8;} tr{break-inside:avoid;} thead{display:table-header-group;} p:has(+table){break-after:avoid;} img{display:block;max-width:100%;max-height:2.85in;margin:6pt auto 0;} img[src$="map.png"]{max-height:2.4in;} .cell:has(img){break-inside:avoid;} .cell:last-child{break-inside:avoid;} .cell:has(img) p:last-child{font-size:8.4pt;color:#51606e;line-height:1.35;} code{font-family:"DejaVu Sans Mono";font-size:8.2pt;overflow-wrap:anywhere;} strong{font-weight:bold;}'''
HTML(string=html,base_url=str(P)).write_pdf(P/'FinalProject_RiskAwareNavigation.pdf',stylesheets=[CSS(string=css)])
print('Notebook and PDF generated:',len(cells),'cells')
