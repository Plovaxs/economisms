# Comparative analysis: the twelve questions

Research evidence only; the repository's research-only NO-GO status is unchanged.

The answers come from the second model arena's main study (track B, 30 draws per search) and version 1 of the
assignments. The test windows had been read before the assignment rules were written, so this is **descriptive**.
Track L (300 to 3,000 draws per search) is still running; where it could change an answer, that is said.
Sources: [ASSIGNMENT_MATRIX.md](ASSIGNMENT_MATRIX.md), [results/assignment_v1.json](results/assignment_v1.json),
[../arena_v2/RESULTS_AND_LIMITATIONS.md](../arena_v2/RESULTS_AND_LIMITATIONS.md).

**1. Which model suits each task?** Volatility: the GRU (N2, `provisional`; the BiGRU on the exploratory S&P 500
problem, `experimental`). Inflation: no model passed the rule on N1. The SARIMA chosen on validation has a 34% lower
loss than the seasonal naive rule, but Holm p is 0.075. On US inflation the TFT passed (`experimental`). Recession
and excess returns: no model was shown to beat the basic rule (base rate; historical mean). The other 20 tasks
have no benchmark here.

**2. Which family generalises best overall?** None does across tasks. Validation picked an econometric model
for N1, deep networks for N2 and N3, and a mix on the exploratory problems. On the test windows the families'
best models are within a few per cent of each other on every panel (H1 to H3 inconclusive).

**3. When did classical models do better than deep learning?** No comparison of a deep champion with a classical
champion was significant (H1 +4.4% against the deep model on N1, interval reaching +10.7%). Descriptively,
classical models led on N1 (SARIMA 0.485, SVR 0.496 against the dilated CNN 0.506) at a small fraction of the
cost. On N3 no model was significantly better than the historical mean, and 14 were significantly worse.

**4. When did deep learning do better than classical models?** Never significantly. Descriptively, the GRU had the
lowest test loss on N2 (0.448 against XGBoost 0.454, H2 −1.3%, inconclusive). In the size experiment the deep
network gained the most from more countries (N1, loss 0.598 to 0.500) but did not overtake the SVR.

**5. Do the hybrid quantum models help anywhere?** Not measurably. The circuit made the N1 hybrid TCN 13.2% worse
than the same network with a classical layer in its place (Holm p 0.0003). It made no difference worth more than 2%
on N2 and N3. Over 18 trained-circuit-against-classical-layer comparisons: 10 equivalent, 5 inconclusive,
3 worse, 0 better. All circuits are simulated without noise; nothing here concerns quantum hardware.

**6. Are the improvements statistically meaningful?** Against the basic rules: yes for volatility (46 of 53
models better on N2, 51 of 55 on the exploratory volatility problem), and for the TFT on US inflation. Not for the
other panels. Between families: no.

**7. Are improvements worth their cost?** On N2 the GRU's fit took 24 s and its search 1,975 s, against XGBoost's
0.25 s and 108 s, for a 1.3% difference that is inside the noise. On N1 the dilated CNN cost about 150 times
SARIMA's fit time and was less accurate on the test window. The Pareto fronts (loss against fit time) in the matrix
show this per panel.

**8. Which models stay reliable under stress and distribution shifts?** Partly answered. In the walk-forward
re-evaluation (refits as the test window advances) none of the six comparisons was significant, and the N1 circuit deficit shrank
to +4.3% (p 0.26). The regime split of the Track L champions (exploratory, rules committed first in
[ROBUSTNESS_PROTOCOL.md](ROBUSTNESS_PROTOCOL.md); [REGIME_SPLIT.md](REGIME_SPLIT.md), 2026-12-26): on N2 every
model's advantage over persistence disappears in turbulent months (LSTM -0.8%, interval -17.1% to +4.7%) and
sits in calm ones (-37.0%); on N1 SARIMA beats the seasonal naive rule in every group; on N3 no role model beats
the expanding mean in any group. Synthetic stress tests are **deferred**: they need the champions refitted.

**9. Which models are unstable or fail?** No job failed (0 of 339 searches, 0 of 362 evaluations). The least
stable model across seeds among the named champions is the N1 hybrid TCN (test loss standard deviation 0.143 over
five seeds, against 0.010 for the dilated CNN).

**10. How sensitive are the rankings?** To the weights: very. Under the fixed profiles accurate models rank first.
Over all weight vectors a basic rule ranks first under 29% to 64% of them on five of the seven panels, because it
costs nothing and has no seed spread. To validation noise: the N1 deep champion named on validation was not the
best deep model on the test window. To the search budget: pending Track L.

**11. Which configurations should ECONOSIM use?** For volatility, the GRU with the settings in matrix section 5,
as `provisional` research evidence only. For every other task, the router returns `insufficient_evidence` or the
basic rule's name, and nothing should be described as deployed.

**12. Which tasks lack evidence?** Twenty of the 24: PPI, GDP, crisis, distributional forecasting as a task, interest
rates, monetary policy, exchange rates, sovereign, credit, liquidity and systemic risk, commodities, unemployment,
consumer behaviour, sentiment, portfolio risk, asset allocation, scenario analysis, regimes and capital flows. The
matrix lists the related findings for twelve of them. Each would need its own data and its own pre-registered
benchmark before a model could be assigned.
