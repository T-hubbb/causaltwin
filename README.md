\# CausalTwin: AI that discovers \*why\* a system is failing



A causal digital twin that learns a causal graph from sensor data, separates correlation from intervention, simulates "what-if" actions, and recommends the smallest change that prevents a predicted failure. Built for the SNH hackathon.



!\[Dashboard overview](docs/dashboard/1-overview.png)

!\[Dashboard details](docs/dashboard/2-details.png)



\*\*Demo video:\*\* YOUTUBE\_LINK\_HERE  |  \*\*Team:\*\* YOUR\_NAME\_HERE



\## The problem



Most ML models say \*"failure probability is 91%"\*. They can't say whether changing a sensor would actually help. A variable can correlate strongly with failure and do nothing when you change it, and the reverse. CausalTwin answers: \*"lowering X by N% is predicted to cut failure risk from A% to B%, while changing Z does nothing."\*



\## What it does



| Requirement | How it's implemented |

|---|---|

| Ingest time-series and event data | Observational data plus logged setpoint experiments; sliding-window re-learning |

| Discover causal relationships | PC algorithm (Fisher-z tests), oriented with experiments, v-structures, and plant knowledge |

| Separate correlation from causation | Table of correlation vs. intervention effect per variable |

| What-if simulator | `do(X = x)` counterfactuals on the live machine state |

| Predict downstream effect | Effects propagate through the learned structural model to failure risk |

| Smallest intervention | Search over single and paired knob changes, cheapest by size of change in standard deviations |

| Confidence and explanation | Bootstrap edge stability, 90% ranges, check against documented failure rules |

| Dynamic causal graph | Sliding-window re-discovery with graph diffs (detects a new causal path) |



\## Architecture



```

data ──> causal discovery (PC + background knowledge) ──> structural model

&#x20;                                                             │

&#x20;       failure model (gradient boosting on causal parents) <─┤

&#x20;                                                             ▼

&#x20;live machine state ──> what-if simulator ──> intervention search ──> recommendation

&#x20;                                                             │

&#x20;                                 bootstrap ranges + documented-rule checks

```



\## Results



\*\*1. Simulated plant (known ground truth)\*\* (`python causaltwin.py`)

\- Recovered all 9 true causal edges with 0 spurious and 0 missed.

\- Flagged the vibration sensor as correlated with failure but causally irrelevant (0.0% effect when intervened on).

\- Recommended fix predicted 91% to 30% failure risk. Replaying it in the hidden plant gave 93% to 34%.

\- Detected a new causal path (load to vibration) when the plant's behavior changed mid-stream.



\*\*2. Real dataset: AI4I 2020 Predictive Maintenance (UCI)\*\* (`python real\_data.py`)

\- Failure model hold-out ROC-AUC: \*\*0.974\*\*.

\- Tool wear correlates with failure at only 0.10, yet intervening on it changes risk by about 91%. Torque is similar (0.19 correlation, about 91% effect).

\- Example incident: failure risk \*\*92% to 5%\*\* (90% range 1% to 8%) by servicing the tool earlier.

\- Validation on 40 held-out real failures: a fix was found for \*\*40/40\*\*, and \*\*32/40 (80%)\*\* of those fixes also clear every failure rule documented by the dataset authors.



\## Run it



```

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

python causaltwin.py          # simulated plant demo

python real\_data.py           # real dataset demo

streamlit run app.py          # interactive dashboard

```



\## Limitations



\- The simulated plant is linear-Gaussian, and discovery tests can fail when variables are near-deterministic copies of each other. AI4I is also a synthetic dataset, built to resemble industrial data.

\- The real-data run has no logged experiments, so edge directions rely on plant knowledge (which variables can cause which).

\- Tool wear is cumulative, so "reduce tool wear" means servicing or replacing the tool earlier.

\- Recommendations are model predictions. They need review by an engineer before being applied to equipment.



\## Files



`causaltwin.py` engine and simulated demo | `real\_data.py` real-data adapter | `app.py` dashboard | `data/ai4i2020.csv` dataset | `docs/` screenshots and run outputs



\## Credits



AI4I 2020 Predictive Maintenance Dataset, S. Matzka (2020), UCI Machine Learning Repository, DOI 10.24432/C5HS5C, licensed CC BY 4.0.

