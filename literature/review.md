# Literature Review: Forecasting Emergency Medical Services (EMS) Incidents

**Date:** March 2026

---

## 1. Introduction

Emergency Medical Services (EMS) systems are critical infrastructure responsible for delivering timely prehospital care. Accurate forecasting of EMS incident demand—the when, where, and how much of emergency calls—directly impacts resource allocation, ambulance deployment, response times, and ultimately patient survival. The primary goal of EMS agencies is to effectively allocate ambulances and personnel to provide sufficient geographic coverage while minimizing response times, with practitioners depending on call volume forecasts to develop staffing and dynamic redeployment plans as demand fluctuates spatially and temporally (Wong & Lin, 2021; Rezaei & Ingolfsson, 2024).

This review synthesizes the current state of research on EMS incident forecasting, spanning traditional statistical methods, machine learning and deep learning approaches, spatiotemporal models, simulation frameworks, and emerging paradigms. We organize the literature thematically, assess methodological strengths and limitations, and identify critical gaps that present opportunities for future research.

---

## 2. Scope and Review Context

Two recent comprehensive surveys anchor this review. Ferreira et al. (2025) published a state-of-the-art review in *ACM Computing Surveys* that systematically compares time series, regression, neural network, and non-parametric approaches using real emergency call data supplemented with meteorological, demographic, and event-related variables—evaluating models at both yearly and daily granularities. Fernández et al. (2025) in *Health Care Management Science* reviewed 156 research articles on forecasting in unscheduled healthcare services, proposing a novel taxonomy for characterizing forecasting processes across emergency departments, ambulance services, and other unplanned care contexts. Earlier, Aringhieri et al. (2017) provided a broad operations research perspective on EMS challenges in *Computers & Operations Research*.

---

## 3. Traditional Statistical and Time Series Approaches

### 3.1 ARIMA and Seasonal Decomposition

The foundational work by Channouf et al. (2007), published in *Health Care Management Science*, developed autoregressive and doubly-seasonal ARIMA models with special-day effects for EMS call volumes in Calgary, Alberta. Their analysis identified key features of EMS time series: positive trend, daily/weekly/yearly seasonal cycles, special-day effects (holidays, major events), and positive autocorrelation. The doubly-seasonal ARIMA model captured both within-day and within-week cycles, establishing a methodological baseline that persists in the literature. Bayesian optimization of ARIMA hyperparameters has also been explored to improve model specification (Wong & Lin, 2024).

### 3.2 Singular Spectrum Analysis and Hybrid Methods

Vile et al. (2012) applied singular spectrum analysis (SSA) to ambulance demand prediction, decomposing the time series into trend, oscillatory, and noise components. Baker & Fitzpatrick (2009) conducted a comparative study of EMS call volume predictions using multiple statistical approaches, establishing early performance benchmarks. More recently, Steins et al. (2023) proposed a benchmark model for forecasting daily ambulance demand in England and Wales that combines Facebook's Prophet and Regression with ARIMA errors (RegARIMA), with both methods flexible enough to incorporate special calendar events such as national holidays.

### 3.3 Hierarchical and Ensemble Time Series

Rostami-Tabar & Hyndman (2025) investigated hierarchical time series forecasting for EMS in the *Journal of Service Research*, exploring whether reconciling forecasts across spatial and temporal hierarchies improves prediction. Critically, Rezaei & Ingolfsson (2024) found that for tactical EMS planning, including a weekly seasonal component is important, but multiplicative seasonality shows no benefit over additive seasonality, adding trend or ARMA error components does not improve performance, and hierarchical reconciliation does not help at the resolution relevant for tactical planning. Their key conclusion—that simple, interpretable methods perform comparably to complex ones—carries significant practical implications.

---

## 4. Machine Learning Approaches

### 4.1 Ensemble Tree Methods

Ensemble learning methods have emerged as dominant approaches for EMS demand forecasting. Rodrigues et al. (2024) in *Computers & Industrial Engineering* identified Gradient Boosting and AdaBoost as the most accurate algorithms, with hyperparameter tuning via Random Search and Genetic Algorithms. Wong & Lin (2021) used multi-layer perceptron (MLP) artificial neural networks with feature selection via ensemble-based decision trees and K-Means clustering for spatial partitioning to generate spatially distributed hourly call volume predictions. The Ferreira et al. (2025) survey confirmed that ensemble models including XGBoost, LightGBM, CatBoost, and Histogram-based Gradient Boosting consistently perform well across multiple EMS datasets.

### 4.2 Feature Engineering

A consistent finding across ML studies is the importance of feature engineering. Calendar and temporal features (hour of day, day of week, month, holidays, special events such as sporting matches) form the backbone of most models. Meteorological variables—particularly temperature, humidity, and atmospheric pressure—have been shown to improve forecasts, especially at the 1- to 7-day horizon (Lin et al., 2020). Demographic data and date-specific features (Mother's Day, Independence Day, soccer finals) also contribute predictive power. Variable selection techniques including Lasso, correlation coefficients, recursive feature elimination (RFE), and random forest feature importance (RFFI) are employed to reduce dimensionality (Ferreira et al., 2025).

### 4.3 Prehospital Acuity and Triage Prediction

Beyond volume forecasting, machine learning has been applied to predict clinical acuity and the need for critical interventions. Kang et al. (2020) developed an AI algorithm to predict critical care needs in prehospital EMS settings, published in *Scandinavian Journal of Trauma, Resuscitation and Emergency Medicine*. Sun et al. (2022) in *npj Digital Medicine* demonstrated real-time ML-based prediction of hospital admission for emergency patients, while Kim et al. (2021) in *Scientific Reports* predicted hospitalization from the emergency department using artificial intelligence.

---

## 5. Deep Learning Approaches

### 5.1 Recurrent Neural Networks and LSTMs

Long Short-Term Memory (LSTM) networks have been extensively applied to emergency demand forecasting. Kim et al. (2019) developed a deep stacked architecture combining LSTM, Gated Recurrent Units (GRU), and simple RNNs, achieving 94.28–94.59% accuracy for daily ED visit predictions. Parker et al. (2020) used LSTM networks specifically for ED wait time prediction, reducing mean absolute error by 9.7% compared to linear regression. Rodríguez et al. (2023) introduced contextual variables into improved recurrent neural networks to enhance long-term ED arrival forecasting.

### 5.2 Convolutional Neural Networks

Chen et al. (2023) proposed a novel CNN architecture that transforms EMS time series data into heatmap representations for ambulance demand prediction, outperforming state-of-the-art methods and industry practice by more than 9%. This approach leverages the spatial pattern recognition capabilities of CNNs by encoding temporal and spatial demand patterns as image-like inputs.

### 5.3 Graph Neural Networks and Attention Mechanisms

The most recent advances integrate graph-based architectures with attention mechanisms to capture spatial dependencies in EMS networks. Díaz et al. (2025) in *Heliyon* proposed a bicomponent neural network that includes a heterogeneous multi-graph convolution layer and spatio-temporal interlacing attention module, modeling profiled mobility groups as multiple random walkers to predict EMS demand in Barranquilla, Colombia. This represents a significant methodological advance, as it explicitly encodes urban spatial structure into the prediction framework.

### 5.4 Integrated Forecasting-Optimization Frameworks

Tsai et al. (2026) published a unified deep learning-based EMS planning framework in *Mathematics* (MDPI) that integrates graph-based spatiotemporal forecasting models with a reinforcement learning-based allocator. The predicted demand feeds directly into an RL agent that dynamically optimizes ambulance placement under fairness and coverage constraints. This represents an emerging paradigm shift from treating forecasting and deployment as separate problems to jointly optimizing them end-to-end.

---

## 6. Spatiotemporal Forecasting Methods

### 6.1 Gaussian Process Regression

Nabarro & Fletcher (2018) presented spatiotemporal prediction of ambulance demand using Gaussian Process Regression (GPR), offering several advantages: uncertainty quantification with each prediction, flexible kernel functions to encode prior knowledge, and the ability to capture spatial correlation. Their method outperformed MEDIC, an industry-standard approach. The probabilistic nature of GPR is particularly valuable for EMS applications where decision-makers need confidence intervals, not just point estimates.

### 6.2 Kernel-Based and Point Process Models

Zhou & Matteson (2015) developed spatio-temporal kernel approaches for ambulance demand prediction presented at KDD, weighting the spatial kernel of each historical observation by its informativeness and constructing spatio-temporal weight functions that capture location-specific seasonalities and short-term serial dependence. Matteson et al. (2011) in the *Annals of Applied Statistics* developed methods for forecasting EMS call arrival rates using functional data analysis.

### 6.3 Bayesian Spatiotemporal Models

Zhou et al. (2015) in the *Journal of the American Statistical Association* introduced time-varying Gaussian mixture models that fix component distributions across time while representing spatio-temporal dynamics through time-varying mixture weights, applied to ambulance demand in Toronto over 2-hour intervals. Bayisa et al. (2020) applied log-Gaussian Cox processes with K-means clustering-based bandwidth selection for spatiotemporal modeling of ambulance calls across northern Sweden (2014–2018), revealing spatial hotspots and strong day-of-week and seasonal temporal patterns. These Bayesian approaches offer principled uncertainty quantification, which is critical for downstream decision-making in ambulance deployment and staffing.

### 6.4 Demand Drivers: Population Aging

An important contextual factor for long-term EMS demand forecasting is demographic change. Lowthian et al. (2011) in the *Medical Journal of Australia* found that emergency ambulance transportation rates in Melbourne increased from 32 to 58 per 1,000 people between 1995 and 2008, with population aging identified as a key driver of accelerating demand. This secular trend interacts with other drivers (climate, urbanization, chronic disease prevalence) to create compounding pressures on EMS systems that purely short-term forecasting models cannot capture.

---

## 7. Simulation and Optimization

### 7.1 Discrete Event Simulation

Discrete event simulation (DES) is a well-established tool for analyzing EMS systems. Aboueljinane et al. (2013) provided a comprehensive review of simulation models applied to EMS operations in *Computers & Industrial Engineering*. Reuter-Oppermann et al. (2021) developed rule-based DES for ambulance location/relocation and dispatching policies. Recent work by Brailsford et al. (2024) in the *Journal of Simulation* advanced DES for pre-hospital emergency systems, while Yao et al. (2020) combined simulation modeling with optimization for ambulance allocation under spatiotemporal stochastic demand.

### 7.2 Agent-Based Models

Agent-based simulation models have been applied to EMS at multiple scales. Chen & Yu (2012) modeled emergency medical response to mass casualty incidents using publicly available GIS data and response resource information. Hawe et al. (2012) surveyed agent-based simulation for large-scale emergency response in *ACM Computing Surveys*, identifying key agents in prehospital management: EMS Centers, Ambulances, Traffic Stations, Healthcare Providers, and Patients. Taboada et al. (2011) combined agent-based simulation with group decision-making techniques for ED performance improvement.

### 7.3 Ambulance Deployment Optimization

Maxwell et al. (2010) in the *INFORMS Journal on Computing* developed approximate dynamic programming (ADP) for ambulance redeployment, constructing value function approximations to maximize the number of calls reached within delay thresholds. Schmid (2012) extended ADP to the combined relocation and dispatching problem. Bélanger et al. (2019) provided a comprehensive review of optimization models for location, relocation, and dispatching of emergency medical vehicles in *European Journal of Operational Research*. Jagtenberg et al. (2017) demonstrated that the commonly used closest-idle ambulance dispatching rule is suboptimal, with the policy resulting in 2.7x more late arrivals than an optimal online policy—a finding with major implications for how forecasting informs dispatch decisions.

Boutilier & Chan (2020) in *Operations Research* applied robust optimization for ambulance location and routing in low- and middle-income countries, with field work in Dhaka, Bangladesh, showing that small ambulances can capture 3x more demand while reducing median response time by 10–18%. Rautenstrauss & Schiffer (2025) introduced a combinatorial optimization-augmented ML pipeline for ambulance dispatching that achieves up to 30% reduction in mean response time on San Francisco 911 data. Enayati et al. (2022) contributed JEMSS, the first free open-source EMS simulation and optimization package, capable of simulating 100 days in under one second—a practical tool that bridges the gap between research and deployment. Jarvis et al. (2024) in *Scientific Reports* addressed fairness and efficiency in EMS across heterogeneous regions using Pareto optimization.

---

## 8. Environmental and Contextual Factors

### 8.1 Temperature and Heat Waves

A growing body of evidence links environmental conditions to EMS demand. Xu et al. (2023) conducted a systematic review and meta-analysis in the *International Journal of Biometeorology* finding that for each 5°C increase in mean temperature, ambulance dispatches for all causes increased by 7% (95% CI: 5%, 10%), with risk increasing 6%, 7%, and 18% under low-intensity, severe, and extreme heatwaves respectively. Moghaddam et al. (2025) extended this with a meta-analysis of 20 studies across eight countries on heat wave impacts on prehospital emergency medical dispatches. Meng et al. (2025) in the *Journal of Global Health* analyzed temperature extremes at the hourly level—an important contribution given that most prior work used daily aggregation.

### 8.2 Climate Change Implications

As extreme weather events intensify due to climate change, the relationship between environmental factors and EMS demand becomes increasingly relevant for long-term capacity planning. The systematic evidence of temperature-driven demand increases (Xu et al., 2023; Stafoggia et al., 2025) suggests that EMS forecasting models must incorporate climate projections to remain accurate under future scenarios—a dimension almost entirely absent from the current forecasting literature.

### 8.2 Air Quality and Wildfire Smoke

Heft-Neal et al. (2023) published a landmark study in *Proceedings of the National Academy of Sciences (PNAS)* combining California ED visits (2006–2017) with wildfire smoke PM2.5 data. They found a strikingly nonlinear response: ED visits increase 1–1.5% at low-to-moderate smoke levels but paradoxically decline 6–9% at extreme levels, suggesting behavioral adaptation (sheltering in place) during severe episodes. Freire de Souza et al. (2023) in *Prehospital and Disaster Medicine* demonstrated increased EMS call volume during sustained poor air quality periods using a time-stratified case-crossover design. As wildfire frequency and severity increase globally, these environmental drivers represent an increasingly important—but undermodeled—input to EMS forecasting systems.

### 8.3 Weather as a Predictive Feature

Wong et al. (2014) analyzed 1.3 million emergency cases in Hong Kong (2006–2009) and demonstrated that including average temperature in ARIMA models improved 1-day ambulance forecasts by 8.8% and 7-day forecasts by 10%. This practical finding that weather data provides measurable short-term predictive lift has been replicated across multiple settings, yet many operational forecasting systems still do not incorporate meteorological inputs.

### 8.4 COVID-19 and Pandemic Disruptions

The COVID-19 pandemic dramatically altered EMS demand patterns. Pourfalatoun et al. (2025) conducted a comprehensive scoping review in *Frontiers in Public Health* covering 13 European and 11 non-European countries, finding that emergency call volume changes ranged from −50% to +121%, with an overall mean decrease of −12.2% and the steepest decline (−28.71%) occurring in April 2020. Lerner et al. (2024) documented a 5.3% overall call volume decrease in the U.S. Upper Midwest in 2020 versus 2015–2019, with a notable urban-rural divergence (6.8% decrease in urban areas vs. only 0.05% increase in rural areas) and increased patient acuity with 95.3% of calls requiring transport.

Sariyer et al. (2022) in *Humanities and Social Sciences Communications* (Nature) analyzed the system-wide effects on dispatch, response, and operational performance. Asamoah et al. (2025) in *Communications Engineering* (Nature) demonstrated that supply-demand mismatches during disasters cause substantial deterioration in prehospital EMS, highlighting the fragility of systems optimized under normal operating conditions. Notably, Mueller et al. (2022) found that ambulance call volume increases during the Omicron wave were predictive of positive COVID-19 test surges one week later, establishing EMS data as a potential syndromic surveillance signal—an application of EMS data for forecasting *pandemics* rather than using pandemics to forecast *EMS demand*.

---

## 9. Equity and Disparities

Hewes et al. (2023) published a landmark scoping review in *Prehospital Emergency Care* examining disparities in EMS care delivery in the United States. Analyzing 145 studies, they identified disparities related to all phases of EMS care—access, pre-arrival care, diagnosis/treatment, and response/transport—for underrepresented racial, ethnic, sex, gender, and sexual orientation groups. The most common conditions studied were out-of-hospital cardiac arrest (n=50), acute coronary syndrome (n=36), and stroke (n=31).

Cash et al. (2022) provided a complementary perspective in *Disaster Medicine and Public Health Preparedness*, demonstrating that county-level social determinants—poor/fair health status, binge drinking, teen birth rate, unemployment, and violent crime rate—are significantly associated with increased EMS demand, establishing a link between structural disadvantage and emergency service utilization. Tsai et al. (2024) in *JAMA Network Open* analyzed 5.9 million ambulance offloads in California, finding that the proportion of Black residents in a community was the factor most significantly associated with longer ambulance patient offload times. Ramgopal et al. (2025) compared three neighborhood disadvantage indices (Social Vulnerability Index, Area Disadvantage Index, Social Deprivation Index), finding significant correlations between social vulnerability and prehospital emergency care outcomes.

This body of evidence raises fundamental questions about whether EMS demand forecasting models, which typically optimize aggregate metrics like total response time, may inadvertently perpetuate or exacerbate existing disparities in care delivery. The social determinants literature suggests that demand forecasting should account for differential patterns of utilization driven by structural inequality, yet no existing model does so.

---

## 10. Emerging Directions

### 10.1 Foundation Models and LLMs

The application of foundation models and large language models (LLMs) to healthcare forecasting is nascent but rapidly evolving. Garcia et al. (2025) demonstrated the LEGOLAS method, which uses LLMs to obtain accurate and explainable hospital admission predictions from ED data. Wornow et al. (2023) in *npj Digital Medicine* critically examined the foundations of LLMs and foundation models for electronic health records, identifying substantial gaps in reliability and generalization. While no study has yet applied foundation models or LLMs directly to EMS call volume prediction, the architecture's ability to incorporate heterogeneous data modalities (text, time series, spatial data) presents interesting possibilities.

### 10.2 Ambulance Route and Dispatch Intelligence

Kim et al. (2025) in *Scientific Reports* developed deep neural network-based ambulance route optimization within mobile dispatch systems. Wang et al. (2025) proposed multi-objective optimization integrating deep learning for emergency medical supply demand forecasting. These works point toward increasingly integrated systems where forecasting, routing, dispatching, and resource allocation are jointly optimized.

---

## 11. Key Gaps and Future Research Directions

Based on this review, we identify the following critical gaps in the EMS incident forecasting literature:

### Gap 1: Limited Generalizability Across Geographies and Systems
Most studies are conducted in single-city or single-system settings, predominantly in developed countries. As noted in several studies, methods that work well in urban settings of developed countries may not transfer to low-resource or developing country contexts (Díaz et al., 2025). **There is a notable absence of multi-system comparative studies or transfer learning approaches that would enable model portability across EMS jurisdictions.**

### Gap 2: Absence of Equity-Aware Forecasting
Despite extensive documentation of disparities in EMS care delivery (Hewes et al., 2023), **no forecasting models explicitly incorporate equity constraints or fairness objectives into the demand prediction process itself.** Current models optimize aggregate accuracy metrics (MAE, RMSE, MAPE) without considering whether prediction errors are uniformly distributed across demographic groups and geographic areas. The integration of fairness-aware machine learning with EMS demand forecasting remains entirely unexplored.

### Gap 3: Climate Change and Long-Horizon Forecasting
While the evidence linking temperature and extreme weather to EMS demand is robust (Xu et al., 2023; Moghaddam et al., 2025), **no study has integrated climate change projection scenarios into long-term EMS capacity planning models.** Current forecasting is overwhelmingly focused on short-term (hours to days) operational planning, leaving a gap in strategic planning over years to decades.

### Gap 4: Limited Uncertainty Quantification
The vast majority of ML and deep learning models produce point estimates without well-calibrated prediction intervals. Only Bayesian approaches (Nabarro & Fletcher, 2018) and a few probabilistic methods systematically quantify uncertainty. **For real-time operational decisions—where the cost of under-prediction (missed emergencies) far exceeds the cost of over-prediction (idle resources)—calibrated uncertainty estimates are essential but rarely provided.**

### Gap 5: Disconnect Between Forecasting Research and Operational Deployment
Rezaei & Ingolfsson (2024) found that simple methods with weekly seasonality perform comparably to complex approaches for tactical planning, yet the literature continues to emphasize model complexity. More critically, **despite decades of research, these forecasting methods have largely failed to transfer to wide-scale implementation in actual ambulance services.** There is a substantial gap between academic model development and operational deployment, with few studies addressing implementation barriers, real-time system integration, or practitioner adoption.

### Gap 6: Lack of Incident-Type Disaggregation
Most forecasting models predict total call volume without distinguishing between incident types (cardiac emergencies, trauma, respiratory distress, psychiatric crises, etc.). **Type-specific demand forecasting would enable more targeted resource allocation (e.g., deploying units with specific equipment or skill sets) and could improve clinical outcomes, yet this granularity is rarely modeled.**

### Gap 7: Absence of Foundation Models and Transfer Learning
While foundation models are being explored for clinical time series and EHR data (Wornow et al., 2023), **their application to EMS demand forecasting is entirely absent.** Similarly, transfer learning between EMS systems—where a model pretrained on data-rich urban systems could be fine-tuned for data-scarce rural settings—has not been explored, despite obvious practical value.

### Gap 8: Real-Time Adaptive Forecasting Under Distributional Shift
The COVID-19 pandemic demonstrated that EMS demand can undergo sudden, dramatic distributional shifts (Sariyer et al., 2022). **Current models assume stationarity or slow drift; none address rapid adaptation to novel demand regimes without full retraining.** Online learning and continual adaptation approaches have not been applied to EMS forecasting.

### Gap 9: Multi-Modal Data Integration
Current models primarily use temporal, spatial, meteorological, and demographic features. **The integration of real-time data streams—social media signals, traffic conditions, air quality sensors, syndromic surveillance systems, wearable device data—remains largely unexplored for EMS demand prediction.** The multi-modal nature of factors driving emergency demand suggests substantial untapped predictive signal.

### Gap 10: End-to-End Forecasting-Decision Pipelines
While Tsai et al. (2026) represent an early effort at jointly optimizing forecasting and deployment, **most studies treat prediction and operational decision-making as decoupled problems.** Decision-focused forecasting—where the prediction model is trained to minimize downstream decision costs rather than pure prediction error—has not been applied to EMS, despite strong theoretical foundations in the optimization literature.

---

## 12. Conclusion

The EMS incident forecasting literature has matured substantially over the past two decades, progressing from simple time series models (Channouf et al., 2007) to sophisticated deep learning architectures that jointly model spatial and temporal dependencies (Díaz et al., 2025; Tsai et al., 2026). Yet critical gaps remain: the field lacks equity-aware models, climate-informed long-horizon planning, robust uncertainty quantification, and—most fundamentally—evidence of successful large-scale operational deployment. The disconnect between increasing model complexity and the practical finding that simple methods suffice for tactical planning (Rezaei & Ingolfsson, 2024) suggests that future research should focus less on marginal accuracy improvements and more on deployment, fairness, adaptability, and integration with operational decision-making systems.

---

## References

See accompanying `references.bib` for complete bibliography.
