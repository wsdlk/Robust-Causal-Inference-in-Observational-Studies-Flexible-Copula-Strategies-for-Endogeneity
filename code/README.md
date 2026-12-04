# Dissertation analysis code

The three chapters illustrate two-stage copula control functions for count outcomes, generalized linear models and a mixture density network (MDN) exposure model. Appendix A reproduces one synthetic run from Chapter 4.

## Run the Appendix A example

From the repository root, run the following command with Python, PyTorch 2.5.1 or a compatible version, and NumPy.

~~~shell
python code/chapter-4-mdn/appendix_a.py
~~~

The example evaluates the saved Gaussian mixture CDF at each observed exposure and adds its normal score to the outcome regression. It prints the following values.

~~~text
K = 2, n = 3000
First observed CDF = 0.7014, control = 0.5286
Uncorrected = 2.5302, 2sCOPE-MDN = 2.0536
~~~

To fit the network again from synthetic data, change to `code/chapter-4-mdn` and run the command below. The training code also uses SciPy, pandas, statsmodels, scikit-learn and tqdm. It writes the seed-23 outputs into `estimation_results_seed_23`.

~~~shell
python -c "import torch; torch.set_num_threads(1); from simulation3_AIC_BIC_ME_GC_t3_overfitting3 import run_estimation; f = run_estimation(23); print(f['K_AIC_selected'], f['P_Naive'], f['P_AIC'])"
~~~

## Simulations

| Chapter | Entry point | Scope |
|---|---|---|
| 2. Count outcomes | `chapter-2-count/simulate_count.R` | Demonstrates unadjusted QML and CountQML/CountML with Gaussian-copula and kernel controls. Adapted from `Rcode_tscope_kai_QML6_test.R`. The recoverable demonstration defaults to 100 replications at n = 4,000 with mixture centres −2 and 2. Table 2.1 describes a different configuration. The two optional arguments are sample size and number of replications. |
| 3. Generalized linear models | `chapter-3-glm/simulations_2scope_glm.R` | The production driver for Gamma, binary and survival outcomes. In final mode it accepts sample size, number of replications and kernel bandwidth method. It writes results under `simulation_outputs` in the working directory. |
| 4. MDN | `chapter-4-mdn/simulation3_AIC_BIC_ME_GC_t3_overfitting3.py` | The shifted-t simulation underlying Table 4.1. Running it as a script launches the full simulation. Calling `run_estimation(23)` fits one replication. |
| 4. Two-normal mixture | `chapter-4-mdn/archived-mixture/simulation_100AIC_BIC_MSE_mixture.py` | An archived mixture design using a single holdout. The BIC coefficient in the associated archived results differs from the current Table 4.2. Its provenance should be preserved when comparing versions. |

The count simulation uses the R packages `Formula`, `lme4`, `mvtnorm` and `np`. The GLM simulation uses `survival` and `np`. These examples run from the root of the repository.

~~~shell
Rscript code/chapter-2-count/simulate_count.R 180 2
Rscript code/chapter-3-glm/simulations_2scope_glm.R final 300 2 normal-reference
~~~

The short runs illustrate execution. The Chapter 3 final configuration uses `final 3000 1000 normal-reference`. In the Chapter 2 export, optional arguments replace two fixed sample-size settings and the archive-specific workspace save is omitted. The estimation functions retain their original implementation.

## Clinical analyses

The `clinical` subfolders contain selected original programs. The programs expect the approved clinical extracts and working environment described in the source. The only observations bundled here are synthetic.

| Application | Original programs in this folder |
|---|---|
| SLE and severe-infection hospitalizations | `clinical/chapter-2-sle-infection/gc_msp6.R` contains the count-model comparisons. `IVpoisson2.do` contains the Stata IV specifications, including exploratory variants. |
| SLE and healthcare costs | `clinical/chapter-3-sle-cost/2scope_glm_APE.R` prepares the cost analysis and estimates average partial effects. `APE_bootstrap.R` uses the prepared data and model settings for uncertainty estimation. |
| RA and healthcare costs | `clinical/chapter-4-ra-cost/RA_GC_Cost_MDN.py` contains the exposure-density fitting and structural regressions used for the Table 4.4 comparison. The main program uses the original clinical CSV path. |

The original preparation programs are under `clinical/cohort-preparation/sle` and `clinical/cohort-preparation/ra`. They contain case ascertainment, baseline covariates, exposure construction, and the SLE hospital-infection definition. The RA driver reads a pre-existing `ra_cohort` table. The archived `ra_cohort.sas` is a candidate cohort-construction program whose link to that input still needs confirmation.

The archived clinical programs include exploratory settings. A final analysis extract and job log are needed to establish exact cohort counts, exposure windows and the prescribing history used in the IV specifications.
