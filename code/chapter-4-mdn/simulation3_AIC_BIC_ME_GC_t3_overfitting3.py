import numpy as np
from scipy.stats import norm, t, multivariate_normal, sem
from scipy.optimize import brentq
import math
import torch
from torch.autograd import Variable
import torch.nn.functional as F
import torch.optim as optim
import statsmodels.api as sm
from torch.distributions.normal import Normal
import pandas as pd
import os
from tqdm import tqdm
from sklearn.model_selection import KFold
import pickle

# Set the Current Working Directory (CWD) to the script's directory
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()
if os.getcwd() != script_dir:
    os.chdir(script_dir)
print("Current Working Directory (should be script's directory):", os.getcwd())

# ---- Global Parameters for Simulation (True DGP values) ----
MU_TRUE_GLOBAL = 1.0
ALPHA_TRUE_GLOBAL = 2.0
BETA_TRUE_GLOBAL = 1.5
SIGMA_XI_TRUE_GLOBAL = 2.0
RHO_TRUE_GLOBAL = 0.5
DF_EPSILON_GLOBAL = 3
LAMBDA_TRUE_P_STAR_HAT_GLOBAL = SIGMA_XI_TRUE_GLOBAL * RHO_TRUE_GLOBAL

def run_estimation(simulation_seed=None):
    """
    Runs a single simulation of data generation and model estimation with AIC, BIC, and Cross-Validated MSE-based K selection.
    Saves detailed results of this single run to a dedicated directory.
    """
    # Step 1: Set Simulation Parameters
    N = 3000
    mu_struct = MU_TRUE_GLOBAL
    alpha = ALPHA_TRUE_GLOBAL
    beta = BETA_TRUE_GLOBAL
    sigma_xi = SIGMA_XI_TRUE_GLOBAL
    rho = RHO_TRUE_GLOBAL
    df_epsilon = DF_EPSILON_GLOBAL

    if simulation_seed is not None:
        np.random.seed(simulation_seed)
        torch.manual_seed(simulation_seed)
    W = np.random.uniform(0, 1, N)

    def f_W(W_i): return np.sin(2 * np.pi * W_i) + 0.5 * W_i**2

    mean_bivar = [0,0]; cov_bivar = [[1,rho],[rho,1]]
    rng_state_mvn = simulation_seed + N if simulation_seed is not None else None
    P_star_xi_star = multivariate_normal.rvs(mean=mean_bivar, cov=cov_bivar, size=N, random_state=rng_state_mvn)
    P_star, xi_star = P_star_xi_star[:,0], P_star_xi_star[:,1]
    U_t, U_xi = norm.cdf(P_star), norm.cdf(xi_star)
    epsilon_val_sim = t.ppf(U_t, df=df_epsilon)
    xi_val_sim = sigma_xi * norm.ppf(U_xi)
    P = f_W(W) + epsilon_val_sim
    Y = mu_struct + alpha * P + beta * W + xi_val_sim

    # Filter NaNs
    valid_indices = ~np.isnan(P) & ~np.isnan(Y) & ~np.isnan(W)
    P_orig_len_local = len(P)
    P, W, Y = P[valid_indices], W[valid_indices], Y[valid_indices]
    if P_orig_len_local != len(P):
        P_star = P_star[valid_indices]
        epsilon_val_sim = epsilon_val_sim[valid_indices]
        xi_val_sim = xi_val_sim[valid_indices]
    N_actual_run = len(P)
    if N_actual_run < N * 0.5:
        return None

    # --- Naive OLS Regression ---
    X_naive_df_run = pd.DataFrame({'P': P.flatten(), 'W': W.flatten()})
    X_naive_df_run = sm.add_constant(X_naive_df_run)
    model_naive_ols_run = sm.OLS(Y.flatten(), X_naive_df_run).fit()
    coef_Naive_run = {
        'const': model_naive_ols_run.params.get('const', np.nan),
        'P': model_naive_ols_run.params.get('P', np.nan),
        'W': model_naive_ols_run.params.get('W', np.nan),
        'P_star_hat': np.nan
    }

    # Step 8: Define the MDN Architecture and Training Process
    K_min_run = 1
    K_max_mdn_loop = 5
    K_range_run_loop = range(K_min_run, K_max_mdn_loop + 1)

    aic_scores, bic_scores, log_likelihoods = [], [], []
    models_aic, models_bic, mse_scores = {}, {}, []

    w_train_inv_tensor = torch.from_numpy(W.reshape(-1,1)).float()
    p_train_inv_tensor = torch.from_numpy(P.reshape(-1,1)).float()
    x = Variable(w_train_inv_tensor)
    y_tensor = Variable(p_train_inv_tensor)

    def train_mdn_entire_data(current_K, epochs=100):
        h = 50; t_dim = 1
        if simulation_seed is not None:
            torch.manual_seed(simulation_seed + current_K + 1000)

        w1 = Variable(torch.randn(1,h) * np.sqrt(2/(1+h)), requires_grad=True)
        b1 = Variable(torch.zeros(1,h), requires_grad=True)
        w_pi = Variable(torch.randn(h,current_K) * np.sqrt(2/(h+current_K)), requires_grad=True)
        b_pi = Variable(torch.zeros(1,current_K), requires_grad=True)
        w_sigmasq = Variable(torch.randn(h,current_K) * np.sqrt(2/(h+current_K)), requires_grad=True)
        b_sigmasq = Variable(torch.zeros(1,current_K), requires_grad=True)
        w_mu = Variable(torch.randn(h,current_K*t_dim) * np.sqrt(2/(h+current_K*t_dim)), requires_grad=True)
        b_mu = Variable(torch.zeros(1,current_K*t_dim), requires_grad=True)

        def _forward(x_input_local):
            out = torch.tanh(x_input_local.mm(w1) + b1)
            pi_local = F.softmax(out.mm(w_pi) + b_pi, dim=1)
            sigmasq_local = torch.exp(out.mm(w_sigmasq) + b_sigmasq) + 1e-7
            mu_local = out.mm(w_mu) + b_mu
            return pi_local, sigmasq_local, mu_local

        def _gaussian_pdf(x_input_local, mu_local, sigmasq_local):
            mu_local = mu_local.view(-1, current_K)
            sigma_local = torch.sqrt(sigmasq_local)
            exponent = -0.5 * ((x_input_local - mu_local) / sigma_local) ** 2
            normalization = torch.sqrt(2 * math.pi * sigmasq_local)
            return torch.exp(exponent) / (normalization + 1e-10)

        def _loss_fn(pi_local, sigmasq_local, mu_local, target_local):
            pdf_local = _gaussian_pdf(target_local, mu_local, sigmasq_local)
            weighted_pdf = pi_local * pdf_local
            total_pdf = torch.sum(weighted_pdf, dim=1)
            return -torch.mean(torch.log(total_pdf + 1e-10))

        optimizer = optim.Adam([w1, b1, w_pi, b_pi, w_sigmasq, b_sigmasq, w_mu, b_mu], lr=0.008)
        final_loss_val = torch.tensor(0.0)
        for e_loop in range(epochs):
            optimizer.zero_grad()
            pi_train, sigmasq_train, mu_train = _forward(x)
            loss = _loss_fn(pi_train, sigmasq_train, mu_train, y_tensor)
            loss.backward()
            optimizer.step()
            final_loss_val = loss

        log_likelihood_val = -final_loss_val.item() * N_actual_run
        p_params_count = 2 * h + 3 * h * current_K + 2 * current_K
        aic_val = 2 * p_params_count - 2 * log_likelihood_val
        bic_val = math.log(N_actual_run) * p_params_count - 2 * log_likelihood_val
        final_pi, final_sigmasq, final_mu = _forward(x)
        model_params_ret = {
            'w1': w1.detach().clone(), 'b1': b1.detach().clone(), 'w_pi': w_pi.detach().clone(), 'b_pi': b_pi.detach().clone(),
            'w_sigmasq': w_sigmasq.detach().clone(), 'b_sigmasq': b_sigmasq.detach().clone(), 'w_mu': w_mu.detach().clone(), 'b_mu': b_mu.detach().clone(),
            'pi': final_pi.detach().clone(), 'sigmasq': final_sigmasq.detach().clone(), 'mu': final_mu.detach().clone(),
            'loss': final_loss_val.item(), 'log_likelihood': log_likelihood_val, 'aic': aic_val, 'bic': bic_val,
            'K': current_K, 'h': h, 't_dim': t_dim
        }
        return model_params_ret, aic_val, bic_val, log_likelihood_val

    def cross_validated_mse(current_K_cv, epochs=50, num_folds=5):
        kf_cv_obj = KFold(n_splits=num_folds, shuffle=True, random_state=simulation_seed + 1 if simulation_seed else 42)
        mse_folds_cv_list = []
        h_cv, t_dim_cv = 50, 1
        for fold_cv_idx, (train_idx_cv, val_idx_cv) in enumerate(kf_cv_obj.split(W)):
            if simulation_seed is not None:
                torch.manual_seed(simulation_seed + current_K_cv + fold_cv_idx + 4000)
            x_tr_cv, y_tr_cv = Variable(w_train_inv_tensor[train_idx_cv]), Variable(p_train_inv_tensor[train_idx_cv])
            x_v_cv, y_v_cv = Variable(w_train_inv_tensor[val_idx_cv]), Variable(p_train_inv_tensor[val_idx_cv])

            w1cv = Variable(torch.randn(1, h_cv) * np.sqrt(2 / (1 + h_cv)), requires_grad=True)
            b1cv = Variable(torch.zeros(1, h_cv), requires_grad=True)
            w_picv = Variable(torch.randn(h_cv, current_K_cv) * np.sqrt(2 / (h_cv + current_K_cv)), requires_grad=True)
            b_picv = Variable(torch.zeros(1, current_K_cv), requires_grad=True)
            w_sigsqcv = Variable(torch.randn(h_cv, current_K_cv) * np.sqrt(2 / (h_cv + current_K_cv)), requires_grad=True)
            b_sigsqcv = Variable(torch.zeros(1, current_K_cv), requires_grad=True)
            w_mucv = Variable(torch.randn(h_cv, current_K_cv * t_dim_cv) * np.sqrt(2 / (h_cv + current_K_cv * t_dim_cv)), requires_grad=True)
            b_mucv = Variable(torch.zeros(1, current_K_cv * t_dim_cv), requires_grad=True)

            def _fwd_cv(x_in_cv):
                out_cv = torch.tanh(x_in_cv.mm(w1cv) + b1cv)
                pi_cv = F.softmax(out_cv.mm(w_picv) + b_picv, dim=1)
                sigsq_cv = torch.exp(out_cv.mm(w_sigsqcv) + b_sigsqcv) + 1e-7
                mu_cv = out_cv.mm(w_mucv) + b_mucv
                return pi_cv, sigsq_cv, mu_cv

            def _gpdf_cv(x_in_cv, mu_cv_in, sigsq_cv_in):
                mu_cv_in = mu_cv_in.view(-1, current_K_cv)
                sig_cv_in = torch.sqrt(sigsq_cv_in)
                exp_cv = -0.5 * ((x_in_cv - mu_cv_in) / sig_cv_in) ** 2
                norm_cv = torch.sqrt(2 * math.pi * sigsq_cv_in)
                return torch.exp(exp_cv) / (norm_cv + 1e-10)

            def _losscv(pi_cv_in, sigsq_cv_in, mu_cv_in, tgt_cv_in):
                pdf_cv = _gpdf_cv(tgt_cv_in, mu_cv_in, sigsq_cv_in)
                wp_cv = pi_cv_in * pdf_cv
                tpc = torch.sum(wp_cv, dim=1)
                return -torch.mean(torch.log(tpc + 1e-10))

            optcv = optim.Adam([w1cv, b1cv, w_picv, b_picv, w_sigsqcv, b_sigsqcv, w_mucv, b_mucv], lr=0.008)
            for e_cv_loop_inner in range(epochs):
                optcv.zero_grad()
                pic, sigc, muc = _fwd_cv(x_tr_cv)
                lossc = _losscv(pic, sigc, muc, y_tr_cv)
                lossc.backward()
                optcv.step()
            with torch.no_grad():
                piv, _, muv = _fwd_cv(x_v_cv)
                muv_r = muv.view(-1, current_K_cv)
                E_pv = torch.sum(piv * muv_r, dim=1)
                mse_cv_val_fold = torch.mean((y_v_cv.squeeze() - E_pv) ** 2).item()
            mse_folds_cv_list.append(mse_cv_val_fold)
        return np.mean(mse_folds_cv_list)

    for current_K_main_loop in K_range_run_loop:
        model_params_k, aic_k, bic_k, ll_k = train_mdn_entire_data(current_K_main_loop, epochs=100)
        aic_scores.append(aic_k)
        bic_scores.append(bic_k)
        log_likelihoods.append(ll_k)
        models_aic[current_K_main_loop] = model_params_k
        models_bic[current_K_main_loop] = model_params_k

        avg_mse_k = cross_validated_mse(current_K_main_loop, epochs=50, num_folds=5)
        mse_scores.append(avg_mse_k)

    if not aic_scores:
        return None

    optimal_K_AIC = K_range_run_loop[np.argmin(aic_scores)]
    optimal_K_BIC = K_range_run_loop[np.argmin(bic_scores)]
    optimal_K_MSE = K_range_run_loop[np.argmin(mse_scores)]

    optimal_model_AIC_params = models_aic[optimal_K_AIC]
    optimal_model_BIC_params = models_bic[optimal_K_BIC]
    optimal_model_MSE_params = models_aic.get(optimal_K_MSE)
    if optimal_model_MSE_params is None:
        optimal_model_MSE_params, _, _, _ = train_mdn_entire_data(optimal_K_MSE, epochs=100)

    def forward_with_params(x_input_fwp, params_dict_fwp):
        out_fwp = torch.tanh(x_input_fwp.mm(params_dict_fwp['w1']) + params_dict_fwp['b1'])
        pi_fwp = F.softmax(out_fwp.mm(params_dict_fwp['w_pi']) + params_dict_fwp['b_pi'], dim=1)
        sigmasq_fwp = torch.exp(out_fwp.mm(params_dict_fwp['w_sigmasq']) + params_dict_fwp['b_sigmasq']) + 1e-7
        mu_fwp = out_fwp.mm(params_dict_fwp['w_mu']) + params_dict_fwp['b_mu']
        return pi_fwp, sigmasq_fwp, mu_fwp

    def compute_mixture_cdf_single_model(x_full_cmc, y_full_cmc, model_parameters_cmc, K_selected_cmc, batch_size=256):
        N_cmc = x_full_cmc.shape[0]
        cdf_list_cmc = []
        num_batches_cmc = math.ceil(N_cmc / batch_size)
        for i_cmc in range(num_batches_cmc):
            start_idx, end_idx = i_cmc * batch_size, min((i_cmc + 1) * batch_size, N_cmc)
            x_b_cmc, y_b_cmc = x_full_cmc[start_idx:end_idx], y_full_cmc[start_idx:end_idx].squeeze()
            with torch.no_grad():
                pi_b_cmc, sigmasq_b_cmc, mu_b_cmc = forward_with_params(x_b_cmc, model_parameters_cmc)
                mu_b_r_cmc = mu_b_cmc.view(mu_b_cmc.size(0), K_selected_cmc, -1).squeeze(-1)
                y_exp_b_cmc = y_b_cmc.unsqueeze(1).expand_as(mu_b_r_cmc)
                sigma_b_cmc = torch.sqrt(sigmasq_b_cmc)
                dist_b_cmc = Normal(mu_b_r_cmc, sigma_b_cmc)
                cdfs_b_val_cmc = dist_b_cmc.cdf(y_exp_b_cmc)
                mix_cdf_b_cmc = (pi_b_cmc * cdfs_b_val_cmc).sum(dim=1)
                cdf_list_cmc.append(mix_cdf_b_cmc.cpu().numpy())
        return np.concatenate(cdf_list_cmc)

    epsilon_cdf_final = 1e-6

    cdf_AIC = compute_mixture_cdf_single_model(x, y_tensor, optimal_model_AIC_params, optimal_K_AIC)
    P_star_hat_AIC = norm.ppf(np.clip(cdf_AIC, epsilon_cdf_final, 1 - epsilon_cdf_final))
    cdf_BIC = compute_mixture_cdf_single_model(x, y_tensor, optimal_model_BIC_params, optimal_K_BIC)
    P_star_hat_BIC = norm.ppf(np.clip(cdf_BIC, epsilon_cdf_final, 1 - epsilon_cdf_final))
    cdf_MSE = compute_mixture_cdf_single_model(x, y_tensor, optimal_model_MSE_params, optimal_K_MSE)
    P_star_hat_MSE = norm.ppf(np.clip(cdf_MSE, epsilon_cdf_final, 1 - epsilon_cdf_final))

    def fit_ols(Y_t_ols, P_in_ols, W_in_ols, P_star_hat_in_ols):
        X_reg_ols = pd.DataFrame({'P': P_in_ols.flatten(), 'W': W_in_ols.flatten(), 'P_star_hat': P_star_hat_in_ols.flatten()})
        X_reg_ols = sm.add_constant(X_reg_ols)
        m_ols = sm.OLS(Y_t_ols.flatten(), X_reg_ols).fit()
        c_ols = m_ols.params
        return {'const': c_ols.get('const', np.nan), 'P': c_ols.get('P', np.nan), 'W': c_ols.get('W', np.nan), 'P_star_hat': c_ols.get('P_star_hat', np.nan)}

    coef_AIC = fit_ols(Y, P, W, P_star_hat_AIC)
    coef_BIC = fit_ols(Y, P, W, P_star_hat_BIC)
    coef_MSE = fit_ols(Y, P, W, P_star_hat_MSE)

    coef_dict_final_return = {
        'simulation_id': simulation_seed,
        'const_Naive': coef_Naive_run['const'], 'P_Naive': coef_Naive_run['P'], 'W_Naive': coef_Naive_run['W'], 'P_star_hat_Naive': coef_Naive_run['P_star_hat'],
        'const_AIC': coef_AIC['const'], 'P_AIC': coef_AIC['P'], 'W_AIC': coef_AIC['W'], 'P_star_hat_AIC': coef_AIC['P_star_hat'], 'K_AIC_selected': optimal_K_AIC,
        'const_BIC': coef_BIC['const'], 'P_BIC': coef_BIC['P'], 'W_BIC': coef_BIC['W'], 'P_star_hat_BIC': coef_BIC['P_star_hat'], 'K_BIC_selected': optimal_K_BIC,
        'const_MSE': coef_MSE['const'], 'P_MSE': coef_MSE['P'], 'W_MSE': coef_MSE['W'], 'P_star_hat_MSE': coef_MSE['P_star_hat'], 'K_MSE_selected': optimal_K_MSE
    }

    if simulation_seed is not None:
        output_dir_sr = os.path.join(script_dir, f"estimation_results_seed_{simulation_seed}")
        os.makedirs(output_dir_sr, exist_ok=True)
        np.save(os.path.join(output_dir_sr, "P.npy"), P)
        np.save(os.path.join(output_dir_sr, "W.npy"), W)
        np.save(os.path.join(output_dir_sr, "Y.npy"), Y)
        np.save(os.path.join(output_dir_sr, "P_star_original.npy"), P_star)
        np.save(os.path.join(output_dir_sr, "epsilon_sim.npy"), epsilon_val_sim)
        np.save(os.path.join(output_dir_sr, "xi_sim.npy"), xi_val_sim)
        np.save(os.path.join(output_dir_sr, "P_star_hat_AIC.npy"), P_star_hat_AIC)
        np.save(os.path.join(output_dir_sr, "P_star_hat_BIC.npy"), P_star_hat_BIC)
        np.save(os.path.join(output_dir_sr, "P_star_hat_MSE.npy"), P_star_hat_MSE)
        torch.save(optimal_model_AIC_params, os.path.join(output_dir_sr, "optimal_model_AIC_params.pth"))
        torch.save(optimal_model_BIC_params, os.path.join(output_dir_sr, "optimal_model_BIC_params.pth"))
        torch.save(optimal_model_MSE_params, os.path.join(output_dir_sr, "optimal_model_MSE_params.pth"))
        with open(os.path.join(output_dir_sr, 'coef_dict_final_single_run.pkl'), 'wb') as f_pkl:
            pickle.dump(coef_dict_final_return, f_pkl)
    return coef_dict_final_return

def run_simulations(num_simulations=20, output_csv='simulation_coeffs_final_corrected.csv'):
    coefficients_list_main = []
    for sim_idx_loop in tqdm(range(1, num_simulations + 1), desc="Overall Simulations Progress"):
        current_sim_seed_loop = 22 + sim_idx_loop
        coef_dict_run_loop = run_estimation(simulation_seed=current_sim_seed_loop)
        if coef_dict_run_loop:
            coefficients_list_main.append(coef_dict_run_loop)

    df_results_main_agg = pd.DataFrame(coefficients_list_main)
    expected_cols_final_agg = [
        'simulation_id',
        'const_Naive', 'P_Naive', 'W_Naive', 'P_star_hat_Naive',
        'const_AIC', 'P_AIC', 'W_AIC', 'P_star_hat_AIC', 'K_AIC_selected',
        'const_BIC', 'P_BIC', 'W_BIC', 'P_star_hat_BIC', 'K_BIC_selected',
        'const_MSE', 'P_MSE', 'W_MSE', 'P_star_hat_MSE', 'K_MSE_selected'
    ]
    for col_agg in expected_cols_final_agg:
        if col_agg not in df_results_main_agg.columns:
            df_results_main_agg[col_agg] = np.nan
    df_results_main_agg = df_results_main_agg[expected_cols_final_agg]
    df_results_main_agg.to_csv(output_csv, index=False)
    print(f"\nOverall simulation completed. Aggregated coefficients saved to {output_csv}.")
    return df_results_main_agg

if __name__ == "__main__":
    print("Running simulations (if __name__ == '__main__')...")
    num_monte_carlo_main_script_val = 100
    k_max_for_fn_script_val = 5
    output_filename_script_val = f'simulation_results_df{DF_EPSILON_GLOBAL}_runs{num_monte_carlo_main_script_val}_Kmax{k_max_for_fn_script_val}.csv'
    df_coeffs_all_main_script = run_simulations(num_simulations=num_monte_carlo_main_script_val, output_csv=output_filename_script_val)

    if not df_coeffs_all_main_script.empty:
        print("\nFirst 5 Aggregated Simulation Results:")
        print(df_coeffs_all_main_script.head().to_string())

        # Compute summary table for parameter estimates
        true_values = {'const': 1.0, 'P': 2.0, 'W': 1.5, 'P_star_hat': 1.0}
        methods = ['Naive', 'AIC', 'BIC', 'MSE']
        parameters = ['const', 'P', 'W', 'P_star_hat']
        summary_stats = []

        for param in parameters:
            for method in methods:
                if method == 'Naive' and param == 'P_star_hat':
                    summary_stats.append({
                        'Parameter': param, 'Method': method,
                        'Average': np.nan, 'SE': np.nan, 't-bias': np.nan
                    })
                else:
                    col_name = f"{param}_{method}"
                    if col_name in df_coeffs_all_main_script.columns:
                        estimates = df_coeffs_all_main_script[col_name].dropna()
                        if len(estimates) > 0:
                            mean_est = estimates.mean()
                            se_est = estimates.std()
                            tbias = abs(mean_est - true_values[param]) / se_est if se_est > 0 else np.nan
                            summary_stats.append({
                                'Parameter': param, 'Method': method,
                                'Average': mean_est, 'SE': se_est, 't-bias': tbias
                            })
                        else:
                            summary_stats.append({
                                'Parameter': param, 'Method': method,
                                'Average': np.nan, 'SE': np.nan, 't-bias': np.nan
                            })

        # Create and pivot the summary DataFrame
        summary_df = pd.DataFrame(summary_stats)
        summary_table = summary_df.pivot(index='Parameter', columns='Method', values=['Average', 'SE', 't-bias'])
        summary_table.columns = [f'{method}_{stat}' for stat, method in summary_table.columns]
        column_order = [f'{method}_{stat}' for method in methods for stat in ['Average', 'SE', 't-bias']]
        summary_table = summary_table[column_order]
        summary_table.insert(0, 'True Value', [true_values[param] for param in summary_table.index])

        # Compute average K for MDN methods
        k_methods = ['AIC', 'BIC', 'MSE']
        avg_k = {m: df_coeffs_all_main_script[f'K_{m}_selected'].mean() for m in k_methods if f'K_{m}_selected' in df_coeffs_all_main_script.columns}
        avg_k_df = pd.DataFrame(avg_k, index=['Average K']).T

        # Display results
        print("\n\n--- Summary Table of Parameter Estimates ---")
        print(summary_table.to_string(float_format="{:.4f}".format))
        print("\n--- Average K Selected ---")
        print(avg_k_df.to_string(float_format="{:.2f}".format))
    else:
        print("No simulation results to summarize (DataFrame is empty).")