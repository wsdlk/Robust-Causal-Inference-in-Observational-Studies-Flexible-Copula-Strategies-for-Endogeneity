import numpy as np # numpy for numerical operations
from scipy.stats import norm, sem #sem for standard error of the mean
from scipy.optimize import brentq # Root-finding method for inverse CDF
import math # # math for mathematical functions
# import matplotlib.pyplot as plt # Plots removed for simulation loop
import torch # toch for tensor operations
import torch.nn as nn
import torch.nn.functional as F # Activation functions
import torch.optim as optim 
import statsmodels.api as sm
from torch.distributions.normal import Normal
import pandas as pd # DataFrame for results
from sklearn.model_selection import train_test_split

# ---- Step 1: Set Simulation Parameters ----
N_sim_samples_per_run = 3000  # Sample size for each simulation run
mu_true = 1.0
alpha_true = 2.0  # Coefficient for P (endogenous variable)
beta_true = 1.5   # Coefficient for W (exogenous variable)
sigma_xi_true = 2.0 # Std. dev of the structural error component U_t that forms U_t = sigma_xi_true * U_star_t
rho_true = 0.5    # Correlation between (P|W)* and U*
lambda_true_p_star_hat = sigma_xi_true * rho_true # Theoretical target for Coeff_P_star_hat

# For reproducibility of the entire set of simulations
np.random.seed(4242)
torch.manual_seed(4242)

# ---- MDN Definition ----
# a nn module called MDN
class MDN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_components, output_dim_per_component=1):
        # contructor for the MDN class, to initialize the object's attributes
        # self is a convention in Python to refer to the instance of the class. my_mdn=MDN(..), self inside _init_ refers to my_mdn
        super(MDN, self).__init__()
        # super(subclss, instance) is the standard way to call a method from a parent class in Python.
        # super() needs to know which specific object (instance) is making the call. self provides this context. It tells super(): "I am this particular instance of MDN, and I want to call a method from my parent class."
        # this line is crucial for inheritance.it calls the __init__ method of the parent class nn.Module and it is designed not to take any arguments.
        # super() returns a temporary object of the superclass (nn.Module), allowing access to its methods and properties.
        # MDN is specified as a subclass of nn.Module.
        # self is the current instance of the class.
        # _init_ is a special method in Python classes, called a constructor. It initializes the instance of the class when you create an object from it.
        # When you call super(MDN, self).__init__(), it initializes the parent class
        #  it's like saying: "Before I initialize my specific MDN parts, let my parent class nn.Module do its standard initialization first."
        self.input_dim = input_dim
        # It's a common pattern in constructors to take input parameters and store them as instance attributes so that the object "remembers" its configuration.
        #  This makes the input_dim value accessible from other methods within the MDN class (e.g., when defining the layers like self.fc1 = nn.Linear(input_dim, hidden_dim)), or even from outside the class if you access my_network.input_dim.
        self.hidden_dim = hidden_dim
        self.num_components = num_components
        self.output_dim_per_component = output_dim_per_component

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        # fully connected
        #hidden_dim is the number of output feartures so neurons in the hidden layer.
        self.pi_layer = nn.Linear(hidden_dim, num_components)
        self.sigma_layer = nn.Linear(hidden_dim, num_components) # Outputs log_sigma or similar, then exponentiated
        self.mu_layer = nn.Linear(hidden_dim, num_components * output_dim_per_component)

    def forward(self, x):
        # self is the instance of the class, x is the input tensor
        # forward method defines how the input data flows through the network
        h = torch.tanh(self.fc1(x))
        # tanh activation function applied to the output of the first layer
        # tanh is a common activation function that squashes the output to the range [-1, 1].
        pi = F.softmax(self.pi_layer(h), dim=-1)
       # softmax is applied to the output of the pi_layer to ensure that the mixture weights sum to 1 across components
        # dim=-1 specifies that the softmax should be applied along the last dimension of the tensor, which is typical for multi-class classification tasks.
        sigma = torch.exp(self.sigma_layer(h)) + 1e-7 # sigma = std.dev.
         # Ensure sigma is positive; adding a small epsilon for stability
        mu = self.mu_layer(h)
        # self.mu_layer(h) outputs the means for each component, reshaped later in the loss function
        return pi, sigma, mu

def mdn_loss_function(pi, sigma, mu, target, num_components, output_dim_per_component=1):
    # mu shape: (batch_size, num_components * output_dim_per_component)
    # sigma shape: (batch_size, num_components)
    # pi shape: (batch_size, num_components)
    # target shape: (batch_size, output_dim_per_component)

    # Reshape mu to (batch_size, num_components, output_dim_per_component)
    mu = mu.view(-1, num_components, output_dim_per_component)
    
    # Expand target to (batch_size, 1, output_dim_per_component) for broadcasting with mu
    target_expanded = target.unsqueeze(1) # Now (batch_size, 1, output_dim_per_component)
    
    # Expand sigma to (batch_size, num_components, 1) for broadcasting if output_dim > 1,
    # or handle appropriately if sigma is per dimension. Here sigma is per component.
    # For Normal, sigma needs to match mu's component dimension.
    sigma_expanded = sigma.unsqueeze(-1) # Now (batch_size, num_components, 1)

    # Create Normal distributions for each component
    # Normal(loc, scale) -> scale is std.dev.
    m = Normal(mu, sigma_expanded) # mu is (batch, k, out_dim), sigma_expanded is (batch, k, 1) -> broadcasts fine

    # Calculate log probabilities: log P(target | component k)
    # log_prob will have shape (batch_size, num_components, output_dim_per_component)
    log_component_prob = m.log_prob(target_expanded)
    
    # If output_dim_per_component > 1, sum log_probs over output dimensions (assuming independence)
    if output_dim_per_component == 1:
        log_component_prob = log_component_prob.squeeze(-1) # Shape: (batch_size, num_components)
    else:
        log_component_prob = torch.sum(log_component_prob, dim=-1) # Sum over output_dim -> Shape: (batch_size, num_components)

    # Weighted sum of log probabilities using log-sum-exp trick for stability
    # log(pi_k * P(target | component k)) = log(pi_k) + log(P(target | component k))
    log_weighted_prob = torch.log(pi + 1e-10) + log_component_prob # Add epsilon to pi for log stability
    
    # log sum_k exp(log_weighted_prob_k)
    log_sum_exp = torch.logsumexp(log_weighted_prob, dim=1) # Shape: (batch_size,)
    
    # Negative log-likelihood
    nll = -torch.mean(log_sum_exp)
    return nll

# ---- Helper function to compute P_star_hat ----
def get_P_star_hat(mdn_model, w_tensor_full_data, p_tensor_full_data):
    mdn_model.eval()
    with torch.no_grad():
        pi_pred_cdf, sigma_pred_cdf, mu_pred_cdf = mdn_model(w_tensor_full_data)

    # Reshape mu for CDF calculation
    # mu_pred_cdf is (batch_size, num_components * output_dim_per_component)
    mu_pred_cdf = mu_pred_cdf.view(-1, mdn_model.num_components, mdn_model.output_dim_per_component)
    
    # p_tensor_full_data is (batch_size, output_dim_per_component)
    # Expand p_tensor for component-wise CDF: (batch_size, 1, output_dim_per_component)
    p_expanded = p_tensor_full_data.unsqueeze(1)

    # sigma_pred_cdf is (batch_size, num_components)
    # Expand sigma for Normal: (batch_size, num_components, 1)
    sigma_expanded_for_normal = sigma_pred_cdf.unsqueeze(-1)

    normal_dist = Normal(mu_pred_cdf, sigma_expanded_for_normal)
    # cdfs_components will be (batch_size, num_components, output_dim_per_component)
    cdfs_components = normal_dist.cdf(p_expanded)
    
    if mdn_model.output_dim_per_component == 1:
        cdfs_components = cdfs_components.squeeze(-1) # Shape: (batch_size, num_components)
    else:
        # If multivariate target, and assuming independence for CDF product
        cdfs_components = torch.prod(cdfs_components, dim=-1) # Shape: (batch_size, num_components)
    
    # Mixture CDF: sum_k (pi_k * CDF_k(target))
    mixture_cdf_val = (pi_pred_cdf * cdfs_components).sum(dim=1) # Shape: (batch_size,)
    
    cdf_values_np = mixture_cdf_val.detach().cpu().numpy()
    
    epsilon_ppf = 1e-7 # Clipping for numerical stability of norm.ppf
    cdf_values_np = np.clip(cdf_values_np, epsilon_ppf, 1 - epsilon_ppf)
    P_star_hat_np = norm.ppf(cdf_values_np)
    return P_star_hat_np

# ---- MDN Training Parameters ----
h_dim_mdn = 50  # Hidden dimension for MDN
t_dim_mdn = 1   # Target dimension (P is 1D)
num_epochs_mdn = 150 # Reduced for speed during 100 simulations
learning_rate_mdn = 0.008

# Updated k_values_to_test: includes more values and goes up to 100
# This list significantly impacts computation time.
# Consider a sparser list for very quick tests if needed.
k_values_to_test = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100]
print(f"MDNs will be tested for k in: {k_values_to_test}")
print(f"WARNING: Testing up to k=100 with {len(k_values_to_test)} different k values per simulation will be computationally intensive.")

# ---- Simulation Loop ----
num_total_simulations = 100 # Set to 100 for the full run
all_simulation_results_list = []

for sim_run_idx in range(num_total_simulations):
    # print(f"Starting Simulation {sim_run_idx + 1}/{num_total_simulations}...") # Verbose progress

    # --- Data Generation ---
    W_sim_current = np.random.uniform(0, 1, N_sim_samples_per_run)
    mean_bivar_current = [0, 0]; cov_bivar_current = [[1, rho_true], [rho_true, 1]]
    P_star_xi_star_sim_current = np.random.multivariate_normal(mean_bivar_current, cov_bivar_current, N_sim_samples_per_run)
    P_star_sim_current = P_star_xi_star_sim_current[:, 0]; xi_star_sim_current = P_star_xi_star_sim_current[:, 1]
    U_t_sim_current = norm.cdf(P_star_sim_current) # This is U_P,t in manuscript

    # True P|W is a mixture of 2 Gaussians
    def true_mdn_parameters_data_gen_mc(W_i_val):
        pi_v=[0.3,0.7]; mu_kv=[np.sin(2*np.pi*W_i_val), np.cos(2*np.pi*W_i_val)]; sig_kv=[0.5,0.2]; return pi_v,mu_kv,sig_kv
    
    def cond_CDF_mc(P_i_val, W_i_val):
        pi_v,mu_v,sig_v = true_mdn_parameters_data_gen_mc(W_i_val)
        return sum(p_comp*norm.cdf(P_i_val,loc=m_comp,scale=s_comp) for p_comp,m_comp,s_comp in zip(pi_v,mu_v,sig_v))
    
    def inv_CDF_mc(u_i_val,W_i_val):
        def fn_to_solve(P_i_val): return cond_CDF_mc(P_i_val,W_i_val)-u_i_val
        try: return brentq(fn_to_solve,-15,15,xtol=1e-5,rtol=1e-5, maxiter=200) # Increased maxiter
        except ValueError: return np.nan
        except RuntimeError: return np.nan # Catch convergence errors

    P_sim_current = np.array([inv_CDF_mc(u,w) for u,w in zip(U_t_sim_current, W_sim_current)])
    valid_idx_current = ~np.isnan(P_sim_current)
    P_sim_current = P_sim_current[valid_idx_current]
    W_sim_current = W_sim_current[valid_idx_current]
    # P_star_sim_current also needs to be filtered by valid_idx_current if used later for verification
    xi_star_sim_current = xi_star_sim_current[valid_idx_current]
    
    N_actual_current = len(P_sim_current)
    if N_actual_current < N_sim_samples_per_run * 0.8: # Stricter check if too much data was lost, increased threshold
        print(f"  Run {sim_run_idx+1} skipped: Low effective sample size ({N_actual_current}).")
        continue
    
    xi_sim_current = sigma_xi_true*xi_star_sim_current # This is U_t
    # Structural equation: Y = mu_true + alpha_true*P + beta_true*W + U
    Y_sim_current = mu_true + alpha_true*P_sim_current + beta_true*W_sim_current + xi_sim_current
    Y_t_target_current = Y_sim_current.flatten()

    # Prepare tensors for this simulation run
    w_tensor_full_current = torch.from_numpy(W_sim_current.reshape(-1,1)).float()
    p_tensor_full_current = torch.from_numpy(P_sim_current.reshape(-1,1)).float()
    
    # Train/validation split for MSE-based k-selection
    # Ensure enough samples for split after NaN removal
    if N_actual_current < 20: # Minimum samples for a meaningful split
        print(f"  Run {sim_run_idx+1} skipped: Not enough samples for train/val split ({N_actual_current}).")
        continue
        
    test_size_mse = min(0.25, 10.0/N_actual_current if N_actual_current > 0 else 0.25) # Ensure val set has at least a few samples
    if N_actual_current * test_size_mse < 2 : test_size_mse = 2.0/N_actual_current if N_actual_current > 0 else 0.25


    W_mse_tr_c, W_mse_v_c, P_mse_tr_c, P_mse_v_c = train_test_split(
        W_sim_current, P_sim_current, test_size=test_size_mse, random_state=123 + sim_run_idx
    )
    w_tens_mse_tr_c=torch.from_numpy(W_mse_tr_c.reshape(-1,1)).float()
    p_tens_mse_tr_c=torch.from_numpy(P_mse_tr_c.reshape(-1,1)).float()
    w_tens_mse_v_c=torch.from_numpy(W_mse_v_c.reshape(-1,1)).float()
    p_tens_mse_v_c=torch.from_numpy(P_mse_v_c.reshape(-1,1)).float()

    # Storing results for different k for this simulation run
    mdn_results_for_all_k_current_sim = [] # For AIC/BIC, trained on full data
    mse_eval_results_for_all_k_current_sim = [] # For MSE_val, trained on train split

    for k_val_iteration in k_values_to_test:
        # --- MDN for AIC/BIC (trained on full data of current sim) ---
        mdn_for_aic_bic = MDN(input_dim=1, hidden_dim=h_dim_mdn, num_components=k_val_iteration, output_dim_per_component=t_dim_mdn)
        optimizer_for_aic_bic = optim.Adam(mdn_for_aic_bic.parameters(), lr=learning_rate_mdn)
        
        for epoch in range(num_epochs_mdn):
            mdn_for_aic_bic.train()
            optimizer_for_aic_bic.zero_grad()
            pi_pred, sigma_pred, mu_pred = mdn_for_aic_bic(w_tensor_full_current)
            loss = mdn_loss_function(pi_pred, sigma_pred, mu_pred, p_tensor_full_current, k_val_iteration, t_dim_mdn)
            if torch.isnan(loss) or torch.isinf(loss): break
            loss.backward()
            optimizer_for_aic_bic.step()
        
        if torch.isnan(loss) or torch.isinf(loss):
             nll_final_aic_bic = np.nan
        else:
            mdn_for_aic_bic.eval()
            with torch.no_grad():
                pi_final, sigma_final, mu_final = mdn_for_aic_bic(w_tensor_full_current)
                nll_final_aic_bic = mdn_loss_function(pi_final, sigma_final, mu_final, p_tensor_full_current, k_val_iteration, t_dim_mdn).item()
        
        num_params_mdn = sum(p.numel() for p in mdn_for_aic_bic.parameters() if p.requires_grad)
        
        # AIC = 2*num_params - 2*log_likelihood = 2*num_params + 2*NLL*N_samples (if NLL is mean)
        # The loss function is already torch.mean(log_sum_exp), so it's an average NLL per sample.
        # So, log_likelihood = -nll_final_aic_bic * N_actual_current
        log_likelihood_val = -nll_final_aic_bic * N_actual_current if not np.isnan(nll_final_aic_bic) else np.nan
        aic_val = 2 * num_params_mdn - 2 * log_likelihood_val if not np.isnan(log_likelihood_val) else np.nan
        bic_val = num_params_mdn * np.log(N_actual_current) - 2 * log_likelihood_val if not np.isnan(log_likelihood_val) else np.nan
        
        mdn_results_for_all_k_current_sim.append({
            'k_components': k_val_iteration,
            'NLL': nll_final_aic_bic, # This is mean NLL
            'AIC': aic_val,
            'BIC': bic_val,
            'model_state_dict': mdn_for_aic_bic.state_dict() if not (torch.isnan(loss) or torch.isinf(loss)) else None
        })

        # --- MDN for MSE_val (trained on training split) ---
        if w_tens_mse_tr_c.shape[0] > 0 and w_tens_mse_v_c.shape[0] > 0 : # Ensure splits are not empty
            mdn_for_mse = MDN(input_dim=1, hidden_dim=h_dim_mdn, num_components=k_val_iteration, output_dim_per_component=t_dim_mdn)
            optimizer_for_mse = optim.Adam(mdn_for_mse.parameters(), lr=learning_rate_mdn)
            
            for epoch_mse in range(num_epochs_mdn):
                mdn_for_mse.train()
                optimizer_for_mse.zero_grad()
                pi_pred_m, sigma_pred_m, mu_pred_m = mdn_for_mse(w_tens_mse_tr_c)
                loss_m = mdn_loss_function(pi_pred_m, sigma_pred_m, mu_pred_m, p_tens_mse_tr_c, k_val_iteration, t_dim_mdn)
                if torch.isnan(loss_m) or torch.isinf(loss_m): break
                loss_m.backward()
                optimizer_for_mse.step()

            validation_mse_for_k = np.nan
            if not (torch.isnan(loss_m) or torch.isinf(loss_m)):
                mdn_for_mse.eval()
                with torch.no_grad():
                    pi_val_mse, _, mu_val_mse = mdn_for_mse(w_tens_mse_v_c) # Only need pi and mu for mean prediction
                    # mu_val_mse is (batch_val, k*t_dim). If t_dim=1, (batch_val, k)
                    # pi_val_mse is (batch_val, k)
                    # Predicted P_mean = sum (pi_k * mu_k)
                    if t_dim_mdn == 1:
                        mu_val_mse_reshaped = mu_val_mse.view(-1, k_val_iteration) # (batch_val, k)
                        predicted_P_mean_val = torch.sum(pi_val_mse * mu_val_mse_reshaped, dim=1, keepdim=True)
                    else: # General case if t_dim_mdn > 1 (not used here but for completeness)
                         mu_val_mse_reshaped = mu_val_mse.view(-1, k_val_iteration, t_dim_mdn)
                         predicted_P_mean_val = torch.sum(pi_val_mse.unsqueeze(-1) * mu_val_mse_reshaped, dim=1)

                    validation_mse_for_k = F.mse_loss(predicted_P_mean_val, p_tens_mse_v_c).item()
            
            mse_eval_results_for_all_k_current_sim.append({
                'k_components': k_val_iteration,
                'MSE_val': validation_mse_for_k
            })
        else: # Handle case where splits might be empty if N_actual_current was tiny
             mse_eval_results_for_all_k_current_sim.append({
                'k_components': k_val_iteration,
                'MSE_val': np.nan
            })

    # Check if any models were successfully trained for AIC/BIC selection
    valid_mdn_results_aic_bic = [res for res in mdn_results_for_all_k_current_sim if res['model_state_dict'] is not None and not np.isnan(res['AIC'])]
    if not valid_mdn_results_aic_bic:
        print(f"  Run {sim_run_idx+1} skipped: No MDN models successfully trained for AIC/BIC selection.")
        continue
        
    best_k_config_aic = min(valid_mdn_results_aic_bic, key=lambda x: x['AIC'])
    best_k_config_bic = min(valid_mdn_results_aic_bic, key=lambda x: x['BIC'])
    
    # Check for MSE selection
    valid_mse_results = [res for res in mse_eval_results_for_all_k_current_sim if not np.isnan(res['MSE_val'])]
    k_selected_by_mse = None
    final_mdn_config_for_mse_selection = None

    if valid_mse_results:
        best_k_config_mse_val_info = min(valid_mse_results, key=lambda x: x['MSE_val'])
        k_selected_by_mse = best_k_config_mse_val_info['k_components']
        # Find the corresponding MDN model (trained on full data) for this k_selected_by_mse
        final_mdn_config_for_mse_selection = next(
            (res for res in valid_mdn_results_aic_bic if res['k_components'] == k_selected_by_mse), None
        )
        if final_mdn_config_for_mse_selection is None : # Should not happen if k_selected_by_mse is valid
             print(f"  Warning for Run {sim_run_idx+1}: MSE selected k={k_selected_by_mse}, but no full-data MDN found for it.")


    # Store results for this simulation run
    current_simulation_run_coefficients = {"sim_id": sim_run_idx + 1}
    
    # Naive OLS
    X_ols_naive = sm.add_constant(np.column_stack((P_sim_current, W_sim_current)))
    model_ols_naive = sm.OLS(Y_t_target_current, X_ols_naive).fit()
    current_simulation_run_coefficients["Naive OLS_Intercept"] = model_ols_naive.params[0]
    current_simulation_run_coefficients["Naive OLS_Coeff_P"] = model_ols_naive.params[1]
    current_simulation_run_coefficients["Naive OLS_Coeff_W"] = model_ols_naive.params[2]
    current_simulation_run_coefficients["Naive OLS_Coeff_P_star_hat"] = np.nan # Not applicable

    # Define configurations for 2sCOPE-MDN based on different k-selection criteria
    # The model_state_dict used for P_star_hat generation should always be from an MDN trained on the *full current data*
    
    # OLS with 2sCOPE-MDN (K selected by different criteria)
    criteria_configurations = [
        ("AIC-selected MDN", best_k_config_aic),
        ("BIC-selected MDN", best_k_config_bic)
    ]
    if final_mdn_config_for_mse_selection: # If MSE selection was successful and a corresponding full-data model exists
        criteria_configurations.append((f"Val.MSE-selected MDN", final_mdn_config_for_mse_selection))
    
    for criterion_name_str, mdn_configuration in criteria_configurations:
        if mdn_configuration is None or mdn_configuration['model_state_dict'] is None:
            print(f"  Skipping {criterion_name_str} for run {sim_run_idx+1} due to missing MDN config.")
            # Store NaNs for this criterion if model config is missing
            base_crit_name_key = criterion_name_str.split(" (K=")[0].replace(" MDN","") # Consistent key
            current_simulation_run_coefficients[f"{base_crit_name_key}_Intercept"] = np.nan
            current_simulation_run_coefficients[f"{base_crit_name_key}_Coeff_P"] = np.nan
            current_simulation_run_coefficients[f"{base_crit_name_key}_Coeff_W"] = np.nan
            current_simulation_run_coefficients[f"{base_crit_name_key}_Coeff_P_star_hat"] = np.nan
            current_simulation_run_coefficients[f"{base_crit_name_key}_K_selected"] = mdn_configuration['k_components'] if mdn_configuration else np.nan
            continue

        k_selected = mdn_configuration['k_components']
        
        # Load the MDN model (trained on full data for this k_selected)
        mdn_for_ols = MDN(input_dim=1, hidden_dim=h_dim_mdn, num_components=k_selected, output_dim_per_component=t_dim_mdn)
        mdn_for_ols.load_state_dict(mdn_configuration['model_state_dict'])
        
        P_star_hat_values = get_P_star_hat(mdn_for_ols, w_tensor_full_current, p_tensor_full_current)
        
        X_control_function = sm.add_constant(np.column_stack((P_sim_current, W_sim_current, P_star_hat_values)))
        model_control_function = sm.OLS(Y_t_target_current, X_control_function).fit()
        
        # Use a consistent base name for storing results
        base_crit_name_key = criterion_name_str.split(" (K=")[0].replace(" MDN","") # e.g., "AIC-selected", "BIC-selected", "Val.MSE-selected"
                                                                               
        current_simulation_run_coefficients[f"{base_crit_name_key}_Intercept"] = model_control_function.params[0]
        current_simulation_run_coefficients[f"{base_crit_name_key}_Coeff_P"] = model_control_function.params[1]
        current_simulation_run_coefficients[f"{base_crit_name_key}_Coeff_W"] = model_control_function.params[2]
        current_simulation_run_coefficients[f"{base_crit_name_key}_Coeff_P_star_hat"] = model_control_function.params[3]
        current_simulation_run_coefficients[f"{base_crit_name_key}_K_selected"] = k_selected
            
    all_simulation_results_list.append(current_simulation_run_coefficients)
    
    if (sim_run_idx + 1) % 10 == 0: # Print progress every 10 simulations
        print(f"Finished Simulation {sim_run_idx + 1}/{num_total_simulations}.")

# ---- Post-Simulation Analysis ----
results_summary_df = pd.DataFrame(all_simulation_results_list)

true_parameter_values = {
    "Intercept": mu_true, 
    "Coeff_P": alpha_true, 
    "Coeff_W": beta_true, 
    "Coeff_P_star_hat": lambda_true_p_star_hat
}

# Base names used for keys in current_simulation_run_coefficients (after .replace(" MDN",""))
key_criterion_prefixes = ["Naive OLS", "AIC-selected", "BIC-selected", "Val.MSE-selected"]
# Descriptive names for the final table
display_criterion_map = {
    "Naive OLS": "Naive OLS",
    "AIC-selected": "AIC-selected MDN",
    "BIC-selected": "BIC-selected MDN",
    "Val.MSE-selected": "Val.MSE-selected MDN" 
}
parameter_names_for_summary = ["Intercept", "Coeff_P", "Coeff_W", "Coeff_P_star_hat"]
summary_stats_list = []

for crit_prefix in key_criterion_prefixes:
    display_crit_name_for_table = display_criterion_map.get(crit_prefix, crit_prefix)
    for param_name in parameter_names_for_summary:
        column_name_to_fetch = f"{crit_prefix}_{param_name}"
        
        if column_name_to_fetch in results_summary_df.columns:
            estimates_series = results_summary_df[column_name_to_fetch].dropna()
            
            if len(estimates_series) > 0:
                avg_estimate = np.mean(estimates_series)
                std_dev_estimate = np.std(estimates_series) # Population standard deviation of estimates
                # Standard Error of the Mean Estimate
                std_error_of_mean_estimate = std_dev_estimate / np.sqrt(len(estimates_series)) if len(estimates_series) > 0 else np.nan
                
                true_val_param = true_parameter_values.get(param_name, np.nan)
                bias_estimate = (avg_estimate - true_val_param) if not np.isnan(true_val_param) else np.nan
                
                summary_stats_list.append({
                    "Criterion": display_crit_name_for_table, "Parameter": param_name, "True Value": true_val_param,
                    "Average": avg_estimate, "Std.Error": std_error_of_mean_estimate, "Bias": bias_estimate
                })
            else: # Column exists but all values were NaN after dropna
                 summary_stats_list.append({
                    "Criterion": display_crit_name_for_table, "Parameter": param_name, "True Value": true_parameter_values.get(param_name, np.nan),
                    "Average": np.nan, "Std.Error": np.nan, "Bias": np.nan
                })
        # Handle specific case for Naive OLS not having Coeff_P_star_hat
        elif crit_prefix == "Naive OLS" and param_name == "Coeff_P_star_hat":
            summary_stats_list.append({
                "Criterion": display_crit_name_for_table, "Parameter": param_name, "True Value": true_parameter_values.get(param_name, np.nan),
                "Average": np.nan, "Std.Error": np.nan, "Bias": np.nan
            })

final_summary_table = pd.DataFrame(summary_stats_list)

print("\n\n--- Monte Carlo Simulation Summary ---")
print(f"Number of simulations successfully completed: {len(results_summary_df)}") # Number of rows in DataFrame
print(final_summary_table.to_string(float_format="{:.4f}".format))

# --- Report average number of Gaussians selected ---
print("\n--- Average K selected by MDN criteria (from successful runs) ---")
# The key prefixes for K_selected are "AIC-selected", "BIC-selected", "Val.MSE-selected"
for crit_prefix_for_k in ["AIC-selected", "BIC-selected", "Val.MSE-selected"]:
    k_selected_column_name = f"{crit_prefix_for_k}_K_selected"
    if k_selected_column_name in results_summary_df.columns:
        # Filter out NaNs before calculating mean, as K might be NaN if a criterion failed for a run
        valid_k_values = results_summary_df[k_selected_column_name].dropna()
        if not valid_k_values.empty:
            avg_k_selected = valid_k_values.mean()
            display_name_for_k_report = display_criterion_map.get(crit_prefix_for_k, crit_prefix_for_k)
            print(f"Average K for {display_name_for_k_report}: {avg_k_selected:.2f} (based on {len(valid_k_values)} runs)")
        else:
            display_name_for_k_report = display_criterion_map.get(crit_prefix_for_k, crit_prefix_for_k)
            print(f"Average K for {display_name_for_k_report}: Not available (no valid K values found)")
    else:
        display_name_for_k_report = display_criterion_map.get(crit_prefix_for_k, crit_prefix_for_k)
        print(f"Average K for {display_name_for_k_report}: Not available (column '{k_selected_column_name}' not found)")

print("\n--- Script Finished ---")