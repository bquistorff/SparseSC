import SparseSC
import numpy as np
import pandas as pd
import warnings
import random

import example_graphs

warnings.simplefilter(action='ignore', category=FutureWarning)

#make sure the results are the same each time we run
random.seed(12345) 
np.random.seed(12345)

# read california prop 99 CSV as a Panda DataFrame
smoking_df = pd.read_csv('examples/california_prop99.csv', delimiter=";")

# mark the "time" column as integer
smoking_df['Year'] = smoking_df['Year'].astype('int')

# transpose to convert from the long-panel format to the a matrix of NxT
smoking_df = smoking_df.pivot_table(index='State',columns='Year',values='PacksPerCapita')

# outcome matrix (NxT)
Y = smoking_df
Y = Y.values # extract the underlying array from the data frame

N = Y.shape[0] # len(smoking_df.index) # how many units we have
T = Y.shape[1] # how many time periods we have

# mark treated unit(s)
treated_units = np.where(np.isin(smoking_df.index, ['California', 'Texas']))[0].tolist()
control_units = [u for u in range(N) if u not in treated_units]

# mark treated period(s)
T0 = [smoking_df.columns.get_loc(1989)] # smoking_df.columns.get_loc(1980)

unit_treatment_periods = np.full(N, np.nan)  # np.nan # np.datetime64('NaT')

for index, item in enumerate(T0):
    unitIndex = treated_units[index]
    unit_treatment_periods[unitIndex] = item

# find consistent window (to handle the existence of multiple treated units/periods)
finite_t_idx = unit_treatment_periods[np.isfinite(unit_treatment_periods)].astype('int')
t_max_before = min(finite_t_idx[finite_t_idx>=1])
t_max_after = T-max(finite_t_idx[finite_t_idx<=(T-1)])
print("t_max_before", t_max_before)
print("t_max_after", t_max_after)

# when estimating for each treated unit, we need to consider data indices as follows:
pre_treatment_period = [0, t_max_before]
post_treatment_period = [T - t_max_after, T - 1]
print("pre_treatment_period", pre_treatment_period)
print("post_treatment_period", post_treatment_period)

# Fit the model:
import sklearn
warnings.simplefilter(action='ignore', category=sklearn.exceptions.ConvergenceWarning)
fitted_estimates = SparseSC.estimate_effects(outcomes=Y, unit_treatment_periods=unit_treatment_periods, cf_folds=1, fit_args={'max_iter':4000, 'n_jobs':4}) # max_n_pl=-1

print("\n---------------- Results --------------\n")
