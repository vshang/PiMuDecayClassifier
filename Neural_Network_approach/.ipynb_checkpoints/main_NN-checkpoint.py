#General imports

import os, sys
import time
import uproot
import numpy as np
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool
from itertools import combinations




#BDT imports

from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV, cross_validate, StratifiedKFold
from sklearn.metrics import RocCurveDisplay, auc, roc_curve
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier, plot_importance, Booster
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import joblib

#Neural Network imports

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model
from tensorflow.keras.metrics import AUC
import keras_tuner as kt  

#C++ imports

# import importlib
# import convertModel
# import treelite
# import tl2cgen
# import zipfile
# import json


#Plotting imports

import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import ListedColormap
import seaborn as sns

# z position of STRAW chambers and MNP33 magnet
STRAW1Z=183507.9
STRAW2Z=194062.9
STRAW3Z=204449.9
STRAW4Z=218875.7
MNP33Z=197645

#Kaon z decay vtx
kaonDecayZvtxCutVal = 120000

#Branching fractions of the MC samples that we use.

br_k2pi=20.43e-2 # (*)
br_k2pi_pi0d=2.427e-3
br_k3pi=5.583e-2 # (*)
br_k3pi0=1.760e-2
br_ke2=1.582e-5
br_ke3=5.07e-2 # (*)
br_ke4=4.247e-5
br_ke4n=2.55e-5
br_km2=63.56e-2
br_km3=3.352e-2 # (*)
br_km4 =1.4e-5

#Info about the variables used in the BDT and the data analysis

var_path="/home/aovelencio/PiMuDecayClassifier/PIMU_Decay_classiffier_v2/ROOT_files_variables_CSV.csv"
df_var = pd.read_csv(var_path, sep=';')
variables_list = df_var[df_var['INCLUDE'] != "NO"]['VARIABLES'].tolist()
variables_BDT = df_var[df_var['INCLUDE'] == "BDT"]['VARIABLES'].tolist()
treename="Preselection"

#Functions to load the info from the .root files

def unpack_positions(df):

    """
    Unpack the positions from the ROOT file into separate columns.
    """

    position_columns = ['fX', 'fY', 'fZ']

    for var in variables_list:
        if var == "TrackLKrPosPerp":
            continue
        if 'Pos' in var:
            for coord in position_columns:
                df[f'{var}{coord}'] = df[var].apply(
                    lambda d: d.get(coord, np.nan) if isinstance(d, dict) else np.nan
                )
                variables_BDT.append(f'{var}{coord}')
            df.drop(columns=[var], inplace=True)
            if var in variables_BDT:
                variables_BDT.remove(var)
            
    return df

def apply_filters(df, pi0s_region):

#GENERAL CONDITIONS

    #GTK-track matching
    df= df[(df['MMSKPi_SG'] > -900) & (df['MMSKMu_SG'] > -900)]

    #Veto photons using LAV, IRC, and SAC
    df = df[(df['LAVVeto'] == True) & (df['IRCSACVeto'] == True)]

    #fRmin_LKr==150
    df = df[df['TrackLKrPosPerp'] == True]

    #one Lkr cluster associated with the track
    df = df[df['AssoClusters'] > 0]

#PI0s decay region conditions

    if pi0s_region:

        # km2 suppression condition
        df = df[df['MMSKMu_SG'] > 0.01]

        #Conditions for the files with pi0s

        # pi0 decay vertex condition
        df = df[df['PiMuDecayZvertex']>0]
        df = df[df['AssoClusters'] > 1]
        df = df[df['NPi0s']==1]

    return df.reset_index(drop=True)

def load_file(filepath,pi0s=False):

    filename = os.path.basename(filepath).split('.')[0].split('C_')[1]

    df = uproot.open(filepath)[treename].arrays(library="pd")
    df = df[variables_list]
    df = apply_filters(df,pi0s)
    df_1pi0region = df.copy()
    df_1pi0region = unpack_positions(df_1pi0region)

    #Add the filename as a new column
    df_1pi0region['filename'] = filename

    print("HERRRRRE")

    return df_1pi0region

def upstream_and_downstream_by_vertex(df_1pi0region):

    #defining the upstream and downstream decay group of data
    #TODO you could play with the 3 STRAWS used to define the upstream and downstream
    #upstream: Decays from STRAW1
    #downstream:  Decays between STRAW1 and MUV3

    df_1pi0region.loc[:,"up_vs_downstream"]=df_1pi0region.apply(lambda x: "upstream" if x['PiChDecayZvertex']<185000 and x['PiChDecayZvertex']!=1 else "downstream", axis=1)
    df_1pi0region.loc[:,"up_vs_downstream_int"]=df_1pi0region.apply(lambda x: 1 if x['PiChDecayZvertex']<185000 and x['PiChDecayZvertex']!=1 else 0, axis=1)
    df_upstream=df_1pi0region.loc[df_1pi0region['up_vs_downstream']=="upstream"]
    df_downstream=df_1pi0region.loc[df_1pi0region['up_vs_downstream']=="downstream"]

    return df_1pi0region, df_upstream, df_downstream

def prepare_data(df, feature_list, variable_int):
    X = df[feature_list].values
    y = df[variable_int].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler

def build_model_wrapper(input_dim):
    def build_model(hp):
        model = Sequential()
        model.add(Dense(
            hp.Int('units1', min_value=16, max_value=128, step=16),
            activation='relu',
            input_dim=input_dim
        ))
        model.add(Dropout(hp.Float('dropout1', 0.1, 0.5, step=0.1)))

        if hp.Boolean('use_second_layer'):
            model.add(Dense(
                hp.Int('units2', min_value=8, max_value=64, step=8),
                activation='relu'))
            model.add(Dropout(hp.Float('dropout2', 0.1, 0.5, step=0.1)))

        model.add(Dense(1, activation='sigmoid'))

        model.compile(
            optimizer=Adam(hp.Choice('lr', [1e-2, 1e-3, 1e-4])),
            loss='binary_crossentropy',
            metrics=[AUC(name='auc')]
        )
        return model
    return build_model

def train_and_optimize(df, feature_list, label, max_trials=10):
    X_train, X_test, y_train, y_test, scaler = prepare_data(df, feature_list, label)
    input_dim = len(feature_list)

    tuner = kt.RandomSearch(
        build_model_wrapper(input_dim=input_dim),
        objective='val_auc',
        max_trials=max_trials,
        executions_per_trial=1,
        directory='tuning_dir',
        project_name='nn_tuning',
        overwrite=True
    )

    tuner.search_space_summary()

    tuner.search(
        X_train, y_train,
        epochs=30,
        validation_split=0.2,
        batch_size=256,
        verbose=1
    )

    tuner.results_summary()

    best_model = tuner.get_best_models(num_models=1)[0]
    y_pred = best_model.predict(X_test).ravel()
    fpr, tpr, _ = roc_curve(y_test, y_pred)
    model_auc = auc(fpr, tpr)

    return best_model, (fpr, tpr, model_auc,label)

# def prepare_data(df, feature_list, variable_int):
#     X = df[feature_list].values
#     y = df[variable_int].values
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#     scaler = StandardScaler()
#     X_train = scaler.fit_transform(X_train)
#     X_test = scaler.transform(X_test)

#     return X_train, X_test, y_train, y_test, scaler

# def build_model(hp):
#     input_dim = hp.Fixed('input_dim', 1)  # Pass this in externally via tuner configuration

#     model = Sequential()
#     model.add(Dense(
#         hp.Int('units1', min_value=16, max_value=128, step=16),
#         activation='relu',
#         input_dim=input_dim
#     ))
#     model.add(Dropout(hp.Float('dropout1', 0.1, 0.5, step=0.1)))

#     if hp.Boolean('use_second_layer'):
#         model.add(Dense(
#             hp.Int('units2', min_value=8, max_value=64, step=8),
#             activation='relu'))
#         model.add(Dropout(hp.Float('dropout2', 0.1, 0.5, step=0.1)))

#     model.add(Dense(1, activation='sigmoid'))

#     model.compile(
#         optimizer=Adam(hp.Choice('lr', values=[1e-2, 1e-3, 1e-4])),
#         loss='binary_crossentropy',
#         metrics=[AUC(name='auc')]
#     )
#     return model

# def train_and_optimize(df, feature_list, label, max_trials=10):
#     X_train, X_test, y_train, y_test, scaler = prepare_data(df, feature_list, label)

#     tuner = kt.RandomSearch(
#         build_model,
#         objective='val_auc',
#         max_trials=max_trials,
#         executions_per_trial=1,
#         directory='tuning_dir',
#         project_name='nn_tuning'
#     )

#     tuner.search_space_summary()

#     tuner.search(
#         X_train, y_train,
#         epochs=30,
#         validation_split=0.2,
#         batch_size=256,
#         callbacks=[],
#         verbose=1
#     )

#     tuner.results_summary()

#     best_model = tuner.get_best_models(num_models=1)[0]
#     y_pred = best_model.predict(X_test).ravel()
#     fpr, tpr, _ = roc_curve(y_test, y_pred)
#     model_auc = auc(fpr, tpr)

#     return best_model, (fpr, tpr ,model_auc,label)


def plot_roc(roc_info):
    plt.figure(figsize=(8,6))
    for fpr, tpr, auc_score, label in roc_info:
        plt.plot(fpr, tpr, label=f"{label} (AUC = {auc_score:.3f})")

    plt.xlabel("Upstream decay efficiency")
    plt.ylabel("Downstream decay rejection")
    plt.title("ROC Curve - Upstream vs Downstream")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()




# roc_results = train_and_evaluate(df, feature_list, models_config=model_configs)
# plot_roc(roc_results)

# model_filename = f"model_{i+1}_{config['label'].replace(' ', '_')}.h5"
# model.save(model_filename)
# print(f"Saved model to {model_filename}")


# #to load the model 
# model = load_model("my_neural_net.h5")


# import joblib
# joblib.dump(scaler, "scaler.save")

# scaler = joblib.load("scaler.save")
# X_new_scaled = scaler.transform(X_new)
# y_pred = model.predict(X_new_scaled)