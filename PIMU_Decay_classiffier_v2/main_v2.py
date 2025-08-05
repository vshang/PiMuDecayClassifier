# 45 BDT variables (before filtering)

#---------------------------------------------------------------------------------------------------------

#This is the main source code for the PIMU Decay Classifier v2

#All the functions used for the cut based method, BDT implementation,
# trainning and testing are defined here as well as the code to make
# the respective plots.

#The general idea is to just call the functions defined here
#on the .ipynb files to run the code.

#The TODO indicates the parts of the code where you should
#change the code to adapt it to your needs.

# The *ask are the questions I have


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
from sklearn.metrics import RocCurveDisplay, auc
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier, plot_importance, Booster
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import joblib


#C++ imports

import importlib
import convertModel
import treelite
import tl2cgen
import zipfile
import json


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

    df.loc[:,"DeltaMom_KPi_track"]=df.apply(lambda x: x['KPiZeroMomentum_SG']-x['TrackMomentum'], axis=1) 

    #Check the full list of variables in the df
    df.loc[:,"DeltaDistSTRAW1_KPi_track"]=df.apply(lambda x: np.sqrt((x['KPiZeroSTRAW1Pos_SGfX']-x['TrackSTRAW1PosfX'])**2+(x['KPiZeroSTRAW1Pos_SGfY']-x['TrackSTRAW1PosfY'])**2), axis=1)
    df.loc[:,"DeltaDistSTRAW2_KPi_track"]=df.apply(lambda x: np.sqrt((x['KPiZeroSTRAW2Pos_SGfX']-x['TrackSTRAW2PosfX'])**2+(x['KPiZeroSTRAW2Pos_SGfY']-x['TrackSTRAW2PosfY'])**2), axis=1)
    df.loc[:,"DeltaDistSTRAW3_KPi_track"]=df.apply(lambda x: np.sqrt((x['KPiZeroSTRAW3Pos_SGfX']-x['TrackSTRAW3PosfX'])**2+(x['KPiZeroSTRAW3Pos_SGfY']-x['TrackSTRAW3PosfY'])**2), axis=1)
    df.loc[:,"DeltaDistSTRAW4_KPi_track"]=df.apply(lambda x: np.sqrt((x['KPiZeroSTRAW4Pos_SGfX']-x['TrackSTRAW4PosfX'])**2+(x['KPiZeroSTRAW4Pos_SGfY']-x['TrackSTRAW4PosfY'])**2), axis=1)


            
    return df

#TODO
#In case to change the goal from downstream to upstream separation to kp2 to km3 separtion or any other
#the filter condition just needs to be changed in the apply_filters function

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
    
    print("HERE1")

    filename = os.path.basename(filepath).split('.')[0].split('C_')[1]

    df = uproot.open(filepath)[treename].arrays(library="pd")
    print("HERE2")
    df = df[variables_list]
    print("HERE3")
    df = apply_filters(df,pi0s)
    df_1pi0region = df.copy()
    print("HERE4")
    df_1pi0region = unpack_positions(df_1pi0region)

    print("HERE5")
    #Add the filename as a new column
    df_1pi0region['filename'] = filename

   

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

def plot_variables(df,folder):

    """
    Plot the variables in the dataframe.
    """
    #Rigth plot plots the variable value for the different decay groups
    #Left plot plots the variable value for the downstream and upstream decay groups
    #All plots are normalized to the unity and in log scale


    rrange={
        'TrackChi2': [0,6],
        'MMSKPi_SG': [-0.1,0.1],
        'MMSKMu_SG': [-0.05,0.15],
        'MMSKPiZero_SG': [-0.1,0.1],
        'MMSKPiZeroMu_SG': [-0.025,0.025],
        'DeltaAngle_KPiZero_trackStraw12_SG': [0,0.01],
        'DeltaAngle_KPiZero_trackStraw34_SG': [0.0025,0.035],
        'PiMuZvtx': [90000,200000],
        'PiMuCDA': [0,100],
        'TrackTotalQuality': [0,10],
        'TrackHoughQuality': [0,10],
        # "ExpectedPi0LKrR": [0, 2000],
        # "ExtraClusterEnergy": [0, 80],
        # "TrkClusterEnergy": [0, 40],
        # "TrackLKrPosfZ": [2.5, 3.5],
        # "TrackMUVPosfZ": [-0.1, 0.1],
        # "TrackSTRAW1PosfZ": [7.8, 8],
        # "TrackSTRAW2PosfZ": [7.8, 8],
        # "TrackSTRAW3PosfZ": [7.8, 8],
        # "TrackSTRAW4PosfZ": [7.8, 8],

    }

    #If the variable is on the rrange dictionary, use the range defined there
    for var in variables_BDT:

        df=df

        if var == "TrackLKrPosPerp":
            continue

        if var in rrange:
            df = df[(df[var] >= rrange[var][0]) & (df[var] <= rrange[var][1])]


        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(16, 6))  # sin sharey

        # All files plot
        for file in df['filename'].unique():
            data = df[df['filename'] == file][var].dropna()
            axes[0].hist(data, bins=100, histtype='step', label=file, density=True)

        axes[0].set_title(f'{var} - All Files')
        axes[0].set_xlabel(var)
        axes[0].set_ylabel('a.u.')
        axes[0].set_yscale('log')
        axes[0].legend()

        #Upstream vs Downstream plot
        upstream = df[df['up_vs_downstream'] == 'upstream'][var].dropna()
        downstream = df[df['up_vs_downstream'] == 'downstream'][var].dropna()

        

        axes[1].hist(upstream, bins=100, histtype='step', label="Upstream", density=True, color='blue')
        axes[1].hist(downstream, bins=100, histtype='step', label="Downstream", density=True, color='orange')

        axes[1].set_title(f'{var} - Upstream vs Downstream')
        axes[1].set_xlabel(var)
        axes[1].set_ylabel('a.u.')
        axes[1].set_yscale('log')
        axes[1].legend()

        #sure folder exists
        if not os.path.exists(f'plots_downstream_vs_upstream_suppression_study/{folder}'):
            os.makedirs(f'plots_downstream_vs_upstream_suppression_study/{folder}')

        plt.tight_layout()
        plt.savefig(f'plots_downstream_vs_upstream_suppression_study/{folder}/{var}_plot.png')
        plt.show()


def training(estimator, X, y, cv,ax):
    # ========== returning detailed results of outer cv ========== #
    cv_folds = StratifiedKFold(n_splits=cv)
    
    # best params variables for storing performance results
    feature_importances=[]
    rocs=[]
    bestparams=[]
    
    # for-loop for outer cv
    for idx, (train, test) in tqdm(enumerate(cv_folds.split(X, y)), total=cv_folds.get_n_splits()):
        estimator.fit(X[train], y[train]) # running inner cv
        
        #storing results of this outer cv fold
        feature_importances.append(estimator.best_estimator_['xgbclassifier'].feature_importances_)
        viz = RocCurveDisplay.from_estimator(
            estimator,
            X[test],
            y[test],
            name="ROC fold {}".format(idx),
            ax=ax
        )
        rocs.append(viz)
        bestparams.append(estimator.best_params_)
        
    return (feature_importances, rocs, bestparams)

def pre_model_confg(label_var,df_1pi0region,input_var):

  
        
    # X, y = df_1pi0region[input_var].to_numpy(), df_1pi0region[label_var].to_numpy().flatten()
    X = df_1pi0region[input_var].to_numpy(copy=True).astype(float)
    y = df_1pi0region[label_var].to_numpy(copy=True).astype(int).flatten()

    print("===============")
    print("|   Dataset   |")
    print("===============")
    print("Input variables:")
    for var in input_var:
        print("    ", var)
    print("\nLabel variable:\n    ", label_var, "\n")


    # Cross-validation configurations
    outer_cv_opt=0

    outer_cv = 4 
    inner_cv = 3
    inner_metric = 'roc_auc'
    outer_metrics = ['roc_auc', 'average_precision']

    random_state = 1234
    n_jobs_1 = 2
    n_jobs_2 = 2

    print("========================")
    print("|   Cross validation   |")
    print("========================")
    print("Number of folds in inner cross-validation: ", inner_cv)
    print("Metric in inner cross-validation: ", inner_metric)
    print("Number of folds in outer cross-validation: ", outer_cv)
    print("Metric in outer cross-validation: ", outer_metrics)
    print("Detailed outer CV results? ","Yes" if outer_cv_opt==0 else ("No" if outer_cv_opt==1 else "Unknown option"),"\n")


    # XGBoost hyperparameter configurations
    params = dict(
        xgbclassifier__n_estimators=[400, 600, 800],
        xgbclassifier__max_depth=[6, 8, 10],
        xgbclassifier__learning_rate=[0.01, 0.1, 0.3],
    #     xgbclassifier__n_estimators=[600],
    #     xgbclassifier__max_depth=[8],
    #     xgbclassifier__learning_rate=[0.1],
    #     xgbclassifier__early_stopping_rounds=[10, 20, 50],
    )

    print("=============")
    print("|   Model   |")
    print("=============")
    print("XGBoost hyper-parameter scan:\n  ", params)

    return random_state,n_jobs_1,n_jobs_2,params,inner_metric,inner_cv,outer_cv,outer_metrics,outer_cv_opt,X,y,input_var

def cv_run(random_state,n_jobs_1,n_jobs_2,params,inner_metric,inner_cv,outer_cv,outer_metrics,outer_cv_opt,X,y,ax):
    # Defining model training pipeline (normalization and model-to-use)

    simple_results=0
    clf = make_pipeline(
        StandardScaler(),
        XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state, n_jobs=n_jobs_1, tree_method='hist')
    )

    # Defining the inner cross-validation with grid search to find optimal hyperparams
    gcv = HalvingGridSearchCV(clf, params, scoring=inner_metric, cv=inner_cv, factor=3,
                    n_jobs=1, return_train_score=False)

    t0 = time.time() # for timing the code runtime

    # Running model training with 
    # (i)  all performance results of each outer cv fold returned (outer_cv_opt==0) or 
    # (ii) one simple performance result (outer_cv_opt==1)
    if(outer_cv_opt==0):
        # ========== returning detailed results of outer cv ========== #
        (feature_importances,rocs,bestparams) = training(gcv, X, y, outer_cv,ax)

    elif(outer_cv_opt==1):
        # ========== simple training function with only a table of (auc and avg precision) per fold ========== #
        simple_results = cross_validate(gcv, X, y, scoring=outer_metrics, cv=outer_cv,
                                        n_jobs=n_jobs_2, return_train_score=False, verbose=1)
        

    t1 = time.time() # for timing the code runtime
    print("\nThe code took {:.1f} minutes to run.".format((t1-t0)/60))

    ## computation time for different input variable sets
    # All_NoTrackChi2_NotrackFitMomChange -> 150 mins for 4 x 3 grid points

    return rocs,simple_results,feature_importances,bestparams

def run_bdt_model(X,y,random_state,n_jobs_1):
    params = dict(
    n_estimators=800,
    max_depth=10,
    learning_rate=0.01
)

    clf = make_pipeline(
        StandardScaler(),
        XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state, n_jobs=n_jobs_1, tree_method='hist')
    )

    clf[1].set_params(**params)
    print("final model: ", clf[1])

    clf.fit(X, y)
    print("\nDone training final model")
    y_pred = clf.predict(X)
    y_score = clf.predict_proba(X)
    return clf, y_pred, y_score

#----------------------------------------------------------------------------------------------------------------

def best_cut(df, variable,var_min,var_max,which_up,step,s_over_sqrtsb_before_cuts):

    #This function finds the best cut for a given variable in the dataframe
    #It returns the cut value, the best s/sqrt(s+b) value and a list of s/sqrt(s+b) values for each cut value
    #The cut is the value of the variable that maximizes the s/sqrt(s+b) value

    #which_up is the variable that defines if the cut is on the upstream or downstream side

    #the combination stuff is on the .ipynb files; this one
    #  /home/aovelencio/PiMuDecayClassifier/PIMU_Decay_classiffier_v2/cut_method_downstream_vs_upstream.ipynb
    # is commented after the #TODO mark
    best_sqrt=s_over_sqrtsb_before_cuts

    cut=var_min
    sqrst=[]
    for cut_value in np.arange(var_min, var_max, step):

        if which_up== "upstream":

            dfs = df[df[variable] > cut_value]

        else:
            dfs = df[df[variable] < cut_value]
        df_upstream=dfs.loc[dfs['up_vs_downstream']=="upstream"]
        df_downstream=dfs.loc[dfs['up_vs_downstream']=="downstream"]
        if len(df_upstream) == 0 or len(df_downstream) == 0:
            continue
        s_over_sqrtsb_value = len(df_upstream)/np.sqrt(len(df_upstream)+len(df_downstream))
        if s_over_sqrtsb_value >best_sqrt:
                cut = cut_value
                best_sqrt = s_over_sqrtsb_value

        sqrst.append(s_over_sqrtsb_value)

    if best_sqrt==s_over_sqrtsb_before_cuts:
        return None, None, sqrst

    return cut, best_sqrt,sqrst


def best_cut2(df, variable,var_min,var_max,which_up,step,s_over_sqrtsb_before_cuts):

    #Same as best_cut but for the km3 suppression study

    best_sqrt=s_over_sqrtsb_before_cuts

    cut=var_min
    sqrst=[]
    for cut_value in np.arange(var_min, var_max, step):

        if which_up== "upstream":

            dfs = df[df[variable] > cut_value]

        else:
            dfs = df[df[variable] < cut_value]
        df_upstream=dfs.loc[dfs['filename']=="k2pi"]
        df_downstream=dfs.loc[dfs['filename']=="km3"]
        if len(df_upstream) == 0 or len(df_downstream) == 0:
            continue
        s_over_sqrtsb_value = len(df_upstream)/np.sqrt(len(df_upstream)+len(df_downstream))
        if s_over_sqrtsb_value >best_sqrt:
                cut = cut_value
                best_sqrt = s_over_sqrtsb_value

        sqrst.append(s_over_sqrtsb_value)

    if best_sqrt==s_over_sqrtsb_before_cuts:
        return None, None, sqrst

    return cut, best_sqrt,sqrst



def save_model(clf, filename):
    with open(f"models/{filename}.model","wb") as f:
        pickle.dump(clf, f) 


def convert_model(input_mode):

    # Automatically create Library/bin inside venv to avoid Treelite errors
    venv_path = None
    if venv_path:
        bin_path = os.path.join(venv_path, 'Library', 'bin')
        os.makedirs(bin_path, exist_ok=True)

    # Load the pipeline
    with open(f"models/{input_mode}.model", "rb") as f:
        clf = pickle.load(f)

    # Extract the scalar and the XGB model
    scaler = clf.named_steps['standardscaler']
    xgb_model = clf.named_steps['xgbclassifier']

    # Get the booster and save it to a JSON file (needed for Treelite)
    booster = xgb_model.get_booster()

    # Export the Treelite model
    output_zip = f'bdt_model_{input_mode}_pkg.zip'


    # Assuming 'booster' is your trained XGBoost model
    tl_model = treelite.Model.from_xgboost(booster)


    # Export source package using TL2cgen
    tl2cgen.export_srcpkg(
        model=tl_model,
        toolchain='msvc',
        pkgpath=output_zip,
        libname='predictor',
        options={"language": "c++"},
    )

    print("Treelite model exported to:", output_zip)

    # Extract the ZIP file
    extract_dir = f'bdt_model_{input_mode}_pkg'
    with zipfile.ZipFile(output_zip, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)

    print("Extracted zip to:", extract_dir)



    # Helper function to export the scalar parameters and XGBoost model
    def export_pipeline(clf, output_folder="models"):
        os.makedirs(output_folder, exist_ok=True)

        # Save scaler parameters
        scaler = clf.named_steps['standardscaler']
        means = scaler.mean_.tolist()
        scales = scaler.scale_.tolist()

        print("Scaler parameters:")
        for i, (m, s) in enumerate(zip(means, scales)):
            print(f"Feature {i}: mean = {m:.6f}, scale = {s:.6f}")

        scaler_path = os.path.join(output_folder, "scaler_params.json")
        with open(scaler_path, "w") as f:
            json.dump({"mean": means, "scale": scales}, f)

        # Save XGBoost model as tree-based JSON
        booster = clf.named_steps['xgbclassifier'].get_booster()
        xgb_model_path = os.path.join(output_folder, "xgb_model.json")
        booster.dump_model(xgb_model_path, dump_format="json")

        print(f"\n Scaler and model exported to folder: {output_folder}")

    export_pipeline(clf, output_folder="models")



    # Reload the convertModel module to ensure it has the latest changes
    importlib.reload(convertModel)

    # Use exported json files to generate C++ code for trained model
    convertModel.generate_cpp_code(input_folder="models", output_folder="models", output_basename=f"predictor_{input_mode}")


def plot_variables_v2(df):

    #All plots are normalized to the unity and in log scale

    rrange={
        'TrackChi2': [0,6],
        'MMSKPi_SG': [-0.3,0.3],
        'MMSKMu_SG': [-0.3,0.3],
        'MMSKPiZero_SG': [-0.1,0.1],
        'MMSKPiZeroMu_SG': [-0.025,0.025],
        'DeltaAngle_KPiZero_trackStraw12_SG': [0,0.01],
        'DeltaAngle_KPiZero_trackStraw34_SG': [0.0025,0.035],
        'PiMuCDA': [0,100],
        'TrackTotalQuality': [0,10],
        'TrackHoughQuality': [0,10],
        # "ExpectedPi0LKrR": [0, 2000],
        # "ExtraClusterEnergy": [0, 80],
        # "TrkClusterEnergy": [0, 40],
        # "TrackLKrPosfZ": [2.5, 3.5],
        # "TrackMUVPosfZ": [-0.1, 0.1],
        # "TrackSTRAW1PosfZ": [7.8, 8],
        # "TrackSTRAW2PosfZ": [7.8, 8],
        # "TrackSTRAW3PosfZ": [7.8, 8],
        # "TrackSTRAW4PosfZ": [7.8, 8],

    }

    #If the variable is on the rrange dictionary, use the range defined there
    for var in variables_BDT:

        df=df

        if var == "TrackLKrPosPerp":
            continue

        if var in rrange:
            df = df[(df[var] >= rrange[var][0]) & (df[var] <= rrange[var][1])]

        fig, ax = plt.subplots(1, figsize=(6.4, 4.8))

        df_km3 = df[df['filename'] == 'km3'][var].dropna()
        df_k2pi = df[df['filename'] == 'k2pi'][var].dropna()

        ax.hist(df_km3, bins=100, histtype='step', label="Km3", density=True, color='blue')
        ax.hist(df_k2pi, bins=100, histtype='step', label="K2pi", density=True, color='orange')

        ax.set_title(f'{var} - km3 vs k2pi')
        ax.set_xlabel(var)
        ax.set_ylabel('a.u.')
        ax.set_yscale('log')
        ax.legend()

        plt.tight_layout()
        plt.savefig(f'plots_km3_vs_k2pi_suppression_study/{var}_plot.png')
        plt.show()
