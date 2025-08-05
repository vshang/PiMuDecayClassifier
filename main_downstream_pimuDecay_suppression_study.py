import os, sys
import time
import uproot
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import ListedColormap
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV, cross_validate, StratifiedKFold
from sklearn.metrics import RocCurveDisplay, auc
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier, plot_importance, Booster
import pickle
import joblib
from tqdm import tqdm
import zipfile
import treelite
import tl2cgen
import importlib
import convertModel
import json

# z position of STRAW chambers and MNP33 magnet
STRAW1Z=183507.9
STRAW2Z=194062.9
STRAW3Z=204449.9
STRAW4Z=218875.7
MNP33Z=197645


inputs_vars={"NoTrackChi2":     ['MMSKPi_SG','MMSKMu_SG','MMSKPiZero_SG','MMSKPiZeroMu_SG',
            'TrackLKrEoP','TrackCDA','DeltaAngle_KPiZero_trackStraw12_SG','DeltaAngle_KPiZero_trackStraw34_SG',
            'PiMuZvtx','PiMuCDA','DeltaMom_KPi_track',
            'DeltaDistSTRAW1_KPi_track','DeltaDistSTRAW2_KPi_track',
            'DeltaDistSTRAW3_KPi_track','DeltaDistSTRAW4_KPi_track',
            'DeltaSlopeX_trackFit_BeforeMagnet','DeltaSlopeY_trackFit_BeforeMagnet',
            'DeltaSlopeX_trackFit_AfterMagnet','DeltaSlopeY_trackFit_AfterMagnet',
            'TrackTotalQuality','TrackHoughQuality'],

            "NoMMSKPiZero_NoMMSKPiZeroMu":      ['TrackChi2','MMSKPi_SG','MMSKMu_SG',
            'TrackLKrEoP','TrackCDA','DeltaAngle_KPiZero_trackStraw12_SG','DeltaAngle_KPiZero_trackStraw34_SG',
            'PiMuZvtx','PiMuCDA','DeltaMom_KPi_track',
            'DeltaDistSTRAW1_KPi_track','DeltaDistSTRAW2_KPi_track',
            'DeltaDistSTRAW3_KPi_track','DeltaDistSTRAW4_KPi_track',
            'DeltaSlopeX_trackFit_BeforeMagnet','DeltaSlopeY_trackFit_BeforeMagnet',
            'DeltaSlopeX_trackFit_AfterMagnet','DeltaSlopeY_trackFit_AfterMagnet',
            'TrackTotalQuality','TrackHoughQuality'],

            "All":      ['TrackChi2','MMSKPi_SG','MMSKMu_SG','MMSKPiZero_SG','MMSKPiZeroMu_SG',
            'TrackLKrEoP','TrackCDA','DeltaAngle_KPiZero_trackStraw12_SG','DeltaAngle_KPiZero_trackStraw34_SG',
            'PiMuZvtx','PiMuCDA','DeltaMom_KPi_track',
            'DeltaDistSTRAW1_KPi_track','DeltaDistSTRAW2_KPi_track',
            'DeltaDistSTRAW3_KPi_track','DeltaDistSTRAW4_KPi_track',
            'DeltaSlopeX_trackFit_BeforeMagnet','DeltaSlopeY_trackFit_BeforeMagnet',
            'DeltaSlopeX_trackFit_AfterMagnet','DeltaSlopeY_trackFit_AfterMagnet',
            'TrackTotalQuality','TrackHoughQuality'],

            "All_NoTrackChi2_NotrackFitMomChange":      ['MMSKPi_SG','MMSKMu_SG','MMSKPiZero_SG','MMSKPiZeroMu_SG',
            'TrackLKrEoP','TrackCDA','DeltaAngle_KPiZero_trackStraw12_SG','DeltaAngle_KPiZero_trackStraw34_SG',
            'PiMuZvtx','PiMuCDA','DeltaMom_KPi_track',
            'DeltaDistSTRAW1_KPi_track','DeltaDistSTRAW2_KPi_track',
            'DeltaDistSTRAW3_KPi_track','DeltaDistSTRAW4_KPi_track',
            'DeltaSlopeX_trackFit_BeforeMagnet','DeltaSlopeY_trackFit_BeforeMagnet',
            'DeltaSlopeX_trackFit_AfterMagnet','DeltaSlopeY_trackFit_AfterMagnet',
            'TrackTotalQuality','TrackHoughQuality'],

            "No_DeltaAngle_KPiZero_trackStraw12_SG":        ['TrackChi2','MMSKPi_SG','MMSKMu_SG','MMSKPiZero_SG','MMSKPiZeroMu_SG',
            'TrackLKrEoP','TrackCDA','DeltaAngle_KPiZero_trackStraw34_SG',
            'PiMuZvtx','PiMuCDA','DeltaMom_KPi_track',
            'DeltaDistSTRAW1_KPi_track','DeltaDistSTRAW2_KPi_track',
            'DeltaDistSTRAW3_KPi_track','DeltaDistSTRAW4_KPi_track',
            'DeltaSlopeX_trackFit_BeforeMagnet','DeltaSlopeY_trackFit_BeforeMagnet',
            'DeltaSlopeX_trackFit_AfterMagnet','DeltaSlopeY_trackFit_AfterMagnet',
            'TrackTotalQuality','TrackHoughQuality']
            }

def get_input_vars(input_mode):
    """
    Returns the input variables for the model based on the input mode.
    """
    if input_mode in inputs_vars:
        return inputs_vars[input_mode]
    else:
        raise ValueError(f"Input mode '{input_mode}' is not defined. Available modes: {list(inputs_vars.keys())}")

def load_file(filepath):

    treename="Preselection"
    variables=["KDecayZvertex","PiChDecay","PiChDecayZvertex","NPi0s","TrackPID",
            "trackTime","KTAGTime","MUV3Time","Pi0Time",
            "KPiZeroSTRAW1Pos","KPiZeroSTRAW2Pos","KPiZeroSTRAW3Pos","KPiZeroSTRAW4Pos",
            "TrackSTRAW1Pos","TrackSTRAW2Pos","TrackSTRAW3Pos","TrackSTRAW4Pos",
            "KPiZeroMomentum","TrackMomentum","TrackMomentumBeforeFit",
            "TrackSlopeXBeforeMagnet","TrackSlopeYBeforeMagnet","TrackSlopeXAfterMagnet","TrackSlopeYAfterMagnet",
            "TrackSlopeXBeforeFit","TrackSlopeYBeforeFit",
            "TrackChi2","MMSKPi_SG","MMSKMu_SG","MMSKPiZero_SG","MMSKPiZeroMu_SG",
            "TrackLKrEoP","TrackCDA","DeltaAngle_KPiZero_trackStraw12_SG","DeltaAngle_KPiZero_trackStraw34_SG",
            "PiMuZvtx","PiMuCDA","TrackTotalQuality","TrackHoughQuality"]

    # Selecting events with exactly one good pi0 candidate
    for df in uproot.iterate(filepath+":"+treename, variables, step_size=5000000, library='pd'):
        df_1pi0region=df.loc[(df['NPi0s']==1) & (df['MMSKPi_SG']>-900) & (df['MMSKMu_SG']>-900)]
        break
  
    df_1pi0region = df_1pi0region.copy()
    df_1pi0region['KPiZeroSTRAW1PosfX'] = df_1pi0region['KPiZeroSTRAW1Pos'].apply(lambda d: d['fX'])
    df_1pi0region['KPiZeroSTRAW1PosfY'] = df_1pi0region['KPiZeroSTRAW1Pos'].apply(lambda d: d['fY'])
    df_1pi0region['KPiZeroSTRAW1PosfZ'] = df_1pi0region['KPiZeroSTRAW1Pos'].apply(lambda d: d['fZ'])
    df_1pi0region['KPiZeroSTRAW2PosfX'] = df_1pi0region['KPiZeroSTRAW2Pos'].apply(lambda d: d['fX'])
    df_1pi0region['KPiZeroSTRAW2PosfY'] = df_1pi0region['KPiZeroSTRAW2Pos'].apply(lambda d: d['fY'])
    df_1pi0region['KPiZeroSTRAW2PosfZ'] = df_1pi0region['KPiZeroSTRAW2Pos'].apply(lambda d: d['fZ'])
    df_1pi0region['KPiZeroSTRAW3PosfX'] = df_1pi0region['KPiZeroSTRAW3Pos'].apply(lambda d: d['fX'])
    df_1pi0region['KPiZeroSTRAW3PosfY'] = df_1pi0region['KPiZeroSTRAW3Pos'].apply(lambda d: d['fY'])
    df_1pi0region['KPiZeroSTRAW3PosfZ'] = df_1pi0region['KPiZeroSTRAW3Pos'].apply(lambda d: d['fZ'])
    df_1pi0region['KPiZeroSTRAW4PosfX'] = df_1pi0region['KPiZeroSTRAW4Pos'].apply(lambda d: d['fX'])
    df_1pi0region['KPiZeroSTRAW4PosfY'] = df_1pi0region['KPiZeroSTRAW4Pos'].apply(lambda d: d['fY'])
    df_1pi0region['KPiZeroSTRAW4PosfZ'] = df_1pi0region['KPiZeroSTRAW4Pos'].apply(lambda d: d['fZ'])
    df_1pi0region['TrackSTRAW1PosfX'] = df_1pi0region['TrackSTRAW1Pos'].apply(lambda d: d['fX'])
    df_1pi0region['TrackSTRAW1PosfY'] = df_1pi0region['TrackSTRAW1Pos'].apply(lambda d: d['fY'])
    df_1pi0region['TrackSTRAW1PosfZ'] = df_1pi0region['TrackSTRAW1Pos'].apply(lambda d: d['fZ'])
    df_1pi0region['TrackSTRAW2PosfX'] = df_1pi0region['TrackSTRAW2Pos'].apply(lambda d: d['fX'])
    df_1pi0region['TrackSTRAW2PosfY'] = df_1pi0region['TrackSTRAW2Pos'].apply(lambda d: d['fY'])
    df_1pi0region['TrackSTRAW2PosfZ'] = df_1pi0region['TrackSTRAW2Pos'].apply(lambda d: d['fZ'])
    df_1pi0region['TrackSTRAW3PosfX'] = df_1pi0region['TrackSTRAW3Pos'].apply(lambda d: d['fX'])
    df_1pi0region['TrackSTRAW3PosfY'] = df_1pi0region['TrackSTRAW3Pos'].apply(lambda d: d['fY'])
    df_1pi0region['TrackSTRAW3PosfZ'] = df_1pi0region['TrackSTRAW3Pos'].apply(lambda d: d['fZ'])
    df_1pi0region['TrackSTRAW4PosfX'] = df_1pi0region['TrackSTRAW4Pos'].apply(lambda d: d['fX'])
    df_1pi0region['TrackSTRAW4PosfY'] = df_1pi0region['TrackSTRAW4Pos'].apply(lambda d: d['fY'])
    df_1pi0region['TrackSTRAW4PosfZ'] = df_1pi0region['TrackSTRAW4Pos'].apply(lambda d: d['fZ'])

    return df_1pi0region

def plot_truth_decay_vertex(df_1pi0region, filename):

    if not os.path.exists(filename):
        os.makedirs(filename)

    print("There are {:.2f}% of events in which the pion did not decay.".format(100.*len(df_1pi0region.loc[df_1pi0region['PiChDecay']==0])/len(df_1pi0region)))

    ax=df_1pi0region['KDecayZvertex'].plot.hist(bins=100,histtype='step')
    ax.set_xlabel("z position of K+ decay vertex [mm]")
    plt.show();
    ax.get_figure().savefig(f"{filename}/truth_KdecayZvtx.pdf")

    ax=df_1pi0region.loc[df_1pi0region['PiChDecay']==1]['PiChDecayZvertex'].plot.hist(bins=100,histtype='step', density=True)
    ax.set_xlabel("z position of pi+ decay vertex [mm]")
    ymin=ax.get_ylim()[0]
    ymax=ax.get_ylim()[1]
    plt.vlines(STRAW1Z, ymin, ymax, 'r', '--')
    plt.vlines(STRAW2Z, ymin, ymax, 'r', '--')
    plt.vlines(STRAW3Z, ymin, ymax, 'r', '--')
    plt.vlines(STRAW4Z, ymin, ymax, 'r', '--')
    plt.vlines(MNP33Z, ymin, ymax, 'm', '--')
    plt.show();
    ax.get_figure().savefig(f"{filename}/truth_PiMudecayZvtx.pdf")

    fig, ax = plt.subplots(1)
    plt.hist2d(df_1pi0region.loc[df_1pi0region['PiChDecay']==1]["PiChDecayZvertex"], df_1pi0region.loc[df_1pi0region['PiChDecay']==1]["KDecayZvertex"], bins=80, cmap='Blues')
    ax.set_xlabel("z position of pi+ decay vertex [mm]")
    ax.set_ylabel("z position of K+ decay vertex [mm]")
    ymin=ax.get_ylim()[0]
    ymax=ax.get_ylim()[1]
    plt.vlines(STRAW1Z, ymin, ymax, 'r', '--')
    plt.vlines(STRAW2Z, ymin, ymax, 'r', '--')
    plt.vlines(STRAW3Z, ymin, ymax, 'r', '--')
    plt.vlines(STRAW4Z, ymin, ymax, 'r', '--')
    plt.vlines(MNP33Z, ymin, ymax, 'm', '--')
    plt.show();
    ax.get_figure().savefig(f"{filename}/truth_PiMudecayZvtx_vs_KdecayZvtx.pdf")

    return 

def plot_timing_info(df_1pi0region, filename):

    ax=(df_1pi0region['trackTime']-df_1pi0region['KTAGTime']).plot.hist(bins=100,histtype='step')
    ax.set_xlabel(r"$t_{track}$ - $t_{KTAG}$ [ns]")
    plt.show();
    ax.get_figure().savefig(f"{filename}/timeTrack-timeKTAG.pdf")

    ax=(df_1pi0region['trackTime']-df_1pi0region['MUV3Time']).plot.hist(bins=100,histtype='step')
    ax.set_xlabel(r"$t_{track}$ - $t_{MUV3}$ [ns]")
    plt.show();
    ax.get_figure().savefig(f"{filename}/timeTrack-timeMUV3.pdf")

    ax=(df_1pi0region['trackTime']-df_1pi0region['Pi0Time']).plot.hist(bins=100,histtype='step')
    ax.set_xlabel(r"$t_{track}$ - $t_{\pi^{0}}$ [ns]")
    plt.show();
    ax.get_figure().savefig(f"{filename}/timeTrack-timePi0.pdf")

    return

def drawPlot_mms_vs_trkmom(df_1pi0region,key,rmin=None,rmax=None):
    if(rmin!=None and rmax!=None):
        df_1pi0region_reduced=df_1pi0region.loc[(df_1pi0region[key]>rmin) & (df_1pi0region[key]<rmax)]
    elif(rmin!=None):
        df_1pi0region_reduced=df_1pi0region.loc[df_1pi0region[key]>rmin]
    elif(rmax!=None):
        df_1pi0region_reduced=df_1pi0region.loc[df_1pi0region[key]<rmax]
    else:
        df_1pi0region_reduced=df_1pi0region
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    ax1.hist2d(df_1pi0region_reduced[key], df_1pi0region_reduced["TrackMomentum"], bins=80, cmap='GnBu')
    ax1.set_xlabel(key)
    ax1.set_ylabel("TrackMomentum")

    ax2.hist(df_1pi0region_reduced[key],bins=100,histtype='step')
    ax2.set_xlabel(key)
    
    plt.show()

def define_new_variables(df_1pi0region):
    df_1pi0region.loc[:,"DeltaMom_KPi_track"]=df_1pi0region.apply(lambda x: x['KPiZeroMomentum']-x['TrackMomentum'], axis=1)
    df_1pi0region.loc[:,"DeltaDistSTRAW1_KPi_track"]=df_1pi0region.apply(lambda x: np.sqrt((x['KPiZeroSTRAW1PosfX']-x['TrackSTRAW1PosfX'])**2+(x['KPiZeroSTRAW1PosfY']-x['TrackSTRAW1PosfY'])**2), axis=1)
    df_1pi0region.loc[:,"DeltaDistSTRAW2_KPi_track"]=df_1pi0region.apply(lambda x: np.sqrt((x['KPiZeroSTRAW2PosfX']-x['TrackSTRAW2PosfX'])**2+(x['KPiZeroSTRAW2PosfY']-x['TrackSTRAW2PosfY'])**2), axis=1)
    df_1pi0region.loc[:,"DeltaDistSTRAW3_KPi_track"]=df_1pi0region.apply(lambda x: np.sqrt((x['KPiZeroSTRAW3PosfX']-x['TrackSTRAW3PosfX'])**2+(x['KPiZeroSTRAW3PosfY']-x['TrackSTRAW3PosfY'])**2), axis=1)
    df_1pi0region.loc[:,"DeltaDistSTRAW4_KPi_track"]=df_1pi0region.apply(lambda x: np.sqrt((x['KPiZeroSTRAW4PosfX']-x['TrackSTRAW4PosfX'])**2+(x['KPiZeroSTRAW4PosfY']-x['TrackSTRAW4PosfY'])**2), axis=1)
    df_1pi0region.loc[:,"DeltaMom_trackFit"]=df_1pi0region.apply(lambda x: x['TrackMomentum']-x['TrackMomentumBeforeFit'], axis=1)
    df_1pi0region.loc[:,"DeltaSlopeX_trackFit_BeforeMagnet"]=df_1pi0region.apply(lambda x: x['TrackSlopeXBeforeMagnet']-x['TrackSlopeXBeforeFit'], axis=1)
    df_1pi0region.loc[:,"DeltaSlopeY_trackFit_BeforeMagnet"]=df_1pi0region.apply(lambda x: x['TrackSlopeYBeforeMagnet']-x['TrackSlopeYBeforeFit'], axis=1)
    df_1pi0region.loc[:,"DeltaSlopeX_trackFit_AfterMagnet"]=df_1pi0region.apply(lambda x: x['TrackSlopeXAfterMagnet']-x['TrackSlopeXBeforeFit'], axis=1)
    df_1pi0region.loc[:,"DeltaSlopeY_trackFit_AfterMagnet"]=df_1pi0region.apply(lambda x: x['TrackSlopeYAfterMagnet']-x['TrackSlopeYBeforeFit'], axis=1)

    return df_1pi0region

def def_upstream_and_downstream_by_vertex(df_1pi0region):
    #defining the upstream and downstream decay group of data
    df_1pi0region.loc[:,"up_vs_downstream"]=df_1pi0region.apply(lambda x: "upstream" if x['PiChDecayZvertex']<185000 and x['PiChDecayZvertex']!=1 else "downstream", axis=1)
    df_1pi0region.loc[:,"up_vs_downstream_int"]=df_1pi0region.apply(lambda x: 1 if x['PiChDecayZvertex']<185000 and x['PiChDecayZvertex']!=1 else 0, axis=1)
    df_upstream=df_1pi0region.loc[df_1pi0region['up_vs_downstream']=="upstream"]
    df_downstream=df_1pi0region.loc[df_1pi0region['up_vs_downstream']=="downstream"]

    return df_upstream, df_downstream


def drawPlot_up_vs_downstream(df_1pi0region,df_upstream,df_downstream,key,filename,rmin=None,rmax=None):

    

    if(rmin!=None and rmax!=None):
        df_1pi0region_reduced=df_1pi0region.loc[(df_1pi0region[key]>rmin) & (df_1pi0region[key]<rmax)]
        df_upstream_reduced=df_upstream.loc[(df_upstream[key]>rmin) & (df_upstream[key]<rmax)]
        df_downstream_reduced=df_downstream.loc[(df_downstream[key]>rmin) & (df_downstream[key]<rmax)]
    elif(rmin!=None):
        df_1pi0region_reduced=df_1pi0region.loc[df_1pi0region[key]>rmin]
        df_upstream_reduced=df_upstream.loc[df_upstream[key]>rmin]
        df_downstream_reduced=df_downstream.loc[df_downstream[key]>rmin]
    elif(rmax!=None):
        df_1pi0region_reduced=df_1pi0region.loc[df_1pi0region[key]<rmax]
        df_upstream_reduced=df_upstream.loc[df_upstream[key]<rmax]
        df_downstream_reduced=df_downstream.loc[df_downstream[key]<rmax]
    else:
        df_1pi0region_reduced=df_1pi0region
        df_upstream_reduced=df_upstream
        df_downstream_reduced=df_downstream
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))


    # ymin=ax1.get_ylim()[0]
    # ymax=ax1.get_ylim()[1]
    # ax1.vlines(STRAW1Z, ymin, ymax, 'r', '--', lw=1)
    # ax1.vlines(STRAW2Z, ymin, ymax, 'r', '--', lw=1)
    # ax1.vlines(STRAW3Z, ymin, ymax, 'r', '--', lw=1)
    # ax1.vlines(STRAW4Z, ymin, ymax, 'r', '--', lw=1)
    # ax1.vlines(MNP33Z, ymin, ymax, 'm', '--', lw=1)

   
    ax1.vlines(STRAW1Z, 'r', '--', lw=1)
    ax1.vlines(STRAW2Z, 'r', '--', lw=1)
    ax1.vlines(STRAW3Z, 'r', '--', lw=1)
    ax1.vlines(STRAW4Z, 'r', '--', lw=1)
    ax1.vlines(MNP33Z,  'm', '--', lw=1)

    print(key)
               
    ax2.hist(df_upstream_reduced[key],bins=100,histtype='step',label='upstream decay (<185m)',density=True)
    ax2.hist(df_downstream_reduced[key],bins=100,histtype='step',label='downstream decay (>185m)',density=True)
    ax2.set_xlabel(key)
    ax2.set_yscale('log')

    value_95_upstream = np.percentile(df_upstream_reduced[key], 95)
    plt.axvline(value_95_upstream, color='#1f77b4', linestyle='--', label=f'95% cutoff upstream: {value_95_upstream:.2f}')

    value_90_upstream = np.percentile(df_upstream_reduced[key], 90)
    plt.axvline(value_90_upstream, color='#aec7e8', linestyle='--', label=f'90% cutoff upstream: {value_90_upstream:.2f}') 

    value_95_downstream = np.percentile(df_downstream_reduced[key], 95)
    plt.axvline(value_95_downstream, color='#d62728', linestyle='--', label=f'95% cutoff upstream: {value_95_downstream:.2f}') 

    value_90_downstream = np.percentile(df_downstream_reduced[key], 90)
    plt.axvline(value_90_downstream, color='#ff9896', linestyle='--', label=f'90% cutoff upstream: {value_90_downstream:.2f}') 
    ax2.legend()
    plt.show();
    folder_path=f"{filename}/"
    fig.savefig(folder_path+"upstream_vs_downstreamPiMudecay_{}.pdf".format(key))

    return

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


def pre_model_confg(label_var,input_mode,df_1pi0region):

    input_var=inputs_vars[input_mode]
        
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

def plot_summary_roc(rocs,filename, benchmark=None):
    aucs=[]
    fprs=[]
     
    # defines tpr benchpoints on the ROC curve
    mean_tpr=np.concatenate((np.linspace(0.01, 0.51, 500, endpoint=False),np.linspace(0.6, 1, 400))) 

    # extracting AUC and FPR info from all folds
    for viz in rocs:
        aucs.append(viz.roc_auc)
        interp_fpr = np.interp(mean_tpr, viz.tpr, viz.fpr)
        fprs.append(interp_fpr)
    
    # plotting the mean ROC curve
    fig, ax = plt.subplots(1, figsize=(6.4, 4.8))
    mean_fpr = np.mean(fprs, axis=0)
    mean_fpr = np.clip(mean_fpr, 1e-6, None)  # prevent divide-by-zero
    mean_ifpr = 1 / mean_fpr   
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs, ddof=1)
    line=ax.plot(
        mean_tpr,
        mean_ifpr,
        color="b",
        label=r"Mean ROC (AUC = %0.3f $\pm$ %0.3f)" % (mean_auc, std_auc),
        lw=2,
        alpha=0.8,
    )
    
    # plotting the 1-sigma band of ROC curve
    std_fpr = np.std(fprs, axis=0)
    std_ifpr = std_fpr / (mean_fpr ** 2)
    ifprs_upper = mean_ifpr + std_ifpr
    ifprs_lower = np.maximum(mean_ifpr - std_ifpr, 0)
    fill=ax.fill_between(
        mean_tpr,
        ifprs_lower,
        ifprs_upper,
        color="grey",
        alpha=0.2,
        label=r"$\pm$ 1 std. dev.",
    )
    
    # Drawing benchmarks from cut-based methods or some working points
    if(benchmark!=None):
        star=ax.scatter(benchmark[0], benchmark[1], s=320, marker='*',label="cut-based")

    ax.set(
        xlim=[0.01, 1.05],
        ylim=[1, 50000.05],
        title="Receiver operating characteristic - XGBoost",
    )
    ax.set_xlabel('upstream decay efficiency')
    ax.set_ylabel('downstream decay rejection')
    plt.yscale('log')
    lgnd=ax.legend(loc="upper right",markerscale=.5)

    plt.show()
    
    fig.savefig(f"{filename}/roc.pdf")

    return
    
def plot_summary_featureImportance(feature_importances, input_var,filename):
    fig, ax = plt.subplots(1, figsize=(6.4, 4.8))
    mean=np.mean(feature_importances, axis=0)
    std=np.std(feature_importances, axis=0)
    plt.barh(input_var,mean, xerr=std)
    fig.savefig(f"{filename}/feature_importance.pdf")

    return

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

def save_model(clf, filename):
    with open(f"models/up_vs_downstream_bdt_{filename}.model","wb") as f:
        pickle.dump(clf, f) 

def save_model2(clf, filename):
    with open(f"models/ROC_up_vs_downstream_bdt_{filename}.model","wb") as f:
        pickle.dump(clf, f) 


def optimal_cut(df_1pi0region,df_upstream,df_downstream,s_over_sqrtsb):
    maxRatio=1
    optimalCut=0
    ratio_list=[]
    step=0.001
    last_valid_idx = None
    for idx, cut_val in enumerate(np.linspace(0,1,int(1/step)+1)):
        df_1pi0region_selected=df_1pi0region.loc[(df_1pi0region['BDTscore']>cut_val)]
        df_upstream_selected=df_1pi0region_selected.loc[df_1pi0region['up_vs_downstream']=="upstream"]
        df_downstream_selected=df_1pi0region_selected.loc[df_1pi0region['up_vs_downstream']=="downstream"]
        #Stop once no downstream events pass BDT cut anymore
        if(len(df_downstream_selected)==0):
            last_valid_idx = idx
            break
        ratio=len(df_upstream_selected)/np.sqrt(len(df_upstream_selected)+len(df_downstream_selected))
        ratio_list.append(ratio)
        if(ratio>maxRatio):
            maxRatio=ratio
            optimalCut=cut_val
    print("The S/sqrt(S+B) ratio after optimal BDT score cut @ \"BDTscore={:.3f}\" = {:.2f}".format(optimalCut,maxRatio))

    # plotting BDT score distribution and the S/B as a fcn of BDT score cut
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))
    ax1.hist(df_upstream['BDTscore'],bins=100,histtype='step')
    ax1.hist(df_downstream['BDTscore'],bins=100,histtype='step')
    ax1.set_xlabel('BDTscore')
    ax1.legend(['upstream decay (<185m)', 'downstream decay (>185m)'])

    ax2.plot(np.linspace(0,1,int(1/step)+1)[:last_valid_idx], ratio_list[:last_valid_idx],'g')
    ax2.set_ylabel('S/sqrt(S+B)')
    ax2.set_xlabel('BDTscore')
    ax2.set_yscale('log')
    xmin=ax2.get_xlim()[0]
    xmax=ax2.get_xlim()[1]
    #Plot horizontal line showing the S/sqrt(S+B) ratio for cut based method
    plt.hlines(s_over_sqrtsb, xmin, xmax, 'r', '--')
    plt.hlines(maxRatio, xmin, xmax, 'r', '--')

    plt.show()

    return optimalCut,df_1pi0region




def test_models(model_path,df_1pi0region,X,s_over_sqrtsb):

    clf = joblib.load(filename=model_path)
    y_score = clf.predict_proba(X)

    df_1pi0region_1=df_1pi0region.copy()
    # Add the BDT score directly as a new column
    df_1pi0region_1["BDTscore"] = y_score[:, 1]

    # Update upstream and downstream selections to include the new column
    df_upstream = df_1pi0region_1[df_1pi0region_1['up_vs_downstream'] == "upstream"]
    df_downstream = df_1pi0region_1[df_1pi0region_1['up_vs_downstream'] == "downstream"]

    BDTscore_cut,df_1pi0region_1= optimal_cut(df_1pi0region,df_upstream,df_downstream,s_over_sqrtsb)
    df_1pi0region_selected=df_1pi0region_1.loc[(df_1pi0region_1['BDTscore']>BDTscore_cut)]
    df_upstream_selected=df_1pi0region_selected.loc[df_1pi0region_selected['up_vs_downstream']=="upstream"]
    df_downstream_selected=df_1pi0region_selected.loc[df_1pi0region_selected['up_vs_downstream']=="downstream"]
        
    ax=df_1pi0region_selected['PiChDecayZvertex'].plot.hist(bins=100,histtype='step', density=True)
    ax.set_xlabel("z position of pi+ decay vertex [mm]")
    ymin=ax.get_ylim()[0]
    ymax=ax.get_ylim()[1]
    plt.vlines(STRAW1Z, ymin, ymax, 'r', '--')
    plt.vlines(STRAW2Z, ymin, ymax, 'r', '--')
    plt.vlines(STRAW3Z, ymin, ymax, 'r', '--')
    plt.vlines(STRAW4Z, ymin, ymax, 'r', '--')
    plt.vlines(MNP33Z, ymin, ymax, 'm', '--')
    plt.xlim(100000, 275000)
    plt.show();

    print("The S/sqrt(S+B) ratio after optimal BDT score cut @ \"BDTscore={:.3f}\" = {:.2f}".format(BDTscore_cut,len(df_upstream_selected)/np.sqrt(len(df_upstream_selected)+len(df_downstream_selected))))
    print("    Efficiency of upstream decay events = {:.2f}%".format(100.*len(df_upstream_selected)/len(df_upstream)))
    print("    Efficiency of downstream decay events = {:.2f}%".format(100.*len(df_downstream_selected)/len(df_downstream)))

    return


def convert_model(input_mode):

    # Automatically create Library/bin inside venv to avoid Treelite errors
    venv_path = None
    if venv_path:
        bin_path = os.path.join(venv_path, 'Library', 'bin')
        os.makedirs(bin_path, exist_ok=True)

    # Load the pipeline
    with open(f"models/ROC_up_vs_downstream_bdt_{input_mode}.model", "rb") as f:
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