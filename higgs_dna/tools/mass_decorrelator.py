import os
import sys
import awkward as ak
import pandas
import numpy as np
import higgs_dna.tools.decorrelator as decorr
from functools import partial
from higgs_dna.utils.misc_utils import per_chunk

_SIGMA_M = {"nominal": "sigma_m_over_m", "smeared": "sigma_m_over_m_Smeared", "corr": "sigma_m_over_m_corr",
            "corr_smeared": "sigma_m_over_m_Smeared_corr"}


def decorrelate_mass_resolution(events: ak.Array, type: str, year, IsSAS_ET_Dependent=False):
    # pandas and the numba kernel need values, so the decorrelation runs per partition
    columns = [_SIGMA_M[type], "mass", "weight"] if type in _SIGMA_M else []
    decorrelate = partial(_decorrelate_mass_resolution, type=type, year=year, IsSAS_ET_Dependent=IsSAS_ET_Dependent)
    # doDecorr returns its float64 dataframe column; declared, so no record-time call compiles the numba kernel
    return per_chunk(decorrelate, events[columns], output_type="float64")


def _decorrelate_mass_resolution(events: ak.Array, type: str, year, IsSAS_ET_Dependent=False):
    # type = "nominal","smeared","corr","corr_smeared"

    # reading the CDFs files
    var, dVar, ref = "sigma_m_over_m", "mass", 125.0  # Varable to be decorrelated, decorrelated w.r.t and the reference bin
    dummyDf = pandas.DataFrame({'{}'.format(var): [0], '{}'.format(dVar): [0]})
    decl = decorr.decorrelator(dummyDf, var, dVar, np.linspace(100., 180., 161))

    # setting up the decorrelator
    df = pandas.DataFrame()

    if year == "2025":
        year = "2024"
        print("Using the 2024 CDFs for 2025")

    if type == "nominal":
        if year == "2022postEE":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2022postEE/nominal_sigma_m_postEE_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2022preEE":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2022preEE/nominal_sigma_m_preEE_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2023postBPix":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2023postBPix/nominal_sigma_m_postBPix_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2023preBPix":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2023preBPix/nominal_sigma_m_preBPix_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2024":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2024/sigma_m_nominal_2024_CDFs.pkl.gz')
        else:
            print("Specify a valid era: 2022postEE, 2022preEE, 2023postBPix, 2023preBPix, 2024")
            sys.exit(1)
        df["sigma_m_over_m"] = events.sigma_m_over_m.to_numpy(allow_missing=False)

    elif type == "smeared":
        if year == "2022postEE":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2022postEE/sigma_m_smeared_postEE_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2022preEE":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2022preEE/sigma_m_smeared_preEE_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2023postBPix":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2023postBPix/sigma_m_smeared_postBPix_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2023preBPix":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2023preBPix/sigma_m_smeared_preBPix_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2024":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2024/sigma_m_smeared_2024_CDFs.pkl.gz')
        else:
            print("Specify a valid era: 2022postEE, 2022preEE, 2023postBPix, 2023preBPix, 2024")
            sys.exit(1)
        df["sigma_m_over_m"] = events.sigma_m_over_m_Smeared.to_numpy(allow_missing=False)

    elif type == "corr":
        if year == "2022postEE":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2022postEE/sigma_m_corr_postEE_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2022preEE":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2022preEE/sigma_m_corr_preEE_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2023postBPix":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2023postBPix/sigma_m_corr_postBPix_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2023preBPix":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2023preBPix/sigma_m_corr_preBPix_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2024":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2024/sigma_m_nominal_corr_2024_CDFs.pkl.gz')
        else:
            print("Specify a valid era: 2022postEE, 2022preEE, 2023postBPix, 2023preBPix, 2024")
            sys.exit(1)
        df["sigma_m_over_m"] = events.sigma_m_over_m_corr.to_numpy(allow_missing=False)

    elif type == "corr_smeared":
        if not IsSAS_ET_Dependent:
            print(
                "Currently, we do not support the decorrelation for the corr_smeared for 2022 and 2023 "
                "if you use the non-SAS ET dependent corrections. Exiting..."
            )

            sys.exit(1)
        if year == "2022postEE":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2022postEE/sigma_m_smeared_corr_postEE_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2022preEE":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2022preEE/sigma_m_smeared_corr_preEE_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2023postBPix":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2023postBPix/sigma_m_smeared_corr_postBPix_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2023preBPix":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2023preBPix/sigma_m_smeared_corr_preBPix_CDFs_Zmmg_SaS.pkl.gz')
        elif year == "2024":
            decl.loadCdfs(os.path.dirname(__file__) + '/decorrelation_CDFs/2024/sigma_m_smeared_corr_2024_CDFs.pkl.gz')
        else:
            print("Specify a valid era: 2022postEE, 2022preEE, 2023postBPix, 2023preBPix, 2024")
            sys.exit(1)
        df["sigma_m_over_m"] = events.sigma_m_over_m_Smeared_corr.to_numpy(allow_missing=False)

    else:
        print("Specify a valid type: nominal,smeared,corr,corr_smeared")
        sys.exit(1)

    # Reading directly the smeared sigma_m_over_m
    df["mass"] = events.mass.to_numpy(allow_missing=False)
    df["weight"] = events.weight.to_numpy(allow_missing=False)

    decl.df = df.loc[:, [var, dVar]]
    decl.df.reset_index(inplace=True)

    return ak.Array(decl.doDecorr(ref))
