#!/usr/bin/env python
import argparse
import os
from higgs_dna.utils.logger_utils import setup_logger
import requests
import urllib.request
import pathlib
import shutil
import subprocess
import importlib.resources as resources

resource_dir = resources.files("higgs_dna")


# ---------------------- A few helping functions  ----------------------


def unzip_gz_with_gunzip(logger, input_path, output_path=None):
    try:
        # Check if gunzip is available in the system
        subprocess.check_call(
            ["gunzip", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

        if os.path.isdir(input_path):
            # If input_path is a directory, process all .gz files in the directory
            for root, _, files in os.walk(input_path):
                for file in files:
                    if file.endswith(".gz"):
                        input_file = os.path.join(root, file)
                        output_file = os.path.join(root, file[:-3])  # Remove .gz extension
                        with open(output_file, "wb") as output:
                            with open(input_file, "rb") as input_gz:
                                subprocess.check_call(["gunzip", "-c"], stdin=input_gz, stdout=output)
                        logger.info(f"File '{input_file}' successfully unzipped to '{output_file}'.")
                        # Remove the gz file after extraction
                        os.remove(input_file)
                        logger.info(f"File '{input_file}' deleted.")
        else:
            # If input_path is a file, process the single file
            if output_path is None:
                output_path = input_path[:-3]  # Remove .gz extension
            with open(output_path, "wb") as output:
                with open(input_path, "rb") as input_gz:
                    subprocess.check_call(["gunzip", "-c"], stdin=input_gz, stdout=output)
            logger.info(f"File '{input_path}' successfully unzipped to '{output_path}'.")
            # Remove the gz file after extraction
            os.remove(input_path)
            logger.info(f"File '{input_path}' deleted.")
    except subprocess.CalledProcessError as e:
        logger.error(f"Error: {e}")
    else:
        pass


def copy_xrdcp(logger, target_name, ikey, from_path, to_path):
    fs = "root://eoscms.cern.ch/"
    try:
        # Check the file exists
        res = subprocess.run(
            ["xrdfs", fs, "stat", from_path], text=True, capture_output=True
        )
        if res.returncode != 0:
            logger.error(res)
            raise Exception(f"Could not stat {from_path}, {res.stderr}")
        is_dir = "IsDir" in res.stdout

        # copy
        if is_dir:
            # Create the base directory as we stripped the last part
            p = pathlib.Path(to_path)
            p.mkdir(parents=True, exist_ok=True)

            # Copy everything
            res = subprocess.run(["xrdcp", "-r", "-f", "-s", fs + from_path, to_path])

            # Emulate the copytree function for remote directories,
            # but only flatten the directory we just xrdcp’d in.
            src_basename = os.path.basename(from_path.rstrip("/"))
            items = os.listdir(to_path)
            top_dirs = [
                os.path.join(to_path, item)
                for item in items
                if item == src_basename and os.path.isdir(os.path.join(to_path, item))
            ]
            if len(top_dirs) == 0:
                logger.debug(f"No top directories found in {to_path}")
            else:
                # Move all the files from the top directories to the base directory
                for top_dir in top_dirs:
                    for item in os.listdir(top_dir):
                        src_path = os.path.join(top_dir, item)
                        dest_path = os.path.join(to_path, item)
                        # Check if destination exists and remove it if it does
                        if os.path.exists(dest_path):
                            if os.path.isdir(dest_path):
                                shutil.rmtree(dest_path)
                            else:
                                os.remove(dest_path)
                        shutil.move(src_path, dest_path)
                    os.rmdir(top_dir)
        else:
            res = subprocess.run(["xrdcp", "-f", "-s", fs + from_path, to_path])
        if res.returncode != 0:
            logger.error(res)
            raise Exception(f"Could not copy {from_path} to {to_path}, {res.stderr}")
        logger.info(
            "[ {} ] {}: xrdcp from {} to {}".format(
                target_name,
                ikey,
                from_path,
                to_path,
            )
        )
    except Exception as e:
        logger.error(
            "[ {} ] {}: Can't xrdcp from {}: {}".format(target_name, ikey, from_path, e)
        )


def fetch_file(target_name, logger, from_to_dict, use_xrdcp=False, type="url"):
    for ikey in from_to_dict.keys():
        # Wrap the source and destination into lists if needed.
        src = from_to_dict[ikey]["from"]
        dest = from_to_dict[ikey]["to"]
        srcs = src if isinstance(src, list) else [src]
        dests = dest if isinstance(dest, list) else [dest]

        if len(srcs) != len(dests):
            logger.error(
                f"[ {target_name} ] {ikey}: Mismatch in number of sources and destinations."
            )
            continue

        if type == "url":
            # For each pair of source URL and destination file.
            for s, d in zip(srcs, dests):
                try:
                    with urllib.request.urlopen(s) as f:
                        json_object = f.read().decode("utf-8")
                except Exception:
                    logger.warning(
                        "INFO: urllib did not work, falling back to requests to fetch file from URL..."
                    )
                    pass
                try:
                    response = requests.get(s, verify=True)
                    response.raise_for_status()  # Raise an exception for HTTP errors
                    json_object = response.text
                    # Create the destination directory
                    p = pathlib.Path(d).parent
                    p.mkdir(parents=True, exist_ok=True)
                    with open(d, "w") as f:
                        f.write(json_object)
                    logger.info(
                        f"[ {target_name} ] {ikey}: Download from {s} to {d}"
                    )
                except Exception as ex:
                    logger.error(
                        f"[ {target_name} ] {ikey}: Can't download from {s}: {ex}"
                    )
        elif type == "copy":
            for s, d in zip(srcs, dests):
                try:
                    # Check that the type of the file system is specified
                    assert from_to_dict[ikey].get("type") is not None, "Type of file system must be specified"
                    # Create the destination directory
                    p = pathlib.Path(d).parent
                    p.mkdir(parents=True, exist_ok=True)
                    # Proceed with copy
                    if from_to_dict[ikey]["type"] == "eos" and use_xrdcp:
                        copy_xrdcp(logger, target_name, ikey, s, d)
                    else:
                        if os.path.isdir(s):
                            shutil.copytree(s, d, dirs_exist_ok=True)
                        else:
                            shutil.copy(s, d)
                    logger.info(
                        f"[ {target_name} ] {ikey}: Copy from {s} to {d}"
                    )
                except Exception as ex:
                    logger.error(
                        f"[ {target_name} ] {ikey}: Can't copy from {s}: {ex}"
                    )


def get_jec_files(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/systematics/data/")

    from_to_dict = {
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JECDatabase/textFiles/Summer19UL17_V5_MC",
            "to": f"{to_prefix}/Summer19UL17_MC/JEC/",
            "type": "eos",
        },
        "2022postEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JECDatabase/textFiles/Winter22Run3_V2_MC",
            "to": f"{to_prefix}/Winter22Run3_MC/JEC/",
            "type": "eos",
        },
    }
    fetch_file("JEC", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")
    os.system(f"rename .txt .junc.txt {to_prefix}/*/JEC/*Uncertainty*.txt")


def get_jer_files(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/systematics/data/")

    from_to_dict = {
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JRDatabase/textFiles/Summer19UL17_JRV2_MC",
            "to": f"{to_prefix}/Summer19UL17_MC/JER/",
            "type": "eos",
        },
        "2022postEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JRDatabase/textFiles/JR_Winter22Run3_V1_MC",
            "to": f"{to_prefix}/Winter22Run3_MC/JER/",
            "type": "eos",
        },
    }
    fetch_file("JER", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")
    os.system(
        f"rename PtResolution_AK4PFchs.txt PtResolution_AK4PFchs.jr.txt {to_prefix}/*/JER/*PtResolution_AK4PFchs.txt"
    )
    os.system(
        f"rename PtResolution_AK4PFPuppi.txt PtResolution_AK4PFPuppi.jr.txt {to_prefix}/*/JER/*PtResolution_AK4PFPuppi.txt"
    )
    os.system(
        f"rename SF_AK4PFchs.txt SF_AK4PFchs.jersf.txt {to_prefix}/*/JER/*SF_AK4PFchs.txt"
    )
    os.system(
        f"rename SF_AK4PFPuppi.txt SF_AK4PFPuppi.jersf.txt {to_prefix}/*/JER/*SF_AK4PFPuppi.txt"
    )


def get_minnlops_lightquarks_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/systematics/JSONs")

    from_to_dict = {
        "minnlops_lightquarks": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/theory/minnlops_lightquarks.json",
            "to": f"{to_prefix}/minnlops_lightquarks.json",
            "type": "eos",
        },
    }
    fetch_file("MiNNLOPS_lightquarks", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_minlo_nnlops_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/systematics/JSONs")

    from_to_dict = {
        "minlo_nnlops": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/theory/minlo_nnlops_13p6TeV.json.gz",
            "to": f"{to_prefix}/minlo_nnlops_13p6TeV.json.gz",
            "type": "eos",
        },
    }
    fetch_file("MiNLO_NNLOPS", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_material_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/Material"
        )

    from_to_dict = {
        "2016": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2016/Material_2016.json",
            "to": f"{to_prefix}/2016/Material_2016.json",
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2017/Material_2017.json",
            "to": f"{to_prefix}/2017/Material_2017.json",
            "type": "eos",
        },
        "2018": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2018/Material_2018.json",
            "to": f"{to_prefix}/2018/Material_2018.json",
            "type": "eos",
        },
    }
    fetch_file("Material", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_fnuf_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/systematics/JSONs/FNUF")

    from_to_dict = {
        "2016": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2016/FNUF_2016.json",
            "to": f"{to_prefix}/2016/FNUF_2016.json",
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2017/FNUF_2017.json",
            "to": f"{to_prefix}/2017/FNUF_2017.json",
            "type": "eos",
        },
        "2018": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2018/FNUF_2018.json",
            "to": f"{to_prefix}/2018/FNUF_2018.json",
            "type": "eos",
        },
        "2022": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/earlyRun3Hgg/JSONs/FNUF_2022.json",
            "to": f"{to_prefix}/2022/FNUF_2022.json",
            "type": "eos",
        },
    }
    fetch_file("FNUF", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_shower_shape_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/ShowerShape"
        )

    from_to_dict = {
        "2016": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2016/ShowerShape_2016.json",
            "to": f"{to_prefix}/2016/ShowerShape_2016.json",
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2017/ShowerShape_2017.json",
            "to": f"{to_prefix}/2017/ShowerShape_2017.json",
            "type": "eos",
        },
        "2018": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2018/ShowerShape_2018.json",
            "to": f"{to_prefix}/2018/ShowerShape_2018.json",
            "type": "eos",
        },
    }
    fetch_file("ShowerShape", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_photonid_mva_shape_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/PhotonIDMVAShape"
        )

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/ingredients"

    from_to_dict = {
        "2022preEE": {
            "from": os.path.join(path_to_ingredients, "2022", "PhotonIDMVAShape", "PhotonIDMVAShape_2223.json.gz"),
            "to": f"{to_prefix}/2022preEE/PhotonIDMVAShape.json.gz",
            "type": "eos",
        },
        "2022postEE": {
            "from": os.path.join(path_to_ingredients, "2022", "PhotonIDMVAShape", "PhotonIDMVAShape_2223.json.gz"),
            "to": f"{to_prefix}/2022postEE/PhotonIDMVAShape.json.gz",
            "type": "eos",
        },
        "2023preBPix": {
            "from": os.path.join(path_to_ingredients, "2023", "PhotonIDMVAShape", "PhotonIDMVAShape_2223.json.gz"),
            "to": f"{to_prefix}/2023preBPix/PhotonIDMVAShape.json.gz",
            "type": "eos",
        },
        "2023postBPix": {
            "from": os.path.join(path_to_ingredients, "2023", "PhotonIDMVAShape", "PhotonIDMVAShape_2223.json.gz"),
            "to": f"{to_prefix}/2023postBPix/PhotonIDMVAShape.json.gz",
            "type": "eos",
        },
        "2024": {
            "from": os.path.join(path_to_ingredients, "2024", "PhotonIDMVAShape", "PhotonIDMVAShape_24.json.gz"),
            "to": f"{to_prefix}/2024/PhotonIDMVAShape.json.gz",
            "type": "eos",
        },
        "2025": {
            "from": os.path.join(path_to_ingredients, "2025", "PhotonIDMVAShape", "PhotonIDMVAShape_25.json.gz"),
            "to": f"{to_prefix}/2025/PhotonIDMVAShape.json.gz",
            "type": "eos",
        },
    }
    fetch_file("PhotonIDMVAShape", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_loose_phoID_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/LoosePhoIDSF"
        )

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/ingredients"
    loose_phoID_subfolder_name = "loose_phoID_SF"

    from_to_dict = {
        "2016": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2016/LooseMvaSF_2016.json",
            "to": f"{to_prefix}/2016/LoosePhoIDSF_2016.json",
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2017/LooseMvaSF_2017.json",
            "to": f"{to_prefix}/2017/LoosePhoIDSF_2017.json",
            "type": "eos",
        },
        "2018": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2018/LooseMvaSF_2018.json",
            "to": f"{to_prefix}/2018/LoosePhoIDSF_2018.json",
            "type": "eos",
        },
        "2022preEE": {
            "from": os.path.join(path_to_ingredients, "2022", loose_phoID_subfolder_name, "2022PreEE_IDMVA0p7_SF.json"),
            "to": f"{to_prefix}/2022preEE/LoosePhoIDSF_2022preEE.json",
            "type": "eos",
        },
        "2022postEE": {
            "from": os.path.join(path_to_ingredients, "2022", loose_phoID_subfolder_name, "2022PostEE_IDMVA0p7_SF.json"),
            "to": f"{to_prefix}/2022postEE/LoosePhoIDSF_2022postEE.json",
            "type": "eos",
        },
        "2023preBPix": {
            "from": os.path.join(path_to_ingredients, "2023", loose_phoID_subfolder_name, "2023PreBPiX_IDMVA0p7_SF.json"),
            "to": f"{to_prefix}/2023preBPix/LoosePhoIDSF_2023preBPix.json",
            "type": "eos",
        },
        "2023postBPix": {
            "from": os.path.join(path_to_ingredients, "2023", loose_phoID_subfolder_name, "2023PostBPiX_IDMVA0p7_SF.json"),
            "to": f"{to_prefix}/2023postBPix/LoosePhoIDSF_2023postBPix.json",
            "type": "eos",
        },
        "2024": {
            "from": os.path.join(path_to_ingredients, "2024", loose_phoID_subfolder_name, "2024_phoid0p7_SF.json"),
            "to": f"{to_prefix}/2024/LoosePhoIDSF_2024.json",
            "type": "eos",
        },
        "2025": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/lgazi/IDMVA_SF/2025/loose_phoID0p7_SF/2025_phoid0p7_SF.json",
            "to": f"{to_prefix}/2025/LoosePhoIDSF_2025.json",
	    "type": "eos",
	},


    }
    fetch_file("LooseMva", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_trigger_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/TriggerSF"
        )

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/ingredients"
    trigger_subfolder_name = "dipho_trigger_effs"

    from_to_dict = {
        "2016_lead": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2016/TriggerSF_lead_2016.json",
            "to": f"{to_prefix}/2016/TriggerSF_lead_2016.json",
            "type": "eos",
        },
        "2016_sublead": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2016/TriggerSF_sublead_2016.json",
            "to": f"{to_prefix}/2016/TriggerSF_sublead_2016.json",
            "type": "eos",
        },
        "2017_lead": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2017/TriggerSF_lead_2017.json",
            "to": f"{to_prefix}/2017/TriggerSF_lead_2017.json",
            "type": "eos",
        },
        "2017_sublead": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2017/TriggerSF_sublead_2017.json",
            "to": f"{to_prefix}/2017/TriggerSF_sublead_2017.json",
            "type": "eos",
        },
        "2018_lead": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2018/TriggerSF_lead_2018.json",
            "to": f"{to_prefix}/2018/TriggerSF_lead_2018.json",
            "type": "eos",
        },
        "2018_sublead": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2018/TriggerSF_sublead_2018.json",
            "to": f"{to_prefix}/2018/TriggerSF_sublead_2018.json",
            "type": "eos",
        },
        "2022preEE_lead": {
            "from": os.path.join(path_to_ingredients, "2022", trigger_subfolder_name, "TriggerSF_lead_2022_preEE.json"),
            "to": f"{to_prefix}/2022preEE/TriggerSF_lead_2022preEE.json",
            "type": "eos",
        },
        "2022preEE_sublead": {
            "from": os.path.join(path_to_ingredients, "2022", trigger_subfolder_name, "TriggerSF_sublead_2022_preEE.json"),
            "to": f"{to_prefix}/2022preEE/TriggerSF_sublead_2022preEE.json",
            "type": "eos",
        },
        "2022postEE_lead": {
            "from": os.path.join(path_to_ingredients, "2022", trigger_subfolder_name, "TriggerSF_lead_2022_postEE.json"),
            "to": f"{to_prefix}/2022postEE/TriggerSF_lead_2022postEE.json",
            "type": "eos",
        },
        "2022postEE_sublead": {
            "from": os.path.join(path_to_ingredients, "2022", trigger_subfolder_name, "TriggerSF_sublead_2022_postEE.json"),
            "to": f"{to_prefix}/2022postEE/TriggerSF_sublead_2022postEE.json",
            "type": "eos",
        },
        "2023preBPix_lead": {
            "from": os.path.join(path_to_ingredients, "2023", trigger_subfolder_name, "TriggerSF_lead_2023preBPix.json"),
            "to": f"{to_prefix}/2023preBPix/TriggerSF_lead_2023preBPix.json",
            "type": "eos",
        },
        "2023preBPix_sublead": {
            "from": os.path.join(path_to_ingredients, "2023", trigger_subfolder_name, "TriggerSF_sublead_2023preBPix.json"),
            "to": f"{to_prefix}/2023preBPix/TriggerSF_sublead_2023preBPix.json",
            "type": "eos",
        },
        "2023postBPix_lead": {
            "from": os.path.join(path_to_ingredients, "2023", trigger_subfolder_name, "TriggerSF_lead_2023BPix.json"),
            "to": f"{to_prefix}/2023postBPix/TriggerSF_lead_2023postBPix.json",
            "type": "eos",
        },
        "2023postBPix_sublead": {
            "from": os.path.join(path_to_ingredients, "2023", trigger_subfolder_name, "TriggerSF_sublead_2023BPix.json"),
            "to": f"{to_prefix}/2023postBPix/TriggerSF_sublead_2023postBPix.json",
            "type": "eos",
        },
        "2024_lead": {
            "from": os.path.join(path_to_ingredients, "2024", trigger_subfolder_name, "TriggerSF_lead_2024.json"),
            "to": f"{to_prefix}/2024/TriggerSF_lead_2024.json",
            "type": "eos",
        },
        "2024_sublead": {
            "from": os.path.join(path_to_ingredients, "2024", trigger_subfolder_name, "TriggerSF_sublead_2024.json"),
            "to": f"{to_prefix}/2024/TriggerSF_sublead_2024.json",
            "type": "eos",
        },
        "2025_lead": {
            "from": os.path.join(path_to_ingredients, "2025", trigger_subfolder_name, "TriggerSF_lead_2025.json"),
            "to": f"{to_prefix}/2025/TriggerSF_lead_2025.json",
            "type": "eos",
        },
        "2025_sublead": {
            "from": os.path.join(path_to_ingredients, "2025", trigger_subfolder_name, "TriggerSF_sublead_2025.json"),
            "to": f"{to_prefix}/2025/TriggerSF_sublead_2025.json",
            "type": "eos",
        },
    }
    fetch_file("TriggerSF", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_presel_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/Preselection"
        )
    # Old ones with puely restricted probe and non-conservative uncertainties: "/eos/cms/store/group/phys_higgs/cmshgg/earlyRun3Hgg/SFs/preselection/restrictedProbe"
    # Old ones with restricted probe and conservative uncertainties: /eos/cms/store/group/phys_higgs/cmshgg/earlyRun3Hgg/SFs/preselection/restrictedProbeConservativeUncs

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/ingredients"
    presel_subfolder_name = "presel_SF"

    from_to_dict = {
        "2016": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2016/PreselSF_2016.json",
            "to": f"{to_prefix}/2016/PreselSF_2016.json",
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2017/PreselSF_2017.json",
            "to": f"{to_prefix}/2017/PreselSF_2017.json",
            "type": "eos",
        },
        "2018": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2018/PreselSF_2018.json",
            "to": f"{to_prefix}/2018/PreselSF_2018.json",
            "type": "eos",
        },
        "2022preEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/fmausolf/HiggsDNA_JSONs/HggSFsSuman19Apr2024/Preselection_2022PreEE_Final.json",
            "to": f"{to_prefix}/2022/Preselection_2022PreEE.json",
            "type": "eos",
        },
        "2022postEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/fmausolf/HiggsDNA_JSONs/HggSFsSuman19Apr2024/Preselection_2022PostEE_Final.json",
            "to": f"{to_prefix}/2022/Preselection_2022PostEE.json",
            "type": "eos",
        },
        "2023preBPix": {
            "from": os.path.join(path_to_ingredients, "2023", presel_subfolder_name, "Preselection_2023PreBPiX.json"),
            "to": f"{to_prefix}/2023preBPix/Preselection_2023PreBPix.json",
            "type": "eos",
        },
        "2023postBPix": {
            "from": os.path.join(path_to_ingredients, "2023", presel_subfolder_name, "Preselection_2023PostBPiX.json"),
            "to": f"{to_prefix}/2023postBPix/Preselection_2023PostBPiX.json",
            "type": "eos",
        },
        "2024": {
            "from": os.path.join(path_to_ingredients, "2024", presel_subfolder_name, "2024_preselection_SF.json"),
            "to": f"{to_prefix}/2024/Preselection_2024.json",
            "type": "eos",
        },
        "2025": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/lgazi/Preselection_SF/2025/2025_Preselection_SF.json",
	    "to": f"{to_prefix}/2025/Preselection_2025.json",
            "type": "eos",
        },

    }

    fetch_file("PreselSF", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_eveto_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/ElectronVetoSF"
        )

    from_to_dict = {
        "2016": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2016/eVetoSF_2016.json",
            "to": f"{to_prefix}/2016/eVetoSF_2016.json",
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2017/eVetoSF_2017.json",
            "to": f"{to_prefix}/2017/eVetoSF_2017.json",
            "type": "eos",
        },
        "2018": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/tbevilac/JSONs/2018/eVetoSF_2018.json",
            "to": f"{to_prefix}/2018/eVetoSF_2018.json",
            "type": "eos",
        },
        "2022preEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs/preEE_CSEV_SFcorrections.json",
            "to": f"{to_prefix}/2022/preEE_CSEV_SFcorrections.json",
            "type": "eos",
        },
        "2022postEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs/postEE_CSEV_SFcorrections.json",
            "to": f"{to_prefix}/2022/postEE_CSEV_SFcorrections.json",
            "type": "eos",
        },
        "2023preBPix": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs/preBPix_CSEV_SFcorrections.json",
            "to": f"{to_prefix}/2023/preBPix_CSEV_SFcorrections.json",
            "type": "eos",
        },
        "2023postBPix": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs/postBPix_CSEV_SFcorrections.json",
            "to": f"{to_prefix}/2023/postBPix_CSEV_SFcorrections.json",
            "type": "eos",
        },
        "2024": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs/2024_CSEV_SFcorrections.json",
            "to": f"{to_prefix}/2024/CSEV_SFcorrections.json",
            "type": "eos",
        },
        "2025": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs/2025_CSEV_SFcorrections.json",
            "to": f"{to_prefix}/2025/CSEV_SFcorrections.json",
            "type": "eos",
        },
    }
    fetch_file("eVetoSF", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_btag_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/systematics/JSONs/bTagSF/")

    from_to_dict = {
        # Run 2 UL (NanoAODv9 and NanoAODv15)
        "2016preVFP": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2016preVFP-UL-NanoAODv9/2025-08-19/btagging.json.gz",
            "to": f"{to_prefix}/2016preVFP_UL/btagging.json.gz",
            "type": "cvmfs",
        },
        "2016preVFP_v15": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2016preVFP-UL-NanoAODv15/2026-06-18/btagging.json.gz",
            "to": f"{to_prefix}/2016preVFP_UL/btagging_v15.json.gz",
            "type": "eos",
        },
        "2016postVFP": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2016postVFP-UL-NanoAODv9/2025-08-19/btagging.json.gz",
            "to": f"{to_prefix}/2016postVFP_UL/btagging.json.gz",
            "type": "cvmfs",
        },
        "2016postVFP_v15": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2016postVFP-UL-NanoAODv15/2026-06-18/btagging.json.gz",
            "to": f"{to_prefix}/2016postVFP_UL/btagging_v15.json.gz",
            "type": "eos",
        },
        "2017": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2017-UL-NanoAODv9/2025-08-19/btagging.json.gz",
            "to": f"{to_prefix}/2017_UL/btagging.json.gz",
            "type": "cvmfs",
        },
        "2017_v15": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2017-UL-NanoAODv15/2026-06-18/btagging.json.gz",
            "to": f"{to_prefix}/2017_UL/btagging_v15.json.gz",
            "type": "eos",
        },
        "2018": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2018-UL-NanoAODv9/2025-08-19/btagging.json.gz",
            "to": f"{to_prefix}/2018_UL/btagging.json.gz",
            "type": "cvmfs",
        },
        "2018_v15": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2018-UL-NanoAODv15/2026-06-18/btagging.json.gz",
            "to": f"{to_prefix}/2018_UL/btagging_v15.json.gz",
            "type": "eos",
        },

        # Run 3 (NanoAODv12)
        "2022preEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-22CDSep23-Summer22-NanoAODv12/2025-08-20/btagging.json.gz",
            "to": f"{to_prefix}/2022_Summer22/btagging.json.gz",
            "type": "cvmfs",
        },
        "2022postEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-22EFGSep23-Summer22EE-NanoAODv12/2025-08-20/btagging.json.gz",
            "to": f"{to_prefix}/2022_Summer22EE/btagging.json.gz",
            "type": "cvmfs",
        },
        "2023preBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-23CSep23-Summer23-NanoAODv12/2025-08-20/btagging.json.gz",
            "to": f"{to_prefix}/2023_Summer23/btagging.json.gz",
            "type": "cvmfs",
        },
        "2023postBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-23DSep23-Summer23BPix-NanoAODv12/2025-08-20/btagging.json.gz",
            "to": f"{to_prefix}/2023_Summer23BPix/btagging.json.gz",
            "type": "cvmfs",
        },
         "2024": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-03-10/btagging.json.gz",
            "to": f"{to_prefix}/2024_Summer24/btagging.json.gz",
            "type": "cvmfs",
        },
        "2025": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-25Prompt-Summer24-NanoAODv15/2026-05-27/btagging.json.gz",
            "to": f"{to_prefix}/2025_Summer24/btagging.json.gz",
            "type": "cvmfs",
        }
    }
    fetch_file("bTag", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_ctag_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/systematics/JSONs/cTagSF/")

    from_to_dict = {
        # ------------------
        # Run 2 UL (NanoAODv9)
        # ------------------
        "2016preVFP": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2016preVFP-UL-NanoAODv9/2025-08-19/ctagging.json.gz",
            "to": f"{to_prefix}/2016/ctagging_2016preVFP.json.gz",
            "type": "cvmfs",
        },
        "2016postVFP": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2016postVFP-UL-NanoAODv9/2025-08-19/ctagging.json.gz",
            "to": f"{to_prefix}/2016/ctagging_2016postVFP.json.gz",
            "type": "cvmfs",
        },
        "2017": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2017-UL-NanoAODv9/2025-08-19/ctagging.json.gz",
            "to": f"{to_prefix}/2017/ctagging_2017.json.gz",
            "type": "cvmfs",
        },
        "2018": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run2-2018-UL-NanoAODv9/2025-08-19/ctagging.json.gz",
            "to": f"{to_prefix}/2018/ctagging_2018.json.gz",
            "type": "cvmfs",
        },

        "2022preEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-22CDSep23-Summer22-NanoAODv12/2025-08-20/ctagging.json.gz",
            "to": f"{to_prefix}/2022_Summer22/ctagging_2022preEE.json.gz",
            "type": "cvmfs",
        },
        "2022postEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-22EFGSep23-Summer22EE-NanoAODv12/2025-08-20/ctagging.json.gz",
            "to": f"{to_prefix}/2022_Summer22EE/ctagging_2022postEE.json.gz",
            "type": "cvmfs",
        },
        "2023preBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-23CSep23-Summer23-NanoAODv12/2025-08-20/ctagging.json.gz",
            "to": f"{to_prefix}/2023_Summer23/ctagging_2023preBPix.json.gz",
            "type": "cvmfs",
        },
        "2023postBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-23DSep23-Summer23BPix-NanoAODv12/2025-08-20/ctagging.json.gz",
            "to": f"{to_prefix}/2023_Summer23BPix/ctagging_2023postBPix.json.gz",
            "type": "cvmfs",
        },
    }

    fetch_file("cTag", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")



def get_2D_HF_tag_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/systematics/JSONs/cTagSF/")

    from_to_dict = {
        "2016preVFP": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2016/2D_HF_Tagging/flavTaggingSF_2016preVFP_UL.json.gz",
            "to": f"{to_prefix}/2016/ctagging_2016preVFP.json.gz",
            "type": "eos",
        },
        "2016postVFP": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2016/2D_HF_Tagging/flavTaggingSF_2016postVFP_UL.json.gz",
            "to": f"{to_prefix}/2016/ctagging_2016postVFP.json.gz",
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2017/2D_HF_Tagging/flavTaggingSF_2017_UL.json.gz",
            "to": f"{to_prefix}/2017/ctagging_2017.json.gz",
            "type": "eos",
        },
        "2018": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2018/2D_HF_Tagging/flavTaggingSF_2018_UL.json.gz",
            "to": f"{to_prefix}/2018/ctagging_2018.json.gz",
            "type": "eos",
        },
        "2022preEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2022/2D_HF_Tagging/flavTaggingSF_2022preEE.json.gz",
            "to": f"{to_prefix}/2022_Summer22/flavTaggingSF_2022preEE.json.gz",
            "type": "eos",
        },
        "2022postEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2022/2D_HF_Tagging/flavTaggingSF_2022postEE.json.gz",
            "to": f"{to_prefix}/2022_Summer22EE/flavTaggingSF_2022postEE.json.gz",
            "type": "eos",
        },
        "2023preBPix": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2023/2D_HF_Tagging/flavTaggingSF_2023preBPix.json.gz",
            "to": f"{to_prefix}/2023_Summer23/flavTaggingSF_2023preBPix.json.gz",
            "type": "eos",
        },
        "2023postBPix": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2023/2D_HF_Tagging/flavTaggingSF_2023postBPix.json.gz",
            "to": f"{to_prefix}/2023_Summer23BPix/flavTaggingSF_2023postBPix.json.gz",
            "type": "eos",
        },
        "2024": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2024/2D_HF_Tagging/flavTaggingSF_2024.json.gz",
            "to": f"{to_prefix}/2024/flavTaggingSF_2024.json.gz",
            "type": "eos",
        }
    }
    fetch_file("2D_HFTag", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_photonid_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/SF_photon_ID"
        )

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/ingredients"
    phoID_subfolder_name = "phoID_SF"

    from_to_dict = {
        "2016preVFP": {
            "from": "/cvmfs/cms.cern.ch/rsync/cms-nanoAOD/jsonpog-integration/POG/EGM/2016preVFP_UL/photon.json.gz",
            "to": f"{to_prefix}/2016/photon_preVFP.json.gz",
            "type": "cvmfs",
        },
        "2016postVFP": {
            "from": "/cvmfs/cms.cern.ch/rsync/cms-nanoAOD/jsonpog-integration/POG/EGM/2016postVFP_UL/photon.json.gz",
            "to": f"{to_prefix}/2016/photon_postVFP.json.gz",
            "type": "cvmfs",
        },
        "2017": {
            "from": "/cvmfs/cms.cern.ch/rsync/cms-nanoAOD/jsonpog-integration/POG/EGM/2017_UL/photon.json.gz",
            "to": f"{to_prefix}/2017/photon.json.gz",
            "type": "cvmfs",
        },
        "2018": {
            "from": "/cvmfs/cms.cern.ch/rsync/cms-nanoAOD/jsonpog-integration/POG/EGM/2018_UL/photon.json.gz",
            "to": f"{to_prefix}/2018/photon.json.gz",
            "type": "cvmfs",
        },
        "2022preEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/fmausolf/HiggsDNA_JSONs/HggSFsSuman19Apr2024/PhotonIDMVA_2022PreEE_Final.json",
            "to": f"{to_prefix}/2022/PhotonIDMVA_2022PreEE.json",
            "type": "eos",
        },
        "2022postEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/fmausolf/HiggsDNA_JSONs/HggSFsSuman19Apr2024/PhotonIDMVA_2022PostEE_Final.json",
            "to": f"{to_prefix}/2022/PhotonIDMVA_2022PostEE.json",
            "type": "eos",
        },
        "2023preBPix": {
            "from": os.path.join(path_to_ingredients, "2023", phoID_subfolder_name, "IDMVA0p19_2023PreBPiX.json"),
            "to": f"{to_prefix}/2023preBPix/IDMVA0p19_2023PreBPiX.json",
            "type": "eos",
        },
        "2023postBPix": {
            "from": os.path.join(path_to_ingredients, "2023", phoID_subfolder_name, "IDMVA0p19_2023PostBPiX.json"),
            "to": f"{to_prefix}/2023postBPix/IDMVA0p19_2023PostBPiX.json",
            "type": "eos",
        },
        "2024": {
            "from": os.path.join(path_to_ingredients, "2024", phoID_subfolder_name, "2024_phoid0p24_SF.json"),
            "to": f"{to_prefix}/2024/2024_phoid0p24_SF.json",
            "type": "eos",
        }
    }
    fetch_file("PhotonID", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_scale_and_smearing(logger, target_dir, use_xrdcp=False):
    # see https://twiki.cern.ch/twiki/bin/viewauth/CMS/EgammSFandSSRun3#Scale_And_Smearings_Correctionli for Run 3
    # see https://cms-talk.web.cern.ch/t/pnoton-energy-corrections-in-nanoaod-v11/34327/2 for Run 2, jsons are from https://github.com/cms-egamma/ScaleFactorsJSON/tree/master
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/scaleAndSmearing/EGM/"
        )
    cvmfs_base_path = "/cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/"
    repo_dict = {
        "2016preVFP": "Run2-2016preVFP-UL-NanoAODv15",
        "2016postVFP": "Run2-2016postVFP-UL-NanoAODv15",
        "2017": "Run2-2017-UL-NanoAODv15",
        "2018": "Run2-2018-UL-NanoAODv15",
        "2022preEE": "Run3-22CDSep23-Summer22-NanoAODv12",
        "2022postEE": "Run3-22EFGSep23-Summer22EE-NanoAODv12",
        "2023preBPix": "Run3-23CSep23-Summer23-NanoAODv12",
        "2023postBPix": "Run3-23DSep23-Summer23BPix-NanoAODv12",
        "2024": "Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15",
        "2025": "Run3-25Prompt-Summer24-NanoAODv15",
    }
    # Dated tags instead of "latest" so that a pull is reproducible.
    # These are the most recent tags at the time of writing; bump them deliberately.
    tag_dict = {
        "2016preVFP": "2025-12-05",
        "2016postVFP": "2025-12-05",
        "2017": "2025-12-05",
        "2018": "2025-12-05",
        "2022preEE": "2025-12-15",
        "2022postEE": "2025-12-15",
        "2023preBPix": "2025-12-15",
        "2023postBPix": "2025-12-15",
        "2024": "2025-12-15",
        "2025": "2026-06-26",
    }

    from_to_dict = {
        year+obj: {
            "from": f"{cvmfs_base_path}{repo_dict[year]}/{tag_dict[year]}/{obj}SS_EtDependent.json.gz",
            "to": f"{to_prefix}/{obj}SS_EtDependent_{year}.json.gz",
            "type": "cvmfs",
        } for year in repo_dict.keys() for obj in ["photon", "electron"]
    }
    fetch_file(
        "Scale and Smearing", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy"
    )
    # Unzip everything everywhere, all at once (did you understand that reference?)
    unzip_gz_with_gunzip(logger, to_prefix)


def get_scale_and_smearing_IJazZ(logger, target_dir, use_xrdcp=False):
    # see https://twiki.cern.ch/twiki/bin/viewauth/CMS/EgammSFandSSRun3#Scale_And_Smearings_Correctionli for Run 3
    # jsons are not taken from the jsonpog-integration repo because the 2G jsons are not there and the PRNG corrections are removed.
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/scaleAndSmearing/Hgg/"
        )

    from_to_dict = {
        "2016preVFP": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2016/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_RunII2016preVFP.v1.json.gz"],
            "to": [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_RunII2016preVFP.v1.json.gz"],
            "type": "eos",
        },
        "2016postVFP": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2016/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_RunII2016postVFP.v1.json.gz"],
            "to": [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_RunII2016postVFP.v1.json.gz"],
            "type": "eos",
        },
        "2017": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2017/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_RunII2017.v1.json.gz"],
            "to": [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_RunII2017.v1.json.gz"],
            "type": "eos",
        },
        "2018": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2018/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_RunII2018.v1.json.gz"],
            "to": [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_RunII2018.v1.json.gz"],
            "type": "eos",
        },
        "2022preEE": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2022/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_22232022preEE.v1.json.gz"],
            "to":   [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_22232022preEE.v1.json.gz"],
            "type": "eos",
        },
        "2022postEE": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2022/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_22232022postEE.v1.json.gz"],
            "to": [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_22232022postEE.v1.json.gz"],
            "type": "eos",
        },
        "2023preBPix": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2023/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_22232023preBPIX.v1.json.gz"],
            "to": [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_22232023preBPIX.v1.json.gz"],
            "type": "eos",
        },
        "2023postBPix": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2023/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_22232023postBPIX.v1.json.gz"],
            "to": [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_22232023postBPIX.v1.json.gz"],
            "type": "eos",
        },
        "2024": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2024/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_2024.v1.json.gz"],
            "to": [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_2024.v1.json.gz"],
            "type": "eos",
        },
        "2025": {
            "from": ["/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2025/SandS_Zee_Zmmg/EGMScalesSmearing_ZeeZmmg_2025.v1.json.gz"],
            "to": [f"{to_prefix}/EGMScalesSmearing_ZeeZmmg_2025.v1.json.gz"],
            "type": "eos",
        },

    }
    fetch_file(
        "Scale and Smearing", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy"
    )

    # Unzip everything everywhere, all at once (did you understand that reference?)
    unzip_gz_with_gunzip(logger, to_prefix)


def get_mass_decorrelation_CDF(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/tools")

    from_to_dict = {
        "2022": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2022/decorrelation_CDFs/",
            "to": f"{to_prefix}/decorrelation_CDFs",
            "type": "eos",
        },
        "2023": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2023/decorrelation_CDFs/",
            "to": f"{to_prefix}/decorrelation_CDFs",
            "type": "eos",
        },
        "2024": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2024/decorrelation_CDFs/",
            "to": f"{to_prefix}/decorrelation_CDFs",
            "type": "eos",
        }
    }
    fetch_file("CDFs", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_Flow_files(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/tools/flows")

    from_to_dict = {
        "Run3": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/Run3/",
            "to": f"{to_prefix}/run3_mvaID_models/",
            "type": "eos",
        },
        "2022CD": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2022/Flows/preEE/",
            "to": f"{to_prefix}/preEE/",
            "type": "eos",
        },
        "2022EFG": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2022/Flows/postEE/",
            "to": f"{to_prefix}/postEE/",
            "type": "eos",
        },
        "2023": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2023/Flows/",
            "to": f"{to_prefix}/2023_model/",
            "type": "eos",
        },
        "2024": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2024/Flows/",
            "to": f"{to_prefix}/2024_model/",
            "type": "eos",
        },
        "2025": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2025/Flows/",
            "to": f"{to_prefix}/2025_model/",
            "type": "eos",
        },
    }
    fetch_file("Flows", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_goldenjson(logger, target_dir, use_xrdcp=False):
    # References:
    # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#Data
    # This is not really a correction JSON, so we only allow saving to a specific location
    # Commnenting out the code below, this was the previous method
    # if target_dir is not None:
    #    to_prefix = target_dir
    # else:
    #    to_prefix = os.path.join(
    #        resource_dir, "../metaconditions/pileup"
    #    )

    prefix = os.path.join(
        resource_dir, "../higgs_dna/metaconditions/CAF/certification/"
    )

    from_to_dict = {
        "2016": {
            "from": "https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions16/13TeV/Legacy_2016/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt",
            "to": os.path.join(
                prefix,
                "Collisions16/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt",
            ),
        },
        "2017": {
            "from": "https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions17/13TeV/Legacy_2017/Cert_294927-306462_13TeV_UL2017_Collisions17_GoldenJSON.txt",
            "to": os.path.join(
                prefix,
                "Collisions17/Cert_294927-306462_13TeV_UL2017_Collisions17_GoldenJSON.txt",
            ),
        },
        "2018": {
            "from": "https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions18/13TeV/Legacy_2018/Cert_314472-325175_13TeV_Legacy2018_Collisions18_JSON.txt",
            "to": os.path.join(
                prefix,
                "Collisions18/Cert_314472-325175_13TeV_Legacy2018_Collisions18_JSON.txt",
            ),
        },
        "2022": {
            "from": "https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions22/Cert_Collisions2022_355100_362760_Golden.json",
            "to": os.path.join(
                prefix,
                "Collisions22/Cert_Collisions2022_355100_362760_Golden.json",
            ),
        },
        "2023": {
            "from": "https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions23/Cert_Collisions2023_366442_370790_Golden.json",
            "to": os.path.join(
                prefix,
                "Collisions23/Cert_Collisions2023_366442_370790_Golden.json",
            ),
        },
        "2024": {
            "from": "https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions24/Cert_Collisions2024_378981_386951_Golden.json",
            "to": os.path.join(
                prefix,
                "Collisions24/Cert_Collisions2024_378981_386951_Golden.json",
            ),
        },
        "2025": {
            "from": "https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions25/Cert_Collisions2025_391658_398860_Golden.json",
            "to": os.path.join(
                prefix,
                "Collisions25/Cert_Collisions2025_391658_398860_Golden.json",
            ),
        },
    }

    fetch_file("GoldenJSON", logger, from_to_dict, type="url")


def get_jetmet_json(logger, target_dir, use_xrdcp=False):
    # References:
    # json pog of JME: https://gitlab.cern.ch/cms-nanoAOD/jsonpog-integration/-/tree/master/POG/JME
    # jetmapveto: https://twiki.cern.ch/twiki/bin/viewauth/CMS/PdmVRun3Analysis#From_JME
    base_path = "/cvmfs/cms-griddata.cern.ch/cat/metadata/JME"
    # Temporary directory until JME puts them somewhere centrally,
    # currently copied from https://indico.cern.ch/event/1450094/#1-corrections-for-the-pnet-pt
    eos_path_PNet = "/eos/cms/store/group/phys_jetmet/ExpJEC/json_files_Reg/"
    # Temporary directory for MET-XY corrections until JME validates them
    eos_path_METXY = "/eos/cms/store/group/phys_higgs/cmshgg/ingredients"
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = resource_dir

    from_to_dict = {
        "2016preVFP": {
            "from": os.path.join(base_path, "Run2-2016preVFP-UL-NanoAODv9/2026-06-10"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016preVFP_UL",
            ),
            "type": "cvfms",
        },
        "2016preVFP_jetv15": {
            "from": os.path.join(base_path, "Run2-2016preVFP-UL-NanoAODv15/2026-06-05/jet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016preVFP_UL/jet_jerc_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2016preVFP_PNetjetv15": {
            "from": os.path.join(eos_path_PNet, "Run2Summer20UL16APVNanoV15/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016preVFP_UL/jet_jerc_PNet_v15.json.gz",
            ),
            "type": "eos",
        },
        "2016preVFP_fatjetv15": {
            "from": os.path.join(base_path, "Run2-2016preVFP-UL-NanoAODv15/2026-06-05/fatJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016preVFP_UL/fatJet_jerc_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2016preVFP_vetomapsv15": {
            "from": os.path.join(base_path, "Run2-2016preVFP-UL-NanoAODv15/2026-06-05/jetvetomaps.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016preVFP_UL/jetvetomaps_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2016postVFP": {
            "from": os.path.join(base_path, "Run2-2016postVFP-UL-NanoAODv9/2026-06-10"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016postVFP_UL",
            ),
            "type": "cvmfs",
        },
        "2016postVFP_jetv15": {
            "from": os.path.join(base_path, "Run2-2016postVFP-UL-NanoAODv15/2026-06-05/jet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016postVFP_UL/jet_jerc_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2016postVFP_PNetjetv15": {
            "from": os.path.join(eos_path_PNet, "Run2Summer20UL16NanoV15/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016postVFP_UL/jet_jerc_PNet_v15.json.gz",
            ),
            "type": "eos",
        },
        "2016postVFP_fatjetv15": {
            "from": os.path.join(base_path, "Run2-2016postVFP-UL-NanoAODv15/2026-06-05/fatJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016postVFP_UL/fatJet_jerc_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2016postVFP_vetomapsv15": {
            "from": os.path.join(base_path, "Run2-2016postVFP-UL-NanoAODv15/2026-06-05/jetvetomaps.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2016postVFP_UL/jetvetomaps_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2017": {
            "from": os.path.join(base_path, "Run2-2017-UL-NanoAODv9/2026-06-10"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2017_UL",
            ),
            "type": "cvmfs",
        },
        "2017_jetv15": {
            "from": os.path.join(base_path, "Run2-2017-UL-NanoAODv15/2026-06-05/jet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2017_UL/jet_jerc_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2017_PNetjetv15": {
            "from": os.path.join(eos_path_PNet, "Run2Summer20UL17NanoV15/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2017_UL/jet_jerc_PNet_v15.json.gz",
            ),
            "type": "eos",
        },
        "2017_fatjetv15": {
            "from": os.path.join(base_path, "Run2-2017-UL-NanoAODv15/2026-06-05/fatJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2017_UL/fatJet_jerc_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2017_vetomapsv15": {
            "from": os.path.join(base_path, "Run2-2017-UL-NanoAODv15/2026-06-05/jetvetomaps.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2017_UL/jetvetomaps_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2018": {
            "from": os.path.join(base_path, "Run2-2018-UL-NanoAODv9/2026-06-10"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2018_UL",
            ),
            "type": "cvmfs",
        },
        "2018_jetv15": {
            "from": os.path.join(base_path, "Run2-2018-UL-NanoAODv15/2026-06-05/jet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2018_UL/jet_jerc_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2018_PNetjetv15":{
            "from": os.path.join(eos_path_PNet, "Run2Summer20UL18NanoV15/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2018_UL/jet_jerc_PNet_v15.json.gz",
            ),
            "type": "eos",
        },
        "2018_fatjetv15": {
            "from": os.path.join(base_path, "Run2-2018-UL-NanoAODv15/2026-06-05/fatJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2018_UL/fatJet_jerc_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2018_vetomapsv15": {
            "from": os.path.join(base_path, "Run2-2018-UL-NanoAODv15/2026-06-05/jetvetomaps.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2018_UL/jetvetomaps_v15.json.gz",
            ),
            "type": "cvmfs",
        },
        "2022Summer22": {
            "from": os.path.join(base_path, "Run3-22CDSep23-Summer22-NanoAODv12/2026-06-05"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2022_Summer22",
            ),
            "type": "cvmfs",
        },
        "2022Summer22_PNet": {
            "from": os.path.join(eos_path_PNet, "Run3Summer22_22Sep2023/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2022_Summer22/jet_jerc_PNet.json.gz",
            ),
            "type": "eos",
        },
        "2022Summer22_metXY": {
            "from": os.path.join(eos_path_METXY, "2022/metXY/met_xyCorrections_2022_2022.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2022_Summer22/met_xyCorrections_2022_2022.json.gz",
            ),
            "type": "eos",
        },
        "2022Summer22EE": {
            "from": os.path.join(base_path, "Run3-22EFGSep23-Summer22EE-NanoAODv12/2026-06-05"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2022_Summer22EE",
            ),
            "type": "cvmfs",
        },
        "2022Summer22EE_PNet": {
            "from": os.path.join(eos_path_PNet, "Run3Summer22EE_22Sep2023/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2022_Summer22EE/jet_jerc_PNet.json.gz",
            ),
            "type": "eos",
        },
        "2022Summer22EE_metXY": {
            "from": os.path.join(eos_path_METXY, "2022/metXY/met_xyCorrections_2022_2022EE.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2022_Summer22EE/met_xyCorrections_2022_2022EE.json.gz",
            ),
            "type": "eos",
        },
        "2023_Summer23": {
            "from": os.path.join(base_path, "Run3-23CSep23-Summer23-NanoAODv12/2026-06-05"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2023_Summer23",
            ),
            "type": "cvmfs",
        },
        "2023_Summer23_PNet": {
            "from": os.path.join(eos_path_PNet, "Run3Summer23Prompt23/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2023_Summer23/jet_jerc_PNet.json.gz",
            ),
            "type": "eos",
        },
        "2023_Summer23_metXY": {
            "from": os.path.join(eos_path_METXY, "2023/metXY/met_xyCorrections_2023_2023.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2023_Summer23/met_xyCorrections_2023_2023.json.gz",
            ),
            "type": "eos",
        },
        "2023_Summer23BPix": {
            "from": os.path.join(base_path, "Run3-23DSep23-Summer23BPix-NanoAODv12/2026-06-05"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2023_Summer23BPix",
            ),
            "type": "cvmfs",
        },
        "2023_Summer23BPix_PNet": {
            "from": os.path.join(eos_path_PNet, "Run3Summer23BPixPrompt23/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2023_Summer23BPix/jet_jerc_PNet.json.gz",
            ),
            "type": "eos",
        },
        "2023_Summer23BPix_metXY": {
            "from": os.path.join(eos_path_METXY, "2023/metXY/met_xyCorrections_2023_2023BPix.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2023_Summer23BPix/met_xyCorrections_2023_2023BPix.json.gz",
            ),
            "type": "eos",
        },
        "2024_Summer24": {
            "from": os.path.join(base_path, "Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-06-05"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2024_Summer24",
            ),
            "type": "cvmfs",
        },
        "2024_Summer24_PNet": {
            "from": os.path.join(eos_path_PNet, "Run3Summer24Prompt24/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2024_Summer24/jet_jerc_PNet.json.gz",
            ),
            "type": "eos",
        },
        "2024_Summer24_metXY": {
            "from": os.path.join(eos_path_METXY, "2024/metXY/met_xyCorrections_2024_2024.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2024_Summer24/met_xyCorrections_2024_2024.json.gz",
            ),
            "type": "eos",
        },
        "2025_Winter25": {
            "from": os.path.join(base_path, "Run3-25Prompt-Winter25-NanoAODv15/2026-06-05"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2025_Winter25",
            ),
            "type": "cvmfs",
        },
        "2025_Winter25_PNet": {
            "from": os.path.join(eos_path_PNet,"Run3Winter25Prompt25/2026-06-05/regJet_jerc.json.gz"),
            "to": os.path.join(
                to_prefix,
                "../higgs_dna/systematics/JSONs/POG/JME/2025_Winter25/jet_jerc_PNet.json.gz",
            ),
            "type": "eos",
        }
    }

    fetch_file("JetMET", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_electron_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/POG/EGM/"
        )

    from_to_dict = {
        # Run 3 (NanoAODv12)
        "2022preEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/Run3-22CDSep23-Summer22-NanoAODv12/2025-12-15/electron.json.gz",
            "to": f"{to_prefix}/2022preEE/electron.json.gz",
            "type": "cvmfs",
        },
        "2022postEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/Run3-22EFGSep23-Summer22EE-NanoAODv12/2025-12-15/electron.json.gz",
            "to": f"{to_prefix}/2022postEE/electron.json.gz",
            "type": "cvmfs",
        },
        "2023preBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/Run3-23CSep23-Summer23-NanoAODv12/2025-12-15/electron.json.gz",
            "to": f"{to_prefix}/2023preBPix/electron.json.gz",
            "type": "cvmfs",
        },
        "2023postBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/Run3-23DSep23-Summer23BPix-NanoAODv12/2025-12-15/electron.json.gz",
            "to": f"{to_prefix}/2023postBPix/electron.json.gz",
            "type": "cvmfs",
        },

        "2024": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2025-12-15/electron.json.gz",
            "to": f"{to_prefix}/2024/electron.json.gz",
            "type": "cvmfs",
        },
    }

    fetch_file("electron", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")

def get_pileup(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(resource_dir, "../higgs_dna/systematics/JSONs/pileup/")

    from_to_dict = {
        # ------------------
        # Run 2 (UL, NanoAODv9)
        # ------------------
        "2016preVFP": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run2-2016preVFP-UL-NanoAODv9/2021-09-10/puWeights.json.gz",
            "to": f"{to_prefix}/pileup_2016preVFP.json.gz",
            "type": "cvmfs",
        },
        "2016postVFP": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run2-2016postVFP-UL-NanoAODv9/2021-09-10/puWeights.json.gz",
            "to": f"{to_prefix}/pileup_2016postVFP.json.gz",
            "type": "cvmfs",
        },
        "2017": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run2-2017-UL-NanoAODv9/2021-09-10/puWeights.json.gz",
            "to": f"{to_prefix}/pileup_2017.json.gz",
            "type": "cvmfs",
        },
        "2018": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run2-2018-UL-NanoAODv9/2021-09-10/puWeights.json.gz",
            "to": f"{to_prefix}/pileup_2018.json.gz",
            "type": "cvmfs",
        },

        # ------------------
        # Run 3 (NanoAODv12)
        # ------------------
        "2022_preEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-22CDSep23-Summer22-NanoAODv12/2024-01-31/puWeights.json.gz",
            "to": f"{to_prefix}/pileup_2022preEE.json.gz",
            "type": "cvmfs",
        },
        "2022_postEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-22EFGSep23-Summer22EE-NanoAODv12/2024-01-31/puWeights.json.gz",
            "to": f"{to_prefix}/pileup_2022postEE.json.gz",
            "type": "cvmfs",
        },
        "2023_preBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-23CSep23-Summer23-NanoAODv12/2024-01-31/puWeights.json.gz",
            "to": f"{to_prefix}/pileup_2023preBPix.json.gz",
            "type": "cvmfs",
        },
        "2023_postBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-23DSep23-Summer23BPix-NanoAODv12/2024-01-31/puWeights.json.gz",
            "to": f"{to_prefix}/pileup_2023postBPix.json.gz",
            "type": "cvmfs",
        },
        "2024": {
            "from": f"/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-04-15/puWeights_BCDEFGHI.json.gz",
            "to": f"{to_prefix}/pileup_2024.json.gz",
            "type": "cvmfs",
        },
        "2025": {
            "from": f"/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2025/puWeights2025.json.gz",
            "to": f"{to_prefix}/pileup_2025.json.gz",
            "type": "eos",
        },
    }

    fetch_file("Pileup", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_lowmass_diphotonbdt_model(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = resource_dir
        to_prefix = os.path.join(resource_dir, "../higgs_dna/tools")

    from_to_dict = {
        "2022postEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_diphoton/2022postEE/DiphotonXGboost_LM2022_postEE.json",
            "to": os.path.join(
                to_prefix,
                "lowmass_diphoton_bdt/2022postEE/DiphotonXGboost_LM.json",
            ),
            "type": "eos",
        },
        "2022preEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_diphoton/2022postEE/DiphotonXGboost_LM2022_postEE.json",
            "to": os.path.join(
                to_prefix,
                "lowmass_diphoton_bdt/2022preEE/DiphotonXGboost_LM.json",
            ),
            "type": "eos",
        },
        "2023postBPix": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_diphoton/2022postEE/DiphotonXGboost_LM2022_postEE.json",
            "to": os.path.join(
                to_prefix,
                "lowmass_diphoton_bdt/2023postBPix/DiphotonXGboost_LM.json",
            ),
            "type": "eos",
        },
        "2023preBPix": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_diphoton/2022postEE/DiphotonXGboost_LM2022_postEE.json",
            "to": os.path.join(
                to_prefix,
                "lowmass_diphoton_bdt/2023preBPix/DiphotonXGboost_LM.json",
            ),
            "type": "eos",
        },
    }

    fetch_file(
        "LowMass-DiPhotonBDT", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy"
    )


def get_muon_SFs(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = resource_dir

    from_to_dict = {
        # ------------------
        # Run 3 (NanoAODv12)
        # ------------------
        "2022preEE": {
            "from": [
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22CDSep23-Summer22-NanoAODv12/2026-06-18/muon_Z.json.gz",
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22CDSep23-Summer22-NanoAODv12/2026-06-18/muon_JPsi.json.gz",
            ],
            "to": [
                os.path.join(to_prefix, "../higgs_dna/systematics/JSONs/POG/MUO/2022_Summer22/muon_Z.json.gz"),
                os.path.join(to_prefix, "../higgs_dna/systematics/JSONs/POG/MUO/2022_Summer22/muon_JPsi.json.gz"),
            ],
            "type": "cvmfs",
        },
        "2022postEE": {
            "from": [
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22EFGSep23-Summer22EE-NanoAODv12/2026-06-18/muon_Z.json.gz",
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22EFGSep23-Summer22EE-NanoAODv12/2026-06-18/muon_JPsi.json.gz",
            ],
            "to": [
                os.path.join(to_prefix, "../higgs_dna/systematics/JSONs/POG/MUO/2022_Summer22EE/muon_Z.json.gz"),
                os.path.join(to_prefix, "../higgs_dna/systematics/JSONs/POG/MUO/2022_Summer22EE/muon_JPsi.json.gz"),
            ],
            "type": "cvmfs",
        },
        "2023preBPix": {
            "from": [
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23CSep23-Summer23-NanoAODv12/2026-06-18/muon_Z.json.gz",
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23CSep23-Summer23-NanoAODv12/2026-06-18/muon_JPsi.json.gz",
            ],
            "to": [
                os.path.join(to_prefix, "../higgs_dna/systematics/JSONs/POG/MUO/2023_Summer23/muon_Z.json.gz"),
                os.path.join(to_prefix, "../higgs_dna/systematics/JSONs/POG/MUO/2023_Summer23/muon_JPsi.json.gz"),
            ],
            "type": "cvmfs",
        },
        "2023postBPix": {
            "from": [
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-06-18/muon_Z.json.gz",
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-06-18/muon_JPsi.json.gz",
            ],
            "to": [
                os.path.join(to_prefix, "../higgs_dna/systematics/JSONs/POG/MUO/2023_Summer23BPix/muon_Z.json.gz"),
                os.path.join(to_prefix, "../higgs_dna/systematics/JSONs/POG/MUO/2023_Summer23BPix/muon_JPsi.json.gz"),
            ],
            "type": "cvmfs",
        },
        "2024": {
            "from": [
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2025-10-17/muon_Z.json.gz",
                "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2025-10-17/muon_JPsi.json.gz"
            ],
            "to": [
                os.path.join(
                    to_prefix,
                    "../higgs_dna/systematics/JSONs/POG/MUO/2024/muon_Z.json.gz",
                ),
                os.path.join(
                    to_prefix,
                    "../higgs_dna/systematics/JSONs/POG/MUO/2024/muon_JPsi.json.gz",
                ),
            ],
            "type": "cvmfs",
        }
    }

    fetch_file("muonSF", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_lowmass_dykiller_model(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = resource_dir
        to_prefix = os.path.join(resource_dir, "../higgs_dna/tools")

    from_to_dict = {
        "2022postEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/NN.onnx",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2022postEE/NN.onnx",
            ),
            "type": "eos",
        },
        "2022preEE": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/NN.onnx",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2022preEE/NN.onnx",
            ),
            "type": "eos",
        },
        "2023postBPix": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/NN.onnx",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2023postBPix/NN.onnx",
            ),
            "type": "eos",
        },
        "2023preBPix": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/NN.onnx",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2023preBPix/NN.onnx",
            ),
            "type": "eos",
        },

        "2022postEE_Minimal": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/2022postEE/Model_traced_Minimal.pt",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2022postEE/Model_traced__Minimal.pt",
            ),
            "type": "eos",
        },
        "2022preEE_Minimal": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/2022postEE/Model_traced_Minimal.pt",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2022preEE/Model_traced__Minimal.pt",
            ),
            "type": "eos",
        },
        "2023postBPix_Minimal": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/2022postEE/Model_traced_Minimal.pt",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2023postBPix/Model_traced__Minimal.pt",
            ),
            "type": "eos",
        },
        "2023preBPix_Minimal": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/2022postEE/Model_traced_Minimal.pt",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2023preBPix/Model_traced__Minimal.pt",
            ),
            "type": "eos",
        },

        "2022postEE_nTrigEle": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/2022postEE/Model_traced_nTrigEle.pt",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2022postEE/Model_traced_nTrigEle.pt",
            ),
            "type": "eos",
        },
        "2022preEE_nTrigEle": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/2022postEE/Model_traced_nTrigEle.pt",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2022preEE/Model_traced_nTrigEle.pt",
            ),
            "type": "eos",
        },
        "2023postBPix_nTrigEle": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/2022postEE/Model_traced_nTrigEle.pt",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2023postBPix/Model_traced_nTrigEle.pt",
            ),
            "type": "eos",
        },
        "2023preBPix_nTrigEle": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/jixiao/lowmass_dykiller/2022postEE/Model_traced_nTrigEle.pt",
            "to": os.path.join(
                to_prefix,
                "lowmass_dykiller/2023preBPix/Model_traced_nTrigEle.pt",
            ),
            "type": "eos",
        },
    }

    fetch_file(
        "LowMass-DYKilller", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy"
    )


def get_cqr_weights(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = resource_dir
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/metaconditions/corrections"
        )

    from_to_dict = {
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2017/cqr_weights/",
            "to": to_prefix,
            "type": "eos",
        }
    }

    fetch_file("CQR", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_hgg_photon_id_mva_weights(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = resource_dir
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/metaconditions/photon_id_mva_weights"
        )

    from_to_dict = {
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2017/hgg_photon_id_mva_weights/",
            "to": to_prefix,
            "type": "eos",
        }
    }

    fetch_file("PhotonIDMVA", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_diphoton_id_mva_weights(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = resource_dir
        to_prefix = os.path.join(resource_dir, "../higgs_dna/metaconditions/diphoton")

    from_to_dict = {
        "Run2": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/Run2/diphoton_id_mva_weights/",
            "to": to_prefix,
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2017/diphoton_id_mva_weights/",
            "to": to_prefix,
            "type": "eos",
        },
        "2022": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2022/diphoton_id_mva_weights/",
            "to": to_prefix,
            "type": "eos",
        },
    }

    fetch_file("DiphotonIDMVA", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_hpc_bdt_weights(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = resource_dir
        to_prefix = os.path.join(resource_dir, "../higgs_dna/metaconditions/hpc_bdt")

    from_to_dict = {
        "Run2": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/Run2/hpc_bdt_weights/",
            "to": to_prefix,
            "type": "eos",
        },
        "2016": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2016/hpc_bdt_weights/",
            "to": to_prefix,
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2017/hpc_bdt_weights/",
            "to": to_prefix,
            "type": "eos",
        },
        "2018": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2018/hpc_bdt_weights/",
            "to": to_prefix,
            "type": "eos",
        },
        "2022": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/Run3/hpc_bdt_weights/",
            "to": to_prefix,
            "type": "eos",
        },
        "2023": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/Run3/hpc_bdt_weights/",
            "to": to_prefix,
            "type": "eos",
        },
    }

    fetch_file("HPCBDT", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")



def get_HHbbgg_btag_WPs_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/tools/"
        )

    from_to_dict = {
        "bTag_WPs": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/evourlio/WPs_btagging.json",
            "to": f"{to_prefix}/WPs_btagging_HHbbgg.json",
            "type": "eos",
        },
    }
    fetch_file("HHbbgg_bTag_WPs", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")

def get_HHbbgg_mbb_reg_model(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/tools/"
        )

    from_to_dict = {
        "mbb_model_2022": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/jafan/mbbModels/mjj_model_2022.onnx",
            "to": f"{to_prefix}/mjj_model_2022.onnx",
            "type": "eos",
        },
        "mbb_model_2023": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/jafan/mbbModels/mjj_model_2023.onnx",
            "to": f"{to_prefix}/mjj_model_2023.onnx",
            "type": "eos",
        },
    }
    fetch_file("HHbbgg_mbb_reg_model", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_HHbbgg_weight_interference_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/tools/"
        )

    from_to_dict = {
        "HHbbgg_weight_interference": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/nkasarag/HiggsDNA_JSONs/Weights_interference.json",
            "to": f"{to_prefix}/Weights_interference_HHbbgg.json",
            "type": "eos",
        },
    }
    fetch_file("HHbbgg_weight_interference", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")

def get_HHbbgg_DNN_bpairing_model(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/tools/"
        )

    from_to_dict = {
        "HHbbgg_bpairing": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/ejourdhu/DNN_bpairing/DNN_bpairing_allyears.onnx",
            "to": f"{to_prefix}/HHbbgg_DNN_bpairing_allyears.onnx",
            "type": "eos",
        },
    }
    fetch_file("HHbbgg_bpairing", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_HHbbgg_btag_eff_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/bTagEff/"
        )

    from_to_dict = {
        "bTag_eff_2016preVFP_v15": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2016preVFP_UL/HHbbgg_v15.json.gz",
            "to": f"{to_prefix}/2016preVFP_UL/HHbbgg_v15.json.gz",
            "type": "eos",
        },
        "bTag_eff_2016postVFP_v15": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2016postVFP_UL/HHbbgg_v15.json.gz",
            "to": f"{to_prefix}/2016postVFP_UL/HHbbgg_v15.json.gz",
            "type": "eos",
        },
        "bTag_eff_2017_v15": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2017_UL/HHbbgg_v15.json.gz",
            "to": f"{to_prefix}/2017_UL/HHbbgg_v15.json.gz",
            "type": "eos",
        },
        "bTag_eff_2018_v15": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2018_UL/HHbbgg_v15.json.gz",
            "to": f"{to_prefix}/2018_UL/HHbbgg_v15.json.gz",
            "type": "eos",
        },
        "bTag_eff_2022": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2022_Summer22/HHbbgg.json.gz",
            "to": f"{to_prefix}/2022_Summer22/HHbbgg.json.gz",
            "type": "eos",
        },
        "bTag_eff_2022EE": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2022_Summer22EE/HHbbgg.json.gz",
            "to": f"{to_prefix}/2022_Summer22EE/HHbbgg.json.gz",
            "type": "eos",
        },
        "bTag_eff_2023": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2023_Summer23/HHbbgg.json.gz",
            "to": f"{to_prefix}/2023_Summer23/HHbbgg.json.gz",
            "type": "eos",
        },
        "bTag_eff_2023BPix": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2023_Summer23BPix/HHbbgg.json.gz",
            "to": f"{to_prefix}/2023_Summer23BPix/HHbbgg.json.gz",
            "type": "eos",
        },
        "bTag_eff_2024": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2024_Summer24/HHbbgg.json.gz",
            "to": f"{to_prefix}/2024_Summer24/HHbbgg.json.gz",
            "type": "eos",
        },
        "bTag_eff_2025": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chuxue/bTagEff/2024_Summer24/HHbbgg.json.gz",
            "to": f"{to_prefix}/2025_Summer24/HHbbgg.json.gz",
            "type": "eos",
        }
    }
    fetch_file("HHbbgg_bTag_eff", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")

def get_tth_th_btag_eff_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/bTagEff/"
        )

    eos_prefix = "/eos/cms/store/group/phys_higgs/cmshgg/Run3_ttH_tH_CP/Mintu_bTagEff"

    from_to_dict = {
        "bTag_eff_2022_Summer22": {
            "from": f"{eos_prefix}/2022_Summer22/tth_th.json.gz",
            "to": f"{to_prefix}/2022_Summer22/tth_th.json.gz",
            "type": "eos",
        },
        "bTag_eff_2022_Summer22EE": {
            "from": f"{eos_prefix}/2022_Summer22EE/tth_th.json.gz",
            "to": f"{to_prefix}/2022_Summer22EE/tth_th.json.gz",
            "type": "eos",
        },
        "bTag_eff_2023_Summer23": {
            "from": f"{eos_prefix}/2023_Summer23/tth_th.json.gz",
            "to": f"{to_prefix}/2023_Summer23/tth_th.json.gz",
            "type": "eos",
        },
        "bTag_eff_2023_Summer23BPix": {
            "from": f"{eos_prefix}/2023_Summer23BPix/tth_th.json.gz",
            "to": f"{to_prefix}/2023_Summer23BPix/tth_th.json.gz",
            "type": "eos",
        },
        "bTag_eff_2024_Summer24": {
            "from": f"{eos_prefix}/2024_Summer24/tth_th.json.gz",
            "to": f"{to_prefix}/2024_Summer24/tth_th.json.gz",
            "type": "eos",
        },
    }
    fetch_file("tth_th_bTag_eff", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")

def get_HHbbgg_DNN_vbfpairing_model(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/tools/"
        )

    from_to_dict = {
        "HHbbgg_vbfpairing_Run2": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chouy/vbf_pairing/HHbbgg_vbfpairing_Run2.onnx",
            "to": f"{to_prefix}/HHbbgg_vbfpairing_Run2.onnx",
            "type": "eos",
        },
        "HHbbgg_vbfpairing_Run3": {
            "from": "/eos/cms/store/group/phys_b2g/HHbbgg/chouy/vbf_pairing/HHbbgg_vbfpairing_Run3.onnx",
            "to": f"{to_prefix}/HHbbgg_vbfpairing_Run3.onnx",
            "type": "eos",
        }
    }
    fetch_file("HHbbgg_vbfpairing", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")

def get_muon_scale_smearing(logger, target_dir, use_xrdcp=False):
    # References (not in Central jsonPOG repo yet):
    # https://gitlab.cern.ch/cms-muonPOG/muonscarekit

    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/MuonScaRe"
        )

    from_to_dict = {
        "2016preVFP": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2016/RoccoR/MuonScalesSmearing_2016preVFPUL_set5.v1.json.gz",
            "to": f"{to_prefix}/2016preVFP.json",
            "type": "eos",
        },
        "2016postVFP": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2016/RoccoR/MuonScalesSmearing_2016postVFPUL_set5.v1.json.gz",
            "to": f"{to_prefix}/2016postVFP.json",
            "type": "eos",
        },
        "2017": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2017/RoccoR/MuonScalesSmearing_2017UL_set5.v1.json.gz",
            "to": f"{to_prefix}/2017.json",
            "type": "eos",
        },
        "2018": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2018/RoccoR/MuonScalesSmearing_2018UL_set5.v1.json.gz",
            "to": f"{to_prefix}/2018.json",
            "type": "eos",
        },
        "2022postEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22EFGSep23-Summer22EE-NanoAODv12/2026-06-18/muon_scalesmearing.json.gz",
            "to": f"{to_prefix}/2022_Summer22EE.json.gz",
            "type": "cvmfs",
        },
        "2022preEE": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22CDSep23-Summer22-NanoAODv12/2026-06-18/muon_scalesmearing.json.gz",
            "to": f"{to_prefix}/2022_Summer22.json.gz",
            "type": "cvmfs",
        },
        "2023postBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-06-18/muon_scalesmearing.json.gz",
            "to": f"{to_prefix}/2023_Summer23BPix.json.gz",
            "type": "cvmfs",
        },
        "2023preBPix": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23CSep23-Summer23-NanoAODv12/2026-06-18/muon_scalesmearing.json.gz",
            "to": f"{to_prefix}/2023_Summer23.json.gz",
            "type": "cvmfs",
        },
        "2024": {
            "from": "/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-06-18/muon_scalesmearing.json.gz",
            "to": f"{to_prefix}/2024.json.gz",
            "type": "cvmfs",
        },
        "2025": {
            "from": "/eos/cms/store/group/phys_higgs/cmshgg/ingredients/2025/muonScaRe_2025.json",
            "to": f"{to_prefix}/2025.json",
            "type": "eos",
        }
    }

    fetch_file("MuonScaRe", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")

    unzip_gz_with_gunzip(logger, to_prefix)


def get_trigger_json_lowmass(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            str(resource_dir), "../higgs_dna/systematics/JSONs/TriggerSF_LM"
        )

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs_LM"
    trigger_subfolder_name = "TriggerSF_LM"

    from_to_dict = {
        "2022preEE_lead": {
            "from": os.path.join(path_to_ingredients, trigger_subfolder_name, "2022preEE", "Lowmass_seeded_leg_efficinecy.json"),
            "to": f"{to_prefix}/2022preEE/Lowmass_seeded_leg_efficinecy.json",
            "type": "eos",
        },
        "2022preEE_sublead": {
            "from": os.path.join(path_to_ingredients, trigger_subfolder_name, "2022preEE", "Lowmass_unseeded_leg_efficinecy.json"),
            "to": f"{to_prefix}/2022preEE/Lowmass_unseeded_leg_efficinecy.json",
            "type": "eos",
        },
        "2022postEE_lead": {
            "from": os.path.join(path_to_ingredients, trigger_subfolder_name, "2022postEE", "Lowmass_seeded_leg_efficinecy.json"),
            "to": f"{to_prefix}/2022postEE/Lowmass_seeded_leg_efficinecy.json",
            "type": "eos",
        },
        "2022postEE_sublead": {
            "from": os.path.join(path_to_ingredients, trigger_subfolder_name, "2022postEE", "Lowmass_unseeded_leg_efficinecy.json"),
            "to": f"{to_prefix}/2022postEE/Lowmass_unseeded_leg_efficinecy.json",
            "type": "eos",
        }
    }
    fetch_file("TriggerSF_LM", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")
    # 2023 jsons are temporarily stored in santanu mahata github: https://github.com/santanumahata/HLT-diphoton-efficiency-2023-results/tree/main/jsons
    from_to_dict = {
        "2023preBPix_lead": {
            "from": "https://raw.githubusercontent.com/santanumahata/HLT-diphoton-efficiency-2023-results/refs/heads/main/jsons/2023preBPix/TriggerSF_lead_2023preBPix.json",
            "to": f"{to_prefix}/2023preBPix/Lowmass_seeded_leg_efficinecy.json",
        },
        "2023preBPix_sublead": {
            "from": "https://raw.githubusercontent.com/santanumahata/HLT-diphoton-efficiency-2023-results/refs/heads/main/jsons/2023preBPix/TriggerSF_sublead_2023preBPix.json",
            "to": f"{to_prefix}/2023preBPix/Lowmass_unseeded_leg_efficinecy.json",
        },
        "2023postBPix_lead": {
            "from": "https://raw.githubusercontent.com/santanumahata/HLT-diphoton-efficiency-2023-results/refs/heads/main/jsons/2023postBPix/TriggerSF_lead_2023postBPix.json",
            "to": f"{to_prefix}/2023postBPix/Lowmass_seeded_leg_efficinecy.json",
        },
        "2023postBPix_sublead": {
            "from": "https://raw.githubusercontent.com/santanumahata/HLT-diphoton-efficiency-2023-results/refs/heads/main/jsons/2023postBPix/TriggerSF_sublead_2023postBPix.json",
            "to": f"{to_prefix}/2023postBPix/Lowmass_unseeded_leg_efficinecy.json",
        },
    }
    fetch_file("TriggerSF_LM", logger, from_to_dict, type="url")


def get_presel_json_lowmass(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            str(resource_dir), "../higgs_dna/systematics/JSONs/Preselection_LM"
        )

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs_LM"
    presel_subfolder_name = "Preselection_LM"

    from_to_dict = {
        "2022preEE": {
            "from": os.path.join(path_to_ingredients, presel_subfolder_name, "2022", "Preselection_2022PreEE_LowHgg.json"),
            "to": f"{to_prefix}/2022/Preselection_2022PreEE_LowHgg.json",
            "type": "eos",
        },
        "2022postEE": {
            "from": os.path.join(path_to_ingredients, presel_subfolder_name, "2022", "Preselection_2022PostEE_LowHgg.json"),
            "to": f"{to_prefix}/2022/Preselection_2022PostEE_LowHgg.json",
            "type": "eos",
        },
        "2023preBPix": {
            "from": os.path.join(path_to_ingredients, presel_subfolder_name, "2023", "Preselection_2023PreBPix_LowHgg.json"),
            "to": f"{to_prefix}/2023/Preselection_2023PreBPix_LowHgg.json",
            "type": "eos",
        },
        "2023postBPix": {
            "from": os.path.join(path_to_ingredients, presel_subfolder_name, "2023", "Preselection_2023PostBPix_LowHgg.json"),
            "to": f"{to_prefix}/2023/Preselection_2023PostBPix_LowHgg.json",
            "type": "eos",
        }
    }

    fetch_file("PreselSF_LM", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_eveto_json_lowmass(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            str(resource_dir), "../higgs_dna/systematics/JSONs/ElectronVetoSF_LM"
        )

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs_LM"
    eveto_subfolder_name = "ElectronVetoSF_LM"

    from_to_dict = {
        "2022preEE": {
            "from": os.path.join(path_to_ingredients, eveto_subfolder_name, "2022", "preEE_PSV_SFcorrections.json"),
            "to": f"{to_prefix}/2022/preEE_PSV_SFcorrections.json",
            "type": "eos",
        },
        "2022postEE": {
            "from": os.path.join(path_to_ingredients, eveto_subfolder_name, "2022", "postEE_PSV_SFcorrections.json"),
            "to": f"{to_prefix}/2022/postEE_PSV_SFcorrections.json",
            "type": "eos",
        },
        "2023preBPix": {
            "from": os.path.join(path_to_ingredients, eveto_subfolder_name, "2023", "preBPix_PSV_SFcorrections.json"),
            "to": f"{to_prefix}/2023/preBPix_PSV_SFcorrections.json",
            "type": "eos",
        },
        "2023postBPix": {
            "from": os.path.join(path_to_ingredients, eveto_subfolder_name, "2023", "postBPix_PSV_SFcorrections.json"),
            "to": f"{to_prefix}/2023/postBPix_PSV_SFcorrections.json",
            "type": "eos",
        },
    }
    fetch_file("eVetoSF_LM", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")

def get_electronIdx_json_lowmass(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            str(resource_dir), "../higgs_dna/systematics/JSONs/ElectronIdxSF_LM"
        )

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs_LM"
    electronIdx_subfolder_name = "ElectronIdxSF_LM"

    from_to_dict = {
        "2022preEE": {
            "from": os.path.join(path_to_ingredients, electronIdx_subfolder_name, "2022", "preEE_EIdx_SFcorrections.json"),
            "to": f"{to_prefix}/2022/preEE_EIdx_SFcorrections.json",
            "type": "eos",
        },
        "2022postEE": {
            "from": os.path.join(path_to_ingredients, electronIdx_subfolder_name, "2022", "postEE_EIdx_SFcorrections.json"),
            "to": f"{to_prefix}/2022/postEE_EIdx_SFcorrections.json",
            "type": "eos",
        },
        "2023preBPix": {
            "from": os.path.join(path_to_ingredients, electronIdx_subfolder_name, "2023", "preBPix_EIdx_SFcorrections.json"),
            "to": f"{to_prefix}/2023/preBPix_EIdx_SFcorrections.json",
            "type": "eos",
        },
        "2023postBPix": {
            "from": os.path.join(path_to_ingredients, electronIdx_subfolder_name, "2023", "postBPix_EIdx_SFcorrections.json"),
            "to": f"{to_prefix}/2023/postBPix_EIdx_SFcorrections.json",
            "type": "eos",
        },
    }
    fetch_file("ElectronIdxSF_LM", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_photonid_json_lowmass(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            str(resource_dir), "../higgs_dna/systematics/JSONs/SF_photon_ID_LM"
        )

    path_to_ingredients = "/eos/cms/store/group/phys_higgs/cmshgg/jtao/HiggsDNA_JSONs_LM"
    phoID_subfolder_name = "SF_photon_ID_LM"

    from_to_dict = {
        "2022preEE": {
            "from": os.path.join(path_to_ingredients, phoID_subfolder_name, "2022", "IDMVA0p9_2022PreEE_LowHgg.json"),
            "to": f"{to_prefix}/2022/IDMVA0p9_2022PreEE_LowHgg.json",
            "type": "eos",
        },
        "2022postEE": {
            "from": os.path.join(path_to_ingredients, phoID_subfolder_name, "2022", "IDMVA0p9_2022PostEE_LowHgg.json"),
            "to": f"{to_prefix}/2022/IDMVA0p9_2022PostEE_LowHgg.json",
            "type": "eos",
        },
        "2023preBPix": {
            "from": os.path.join(path_to_ingredients, phoID_subfolder_name, "2023", "IDMVA0p9_2022PreBPix_LowHgg.json"),
            "to": f"{to_prefix}/2023/IDMVA0p9_2022PreBPix_LowHgg.json",
            "type": "eos",
        },
        "2023postBPix": {
            "from": os.path.join(path_to_ingredients, phoID_subfolder_name, "2023", "IDMVA0p9_2022PostBPix_LowHgg.json"),
            "to": f"{to_prefix}/2023/IDMVA0p9_2022PostBPix_LowHgg.json",
            "type": "eos",
        },
    }
    fetch_file("PhotonID_LM", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def get_tau_json(logger, target_dir, use_xrdcp=False):
    if target_dir is not None:
        to_prefix = target_dir
    else:
        to_prefix = os.path.join(
            resource_dir, "../higgs_dna/systematics/JSONs/POG/TAU/"
        )

    cvmfs_base_path = "/cvmfs/cms-griddata.cern.ch/cat/metadata/TAU"

    from_to_dict = {
        # Run 3 (NanoAODv12)
        "2022preEE": {
            "from": os.path.join(cvmfs_base_path, "Run3-22CDSep23-Summer22-NanoAODv12/2025-12-25/tau.json.gz"),
            "to": f"{to_prefix}/2022_Summer22/tau.json.gz",
            "type": "cvmfs",
        },
        "2022postEE": {
            "from": os.path.join(cvmfs_base_path, "Run3-22EFGSep23-Summer22EE-NanoAODv12/2025-12-25/tau.json.gz"),
            "to": f"{to_prefix}/2022_Summer22EE/tau.json.gz",
            "type": "cvmfs",
        },
        "2023preBPix": {
            "from": os.path.join(cvmfs_base_path, "Run3-23CSep23-Summer23-NanoAODv12/2025-12-25/tau.json.gz"),
            "to": f"{to_prefix}/2023_Summer23/tau.json.gz",
            "type": "cvmfs",
        },
        "2023postBPix": {
            "from": os.path.join(cvmfs_base_path, "Run3-23DSep23-Summer23BPix-NanoAODv12/2025-12-25/tau.json.gz"),
            "to": f"{to_prefix}/2023_Summer23BPix/tau.json.gz",
            "type": "cvmfs",
        },
        "2024": {
            "from": os.path.join(cvmfs_base_path, "Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-01-14/tau.json.gz"),
            "to": f"{to_prefix}/2024_Summer24/tau.json.gz",
            "type": "cvmfs",
        },
    }

    fetch_file("tau", logger, from_to_dict, use_xrdcp=use_xrdcp, type="copy")


def main():
    parser = argparse.ArgumentParser(
        description="Simple utility script to retrieve the needed files for corections, luminostiy mask, systematics uncertainties ..."
    )

    parser.add_argument(
        "-t",
        "--target",
        dest="target",
        help="Choose the target to download (default: %(default)s)",
        default="GoldenJSON",
        choices=[
            "GoldenJSON",
            "cTag",
            "bTag",
            "2D_HFTag",
            "PhotonID",
            "PU",
            "SS",
            "SS-IJazZ",
            "JetMET",
            "CDFs",
            "JEC",
            "JER",
            "Material",
            "MiNNLOPS_lightquarks",
            "MiNLO_NNLOPS",
            "TriggerSF",
            "PreselSF",
            "eVetoSF",
            "Flows",
            "FNUF",
            "ShowerShape",
            "LooseMva",
            "LowMass-DiPhotonBDT",
            "muonSF",
            "electron",
            "LowMass-DYKilller",
            "CQR",
            "HggPhotonIDMVA",
            "DiphotonIDMVA",
            "HPCBDT",
            "HHbbgg_bTag_WPs",
            "HHbbgg_mbb_reg_model",
            "HHbbgg_weight_interference",
            "HHbbgg_bpairing",
            "HHbbgg_bTag_eff",
            "tth_th_bTag_eff",
            "HHbbgg_vbfpairing",
            "MuonScaRe",
            "PhotonIDMVAShape",
            "tau",
            "TriggerSF_LM",
            "PreselSF_LM",
            "eVetoSF_LM",
            "ElectronIdxSF_LM",
            "PhotonID_LM",
        ],
    )

    parser.add_argument(
        "-a",
        "--all",
        dest="all",
        action="store_true",
        help="Download all the targets (default: %(default)s)",
        default=False,
    )
    parser.add_argument(
        "--log", dest="log", type=str, default="INFO", help="Logger info level"
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        default=None,
        help="directory to place the correction jsons, default: ../higgs-dna/systematics/JSONs",
    )
    parser.add_argument(
        "--use-xrdcp",
        action="store_true",
        help="Use xrdcp to copy the files, default: %(default)s",
        default=False,
    )

    args = parser.parse_args()

    # log output
    logger = setup_logger(level=args.log)

    if args.all:
        get_goldenjson(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_pileup(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_scale_and_smearing(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_scale_and_smearing_IJazZ(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_mass_decorrelation_CDF(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_Flow_files(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_ctag_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_2D_HF_tag_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_btag_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_photonid_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_jetmet_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_jec_files(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_jer_files(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_material_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_fnuf_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_minnlops_lightquarks_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_minlo_nnlops_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_loose_phoID_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_shower_shape_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_trigger_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_presel_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_eveto_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_lowmass_diphotonbdt_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_muon_SFs(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_electron_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_lowmass_dykiller_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_cqr_weights(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_hgg_photon_id_mva_weights(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_diphoton_id_mva_weights(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_hpc_bdt_weights(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_HHbbgg_btag_WPs_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_HHbbgg_mbb_reg_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_HHbbgg_weight_interference_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_muon_scale_smearing(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_HHbbgg_DNN_bpairing_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_HHbbgg_btag_eff_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_tth_th_btag_eff_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_HHbbgg_DNN_vbfpairing_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_photonid_mva_shape_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_trigger_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_presel_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_eveto_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_electronIdx_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_photonid_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
        get_tau_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "GoldenJSON":
        get_goldenjson(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "PU":
        get_pileup(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "SS":
        get_scale_and_smearing(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "SS-IJazZ":
        get_scale_and_smearing_IJazZ(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "CDFs":
        get_mass_decorrelation_CDF(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "Flows":
        get_Flow_files(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "cTag":
        get_ctag_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "2D_HFTag":
        get_2D_HF_tag_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "bTag":
        get_btag_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "PhotonID":
        get_photonid_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "JetMET":
        get_jetmet_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "JEC":
        get_jec_files(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "JER":
        get_jer_files(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "MiNNLOPS_lightquarks":
        get_minnlops_lightquarks_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "MiNLO_NNLOPS":
        get_minlo_nnlops_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "Material":
        get_material_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "FNUF":
        get_fnuf_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "ShowerShape":
        get_shower_shape_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "LooseMva":
        get_loose_phoID_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "TriggerSF":
        get_trigger_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "PreselSF":
        get_presel_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "eVetoSF":
        get_eveto_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "LowMass-DiPhotonBDT":
        get_lowmass_diphotonbdt_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "muonSF":
        get_muon_SFs(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "electron":
        get_electron_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "LowMass-DYKilller":
        get_lowmass_dykiller_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "MuonScaRe":
        get_muon_scale_smearing(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "CQR":
        get_cqr_weights(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "HggPhotonIDMVA":
        get_hgg_photon_id_mva_weights(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "DiphotonIDMVA":
        get_diphoton_id_mva_weights(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "HPCBDT":
        get_hpc_bdt_weights(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "HHbbgg_bTag_WPs":
        get_HHbbgg_btag_WPs_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "HHbbgg_mbb_reg_model":
        get_HHbbgg_mbb_reg_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "HHbbgg_weight_interference":
        get_HHbbgg_weight_interference_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "HHbbgg_bpairing":
        get_HHbbgg_DNN_bpairing_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "HHbbgg_bTag_eff":
        get_HHbbgg_btag_eff_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "tth_th_bTag_eff":
        get_tth_th_btag_eff_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "HHbbgg_vbfpairing":
        get_HHbbgg_DNN_vbfpairing_model(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "PhotonIDMVAShape":
        get_photonid_mva_shape_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "TriggerSF_LM":
        get_trigger_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "PreselSF_LM":
        get_presel_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "eVetoSF_LM":
        get_eveto_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "ElectronIdxSF_LM":
        get_electronIdx_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "PhotonID_LM":
        get_photonid_json_lowmass(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    elif args.target == "tau":
        get_tau_json(logger, args.target_dir, use_xrdcp=args.use_xrdcp)
    else:
        logger.info("Unknown target, exit now!")
        exit(0)

    logger.info(" " * 60)
    logger.info("Done")
    logger.info("-" * 60)


if __name__ == "__main__":
    main()

# example commands:
# python pull_files.py --all
# python pull_files.py --target GoldenJSON
# python pull_files.py --target cTag
# python pull_files.py --target GoldenJSON --target-dir ./test_json

