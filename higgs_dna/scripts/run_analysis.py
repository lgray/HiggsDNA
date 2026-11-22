#!/usr/bin/env python
import json
import logging
from importlib import resources
import os
import sys
import time
import tempfile
from typing import List
from copy import copy, deepcopy

import numpy as np
import uproot
from coffea import processor
from coffea.util import save
from coffea.nanoevents import NanoAODSchema, BaseSchema
from dask.distributed import Client, Worker, WorkerPlugin

from higgs_dna.utils.runner_utils import get_main_parser, get_proxy
from higgs_dna.workflows import workflows
from higgs_dna.workflows import taggers as all_taggers
from higgs_dna.metaconditions import metaconditions as all_metaconditions
from higgs_dna.utils.logger_utils import setup_logger
from higgs_dna.systematics import check_corr_syst_combinations


def validate(file):
    try:
        fin = uproot.open(file)
        return fin["Events"].num_entries
    except Exception:
        print(f"Corrupted file: {file}")
        return


def check_port(port):
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", port))
        available = True
    except Exception:
        available = False
    sock.close()
    return available


class DependencyInstaller(WorkerPlugin):
    def __init__(self, dependencies: List[str]):
        self._depencendies = " ".join(f"'{dep}'" for dep in dependencies)

    def setup(self, worker: Worker):
        os.system(f"pip install {self._depencendies}")


dependency_installer = DependencyInstaller(
    [
        "git+https://github.com/lgray/hgg-coffea.git@master",  # if develop a tagger, needs to be in this repo or in a fork
    ]
)  # pointing to this repo for now to install dependencies. Doesn't work like this for now on LPC and lxplus


def _worker_upload(dask_worker, data, fname):
    dask_worker.loop.add_callback(
        callback=dask_worker.upload_file,
        comm=None,
        filename=fname,
        data=data,
        load=True,
    )


def finish_counters(v):
    """One chunk's counters with base.py's casts and key order (nEff derived, as the original)."""
    n = int(v.pop("nTot"))
    pos, neg = int(v.pop("nPos", n)), int(v.pop("nNeg", 0))
    weight_sum = float(v.pop("genWeightSum", n))
    return {"nTot": n, "nPos": pos, "nNeg": neg, "nEff": pos - neg, "genWeightSum": weight_sum, **v}


SCHEMAS = {"nano": NanoAODSchema, "base": BaseSchema}


def coffea_runner(_args, executor):
    return processor.Runner(
        executor=executor,
        schema=SCHEMAS[_args.schema],
        chunksize=_args.chunk,
        maxchunks=_args.max,
        format=_args.format,
        skipbadfiles=_args.skipbadfiles,
        xrootdtimeout=_args.timeout,
    )


def part_uuids(source, files, uuids):
    """``uuids`` keyed by each file's ``Partition.uri`` as ``source``'s partitions spell it (a remote URL gains its port).

    The partitions come in ``files``' order, one per step.
    """
    from graphed.write import sole_source, steps_for

    _, data = sole_source([source])
    parts, keyed = iter(data.partitions(steps_for(data, None))), {}
    for fn, steps in files.items():
        keyed[[next(parts) for _ in steps][0].uri] = uuids[fn]
    return keyed


def run_executor(_args, executor, sample_dict, processor_instance):
    """Record one graph per dataset over coffea's chunks, run the collated plan, save the counters."""
    import gc
    import operator
    import uuid

    import cloudpickle

    from higgs_dna.workflows.pipeline import Pipeline

    run = coffea_runner(_args, executor)
    on_pipeline = isinstance(processor_instance, Pipeline)
    name = type(processor_instance).__name__
    path = f"driver: graphed plan ({name})" if on_pipeline else f"driver: coffea Runner ({name} is not on the pipeline)"
    print(path, file=sys.stderr)
    logging.getLogger("higgs_dna").info(path)
    if not on_pipeline:
        output = run(sample_dict, treename="Events", processor_instance=processor_instance)
        if _args.save is not None:
            save(output, _args.save)
        return
    import graphed
    from coffea.nanoevents import NanoEventsFactory
    from graphed.core import Partition, SequentialRunner

    from higgs_dna.workflows.pipeline import TaskValues

    if isinstance(executor, processor.IterativeExecutor):
        runner = SequentialRunner()
    elif isinstance(executor, processor.FuturesExecutor):
        from graphed_executors.local import ProcessPoolExecutor

        runner = ProcessPoolExecutor(max_workers=executor.workers)
    elif isinstance(executor, processor.DaskExecutor):
        from graphed_executors.dask_backend import dask_runner

        runner = dask_runner(executor.client, retry_user_errors=executor.retries)
    else:
        raise NotImplementedError(f"no graphed runner for {type(executor).__name__} yet (phase P4)")

    # coffea's own preprocessing gives the chunks, so partitions are its chunk boundaries
    steps, uuids = {}, {}
    order = {(ds, fn): i for ds, files in sample_dict.items() for i, fn in enumerate(files)}
    for item in sorted(run.preprocess(sample_dict, treename="Events"),
                       key=lambda w: (order[w.dataset, w.filename], w.entrystart)):
        steps.setdefault(item.dataset, {}).setdefault(item.filename, []).append([item.entrystart, item.entrystop])
        uuids[item.filename] = str(uuid.UUID(bytes=item.fileuuid))

    # datasets that list the same chunks share one source, so one read serves every dataset's graph
    groups = {}
    for dataset, files in steps.items():
        groups.setdefault(repr(files), []).append(dataset)
    # coffea runs every chunk on a fresh unpickled processor, so no dataset sees another's state
    pickled = cloudpickle.dumps(processor_instance)
    layout = {}

    def plan_group(datasets):
        """Record one group's datasets and build its plan; the recording dies with this frame."""
        files = steps[datasets[0]]
        partitions = None
        if _args.format == "parquet":
            graphed.new_session()  # coffea names every parquet source "Events": one Session per group, collated below
            source = NanoEventsFactory.from_parquet(
                list(files), schemaclass=SCHEMAS[_args.schema], mode="graphed", metadata={"dataset": datasets[0]},
            ).events()
            partitions = [Partition(uri=fn, entry_start=a, entry_stop=b) for fn, s in files.items() for a, b in s]
        else:
            source = NanoEventsFactory.from_root(
                {fn: {"object_path": "Events", "steps": s} for fn, s in files.items()},
                schemaclass=SCHEMAS[_args.schema],
                mode="graphed",
                uproot_options={"timeout": _args.timeout},
                metadata={"dataset": datasets[0]},
            ).events()
        keyed = {fn: uuids[fn] for fn in files} if partitions is not None else part_uuids(source, files, uuids)
        outs = {}
        for dataset in datasets:
            instance = cloudpickle.loads(pickled)
            instance.part_uuids = keyed
            events = copy(source)  # a field a workflow sets before begin must not reach the next dataset
            events.metadata["dataset"] = dataset  # read while recording
            outs[dataset] = instance.process(events)
        counters = [x for out in outs.values() for x in out["counters"].values()]
        writes = [w for out in outs.values() for w in out["writes"]]
        hists = {(dataset, h): hist.__graphed_pieces__() for dataset, out in outs.items() for h, hist in out.get("hists", {}).items()}
        pieces = list(hists.values())
        name = datasets[0]  # unique: each dataset is in one group
        stride, n_chunks = len(counters) + len(pieces) + len(writes), sum(len(s) for s in files.values())
        first = 0
        for dataset, out in outs.items():
            at = {h: i for i, (d, h) in enumerate(hists) if d == dataset}
            layout[dataset] = (name, {k: i for i, k in enumerate(out["counters"], first)}, at, stride, n_chunks)
            first += len(out["counters"])
        # a task's values are its counters, its histograms' partials, then its parts' paths, in task order;
        # process pools ship reduce/combine with stdlib pickle, so both are builtins or importable
        reduce = TaskValues(len(counters), tuple(p.reduce for p in pieces), len(writes)) if pieces else list

        def on_compiled(compiled):
            if any(p.on_compiled(compiled) is not None for p in pieces):
                raise NotImplementedError("histograms filled with varied values do not go through the driver yet")
        return name, (set(files), graphed.aggregate_plan(
            *counters, *(o for p in pieces for o in p.outputs), writes=writes, reduce=reduce,
            combine=operator.iadd, empty=list, partitions=partitions,
            externals={k: v for p in pieces for k, v in (p.externals or {}).items()} or None,
            on_compiled=on_compiled if pieces else None,
        ), (len(counters), tuple((p.empty, p.combine, p.finalize) for p in pieces)))  # a piece's outputs hold its Session

    plans = dict(plan_group(datasets) for datasets in groups.values())
    graphed.set_session(None)  # the default Session holds the recording, which the plans no longer need
    gc.collect()
    # collate refuses a file in two plans, so groups sharing only some files run in later batches
    batches = []
    for name, (uris, plan, _) in plans.items():
        batch = next((b for b in batches if not b[0] & uris), None)
        if batch is None:
            batches.append((set(uris), {name: plan}))
        else:
            batch[0].update(uris)
            batch[1][name] = plan
    values = {}
    with runner:
        for _, batch in batches:
            values.update(runner.run(graphed.collate(batch)).value)

    if _args.save is not None:
        # coffea accumulates the chunks' outputs in chunk order
        chunks = []
        for dataset, (name, index, at, stride, n_chunks) in layout.items():
            n, pieces = plans[name][2]
            for i in range(n_chunks):
                task = values[name][i * stride:(i + 1) * stride]
                # coffea accumulates each chunk's process() output: its histograms, then {dataset: counters}
                chunk = {}
                for h, j in at.items():
                    empty, add, fin = pieces[j]
                    chunk[h] = fin(add(empty(), task[n + j]))
                if index:
                    chunk[dataset] = finish_counters({k: task[j] for k, j in index.items()})
                chunks.append(chunk)
        save(processor_instance.output(processor.accumulate(chunks)), _args.save)


def main():
    parser = get_main_parser()
    args = parser.parse_args()

    # Setup logger
    if args.debug:
        log_level = "DEBUG"
    else:
        log_level = "INFO"
    logger = setup_logger(level=log_level)

    if args.executor != "dask/local":
        if args.workers is None:
            args.workers = 12
        if args.scaleout is None:
            args.scaleout = 6
        if args.max_scaleout is None:
            args.max_scaleout = 250
        if args.memory is None:
            args.memory = "10GB"
    if args.executor == "dask/local":
        if args.memory is None:
            args.memory = "auto"

    logger.info("Start production")

    if args.stage_output and args.dump is None:
        raise ValueError("--stage-output requires --dump to specify the final tarball destination.")

    stage_dump_location = args.dump
    if args.stage_output:
        stage_dump_location = os.environ.get("HIGGSDNA_STAGEOUT_DIR")
        if stage_dump_location:
            logger.info(
                f"Staging dump outputs to scratch directory: {stage_dump_location}"
            )
        elif args.executor == "vanilla_lxplus":
            # In vanilla_lxplus mode the submit wrapper sets HIGGSDNA_STAGEOUT_DIR on workers.
            stage_dump_location = args.dump
            logger.info(
                "Stage output enabled: worker scratch directory will be set by the vanilla_lxplus submit wrapper."
            )
        else:
            stage_dump_location = os.path.join(
                tempfile.gettempdir(),
                f"higgsdna_stageout_{os.getpid()}_{int(time.time())}",
            )
            os.makedirs(stage_dump_location, exist_ok=True)
            logger.info(
                f"Stage output enabled without HIGGSDNA_STAGEOUT_DIR, using local scratch directory: {stage_dump_location}"
            )

    # Here we assume that all the keys are there, otherwise an exception will be raised
    analysis_name = args.json_analysis_file.split("/")[-1].split(".")[0]
    with open(args.json_analysis_file) as f:
        analysis = json.load(f)
    analysis_orig = deepcopy(analysis)
    workflow = analysis.pop("workflow")
    taggers = analysis.get("taggers", None)
    if "taggers" in analysis:
        analysis.pop("taggers")
    metaconditions = analysis.pop("metaconditions")
    samplejson = analysis.pop("samplejson")
    systematics = analysis.pop("systematics")
    corrections = analysis.pop("corrections")
    year = analysis.pop("year")
    bTagEffFileName = analysis.get("bTagEffFileName", None)
    if "bTagEffFileName" in analysis:
        analysis.pop("bTagEffFileName")
    analysis_name_json = analysis.get("analysis", None)
    if "analysis" in analysis:
        analysis.pop("analysis")
    logger.info(f"Corrections: {corrections}")
    logger.info(f"Systematics: {systematics}")
    logger.info(f"Year: {year}")
    check_corr_syst_combinations(corrections, systematics, logger)

    if args.output == parser.get_default("output"):
        args.output = (
            f'hists_{workflow}_{(samplejson).replace("/","_").rstrip(".json")}.coffea'
        )

    # load dataset
    xrootd_pfx = "root://"
    xrd_pfx_len = len(xrootd_pfx)
    with open(samplejson) as f:
        sample_dict = json.load(f)

    # log if a dataset is not in the sample_dict
    bad_datasets = [key for key in year if key not in sample_dict]
    if bad_datasets:
        logger.info(
            f"The following datasets are present in the analysis but not in the sample json and will be ignored: {bad_datasets}"
        )

    # drop datasets from sample_dict if they are not in the analysis
    keys_to_delete = [key for key in sample_dict if key not in year]
    for key in keys_to_delete:
        del sample_dict[key]

    for key in sample_dict.keys():
        sample_dict[key] = sample_dict[key][: args.limit]
    if args.executor == "dask/casa":
        for key in sample_dict.keys():
            sample_dict[key] = [
                path.replace(
                    path[xrd_pfx_len : xrd_pfx_len + path[xrd_pfx_len:].find("/")],
                    "xcache",
                )
                for path in sample_dict[key]
            ]

    # For debugging
    if args.only is not None:
        if args.only in sample_dict.keys():  # is dataset
            sample_dict = dict([(args.only, sample_dict[args.only])])
        if "*" in args.only:  # wildcard for datasets
            _new_dict = {}
            logger.debug("Will only process the following datasets:")
            for k, v in sample_dict.items():
                if k.lstrip("/").startswith(args.only.rstrip("*")):
                    logger.debug(f"    {k}")
                    _new_dict[k] = v
            sample_dict = _new_dict
        else:  # is file
            for key in sample_dict.keys():
                if args.only in sample_dict[key]:
                    sample_dict = dict([(key, [args.only])])

    # Scan if files can be opened
    if args.validate:
        logger.info("Performing sanity check on files")
        start = time.time()
        from p_tqdm import p_map

        all_invalid = []
        for sample in sample_dict.keys():
            _rmap = p_map(
                validate,
                sample_dict[sample],
                num_cpus=args.workers,
                desc=f"Validating {sample[:20]}...",
            )
            _results = list(_rmap)
            counts = np.sum([r for r in _results if r is not None])
            all_invalid += [r for r in _results if type(r) == str]
            logger.debug(f"Events: {np.sum(counts)}")
        logger.debug("Bad files:")
        for fi in all_invalid:
            logger.debug(f"  {fi}")
        end = time.time()
        logger.debug(f'TIME: {time.strftime("%H:%M:%S", time.gmtime(end - start))}')
        if input("Remove bad files? (y/n)") == "y":
            logger.debug("Removing:")
            for fi in all_invalid:
                logger.debug(f"Removing: {fi}")
                os.system(f"rm {fi}")
        sys.exit(0)

    # load workflow
    if workflow in workflows:
        wf_taggers = None
        if taggers is not None:
            for tagger in taggers:
                if tagger not in all_taggers.keys():
                    raise NotImplementedError(f"Tagger '{tagger}' not implemented")
            wf_taggers = [all_taggers[tagger]() for tagger in taggers]
        with resources.open_text(
            "higgs_dna.metaconditions", all_metaconditions[metaconditions]
        ) as f:
            processor_instance = workflows[workflow](
                metaconditions=json.load(f),
                systematics=systematics,
                corrections=corrections,
                nano_version=None if args.nano_version == "auto" else int(args.nano_version),
                bTagEffFileName=bTagEffFileName,
                apply_trigger=args.use_trigger,
                output_location=stage_dump_location,
                analysis=args.analysis if args.analysis else analysis_name_json,
                trigger_group=args.triggerGroup,
                taggers=wf_taggers,
                applyCQR=args.applyCQR,
                skipJetVetoMap=args.skipJetVetoMap,
                year=year,
                fiducialCuts=args.fiducialCuts,
                doDeco=args.doDeco,
                Smear_sigma_m=args.Smear_sigma_m,
                doFlow_corrections=args.doFlow_corrections,
                validate_with_electrons=args.validate_with_electrons,
                output_format=args.output_format,
                **analysis,
            )  # additional args can go here to configure a processor
    else:
        if workflow == "dystudies":
            logger.error(
                "You selected the workflow 'dystudies', but it has been renamed to base. Exiting."
            )
        raise NotImplementedError(f"Workflow '{workflow}' not implemented")

    if args.executor not in [
        "futures",
        "iterative",
        "dask/local",
        "dask/lpc",
        "dask/casa",
    ]:
        """
        dask/parsl needs to export x509 to read over xrootd
        dask/lpc uses custom jobqueue provider that handles x509
        """
        if args.voms is not None:
            _x509_path = args.voms
        else:
            _x509_path = get_proxy()

        env_extra = [
            "export XRD_RUNFORKHANDLER=1",
            f"export X509_USER_PROXY={_x509_path}",
            f"export PYTHONPATH=$PYTHONPATH:{os.getcwd()}",
        ]
        try:
            env_extra.append(f'export X509_CERT_DIR={os.environ["X509_CERT_DIR"]}')
        except KeyError:
            pass
        condor_extra = [
            f'source {os.environ["HOME"]}/.bashrc',
        ]

    # Execute
    if args.executor in ["futures", "iterative"]:
        if args.executor == "iterative":
            executor = processor.IterativeExecutor()
        else:
            executor = processor.FuturesExecutor(workers=args.workers)
        run_executor(args, executor, sample_dict, processor_instance)
    elif "parsl" in args.executor:
        import parsl
        from parsl.addresses import address_by_hostname, address_by_query
        from parsl.channels import LocalChannel
        from parsl.config import Config
        from parsl.executors import HighThroughputExecutor
        from parsl.launchers import SrunLauncher
        from parsl.providers import CondorProvider, SlurmProvider

        if "slurm" in args.executor:
            htex_config = Config(
                executors=[
                    HighThroughputExecutor(
                        label="coffea_parsl_slurm",
                        address=address_by_hostname(),
                        prefetch_capacity=0,
                        provider=SlurmProvider(
                            channel=LocalChannel(script_dir="logs_parsl"),
                            launcher=SrunLauncher(),
                            max_blocks=(args.scaleout) + 10,
                            init_blocks=args.scaleout,
                            partition="all",
                            worker_init="\n".join(env_extra),
                            walltime="00:120:00",
                        ),
                    )
                ],
                retries=10,
            )
        elif "condor" in args.executor:
            htex_config = Config(
                executors=[
                    HighThroughputExecutor(
                        label="coffea_parsl_condor",
                        address=address_by_query(),
                        # max_workers=1,
                        provider=CondorProvider(
                            nodes_per_block=1,
                            init_blocks=1,
                            max_blocks=1,
                            worker_init="\n".join(env_extra + condor_extra),
                            walltime="00:20:00",
                        ),
                    )
                ]
            )
        else:
            raise NotImplementedError(f"Executor '{args.executor}' not implemented")

        dfk = parsl.load(htex_config)

        executor = processor.ParslExecutor()
        run_executor(args, executor, sample_dict, processor_instance)
    elif "dask" in args.executor:
        from dask.distributed import LocalCluster, performance_report
        from dask_jobqueue import HTCondorCluster, SLURMCluster

        if "local" in args.executor:
            cluster = LocalCluster(
                n_workers=args.scaleout,
                threads_per_worker=args.workers,
                memory_limit=args.memory,
            )

        elif "lpc" in args.executor:
            env_extra = [
                "export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH",
            ]
            from lpcjobqueue import LPCCondorCluster

            cluster = LPCCondorCluster(
                transfer_input_files="/srv/workflows/",
                ship_env=True,
                job_script_prologue=env_extra,
            )
        elif "lxplus" in args.executor:
            env_extra = [
                "export XRD_RUNFORKHANDLER=1",
                f"export X509_USER_PROXY={_x509_path}",
                "export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH",
                f"export PYTHONPATH=$PYTHONPATH:{str(resources.files('higgs_dna').parent)}:$_CONDOR_SCRATCH_DIR",
            ]

            from dask_lxplus import CernCluster

            n_port = 8786
            if not check_port(8786):
                raise RuntimeError(
                    "Port '8786' is now occupied on this node. Try another one."
                )
            import socket

            cluster = CernCluster(
                cores=1,
                memory=args.memory,
                disk=args.disk,
                image_type="singularity",
                worker_image="/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/higgsdna:lxplus-el9-latest",
                death_timeout="3600",
                scheduler_options={"port": n_port, "host": socket.gethostname()},
                job_extra={
                    "log": "dask_job_output.log",
                    "output": "dask_job_output.out",
                    "error": "dask_job_output.err",
                    "should_transfer_files": "Yes",
                    "when_to_transfer_output": "ON_EXIT",
                    "+JobFlavour": (
                        '"workday"' if args.queue is None else f'"{args.queue}"'
                    ),
                },
                job_script_prologue=env_extra,
            )
        elif "slurm" in args.executor:
            cluster = SLURMCluster(
                queue=args.queue,
                cores=args.workers,
                processes=args.workers,
                memory=args.memory,
                walltime=args.walltime,
                job_script_prologue=env_extra,
            )
        elif "condor" in args.executor:
            cluster = HTCondorCluster(
                cores=args.workers,
                memory=args.memory,
                disk="4GB",
                job_script_prologue=env_extra,
            )

        if args.executor == "dask/casa":
            client = Client("tls://localhost:8786")
            logger.info("Waiting for at least one worker...")
            # client.wait_for_workers(1)
            client.register_worker_plugin(dependency_installer)
        elif args.executor != "dask/local" and args.executor != "dask/casa":
            cluster.adapt(minimum=args.scaleout, maximum=args.max_scaleout)
            client = Client(cluster)
            logger.info("Waiting for at least one worker...")
            client.wait_for_workers(1)
        else:
            client = Client(cluster)
        with performance_report(filename="dask-report.html"):
            executor = processor.DaskExecutor(client=client, retries=10)
            run_executor(args, executor, sample_dict, processor_instance)
    elif args.executor == "vanilla_lxplus":
        from higgs_dna.submission.lxplus import LXPlusVanillaSubmitter

        for cmd_str in env_extra:
            g_var = cmd_str.split()[-1]
            var, var_value = g_var.split("=")
            os.environ[var] = var_value
        args_string = " ".join(sys.argv[1:])
        vanilla_submitter = LXPlusVanillaSubmitter(
            analysis_name,
            analysis_orig,
            args.json_analysis_file,
            sample_dict,
            args_string,
            queue=args.queue if args.queue is not None else "workday",
            memory=args.memory,
            files_per_job=args.files_per_job,
            cluster_per_sample= not args.vlxp_dont_cluster_per_sample,
            max_materialize=args.vlxp_max_materialize,
            dump_dir=args.dump,
            stage_output=args.stage_output,
        )
        output = vanilla_submitter.submit()
    elif  "vanilla_slurm" in args.executor:
        from higgs_dna.submission.slurm import SLURMVanillaSubmitter

        for cmd_str in env_extra:
            g_var = cmd_str.split()[-1]
            var, var_value = g_var.split("=")
            os.environ[var] = var_value
        args_string = " ".join(sys.argv[1:])
        vanilla_submitter = SLURMVanillaSubmitter(
            analysis_name,
            analysis_orig,
            args.json_analysis_file,
            args.dump,
            sample_dict,
            args_string,
            queue=args.queue if args.queue is not None else "standard",
            time=args.walltime if args.walltime is not None else "12:00:00",
            execution_at_psi_pnfs=True if args.executor == "vanilla_slurm/psi_pnfs" else False,
            memory=args.memory,
        )
        output = vanilla_submitter.submit()


if __name__ == "__main__":
    main()
