# HiggsDNA  
HiggsDNA (Higgs to Diphoton NanoAOD Framework) is the tool used for Higgs to diphoton related analyses in Run3. The updated and maintained documentation is available [here](https://higgs-dna.readthedocs.io/en/latest/index.html#).

## Installing the graphed port

This branch runs HiggsDNA on [graphed](https://github.com/graphed-org/graphed) (Python >= 3.11). Two dependencies are not released yet and come from git; install them first, then the package:

```bash
pip install "coffea[dask] @ git+https://github.com/graphed-org/coffea-graphed-mvp@0a4858d3efecd5ce7734477c07cf8ca395bc6b5c"
pip install "correctionlib @ git+https://github.com/cms-nanoAOD/correctionlib@379af4cda63659cabc73d3b3d9830e022a849a5c"
pip install -e .
```

- coffea 0a4858d: scikit-hep/coffea with the graphed fixes of scikit-hep/coffea#1669 and #1670 and the cross-reference fix stacked on #1669.
- correctionlib 379af4c: the head of cms-nanoAOD/correctionlib#358 (corrections evaluated on graphed arrays); it builds C++, so it needs a compiler and CMake. Install it from cms-nanoAOD's repository, whose tags give it its version.
- `pip install -e .` takes graphed>=0.0.12, graphed-histogram>=0.0.9, graphed-executors>=0.0.9 and uproot>=5.7.7,!=5.7.8 from PyPI. uproot 5.7.8 is excluded because its `uproot.graphed` gives two paths to one file (for example two symlinks) the first path's URI, so the second file's path-derived columns (HHbbgg's kl/kt/c2) are wrong.
- The parity gate ran on Python 3.12 with graphed 0.0.12, graphed-histogram 0.0.9, graphed-executors 0.0.9, uproot 5.7.7, awkward 2.14.0 and numpy 2.5.3.
