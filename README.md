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
- A fresh install today resolves pandas 3.1.2 and pyarrow 26.0.1, newer than the versions the reference outputs were written with (3.0.6 and 25.0.1). Of the 153 parity rows, the only effect is that the two tag-and-probe rows' parquet metadata records those version numbers: the data in those two rows is byte-identical, and the other 151 rows are unaffected.
