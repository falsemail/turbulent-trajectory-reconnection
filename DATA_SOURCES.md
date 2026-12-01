# Data provenance and attribution

Each array in `data/` has a matching `.verify.json` file with the generator or upstream member, source revision or fingerprint, marker settings and derived-array checksum. The public source fields and the derived tracer archives have different roles. This repository distributes particle-coordinate time series derived by numerical integration and the outputs of the identity assignment benchmark. The upstream providers host the raw Eulerian fields.

| Bundled coordinates | Source and processing |
| --- | --- |
| `well_shear_re*_expanded_holdout.npz` | The Well Periodic Shear Flow v2.0 corrected test files at the Flatiron Institute. The sidecars identify the ETags and simulation member indices. The code integrates passive tracers with periodic space interpolation and four-snapshot time interpolation. |
| `well_mhd_*_expanded*.npz` | The Well Compressible MHD, `MHD_64`, test and validation members. The sidecars identify the exact Hugging Face revision and paths, source velocity ranges, and derived coordinates. The code integrates tracer positions through the archived velocity snapshots. |
| `stress_shear_*.npz` and `stress_mhd_*.npz` | Numerical tracer arrays from this study's periodic spectral flow generators. See `simulate_stress_reserves.py` and the paired provenance records. |
| `well_shear_cycle_risk_index3.npz` | Historical derived tracer example from The Well Periodic Shear Flow, used in the supplementary illustration. Its sidecar records the member and integration settings. |

The Well datasets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) according to the [authors' dataset datasheet, Appendix A.6](https://papers.nips.cc/paper_files/paper/2024/file/4f9a5acd91ac76569f2fe291b1f4772b-Paper-Datasets_and_Benchmarks_Track.pdf#page=27). Credit Ruben Ohana and colleagues and the [Polymathic AI collaborators](https://polymathic-ai.org/the_well/) for the simulations. The distributed tracer positions are integrations of publicly archived velocity fields. The original datasets and source-specific citations are in the [Periodic Shear Flow documentation](https://polymathic-ai.org/the_well/datasets/shear_flow/) and the [MHD dataset card](https://huggingface.co/datasets/polymathic-ai/MHD_64). The shear documentation explains how to obtain the corrected v2 split from Flatiron. The Hugging Face shear mirror documents an issue in its v1 split.

Source references for reuse:

- R. Ohana et al., “The Well: A Large-Scale Collection of Diverse Physics Simulations for Machine Learning,” *Advances in Neural Information Processing Systems* **37**, 44989–45037 (2024). [Collection paper and datasheet](https://papers.nips.cc/paper_files/paper/2024/hash/4f9a5acd91ac76569f2fe291b1f4772b-Abstract-Datasets_and_Benchmarks_Track.html)
- B. Burkhart et al., “The Catalogue for Astrophysical Turbulence Simulations (CATS),” *Astrophysical Journal* **905**, 14 (2020). [CATS source referenced by the MHD dataset](https://doi.org/10.3847/1538-4357/abc484)
- K. J. Burns et al., “Dedalus: A flexible framework for numerical simulations with spectral methods,” *Physical Review Research* **2**, 023068 (2020). [Solver source referenced by the shear dataset](https://doi.org/10.1103/PhysRevResearch.2.023068)

Repository access supports inspection and reproduction of the study. Upstream sources retain their own terms. A repository-wide software license has not been assigned.
