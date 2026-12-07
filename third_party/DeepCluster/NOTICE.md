# Third-party attribution

`TCAMIL/local_clustering.py` retains the anchor-based spectral clustering and local cluster-count logic from the authors' supplied modification of DeepCluster. The original DeepCluster project is available at https://github.com/rathinaraja/DeepCluster and its accompanying README identifies the CC BY-NC 4.0 license. The license text supplied with the repository is preserved verbatim in LICENSE.md (including its original placeholder copyright line). This release extracts the relevant functions, replaces the incomplete encoder-dependent orchestration with a CSV entry point, and adds validation. The retained derivative portion remains subject to the upstream license terms. Do not assume that it permits commercial use.

Please cite: Subramanian B, Jeyaraj R, Peterson MN, Guo T, Shah N, Langlotz C, Ng AY, Shen J. STARC-9: A Large-scale Dataset for Multi-Class Tissue Classification for CRC Histopathology. NeurIPS Datasets and Benchmarks Track, 2025. https://arxiv.org/abs/2511.00383

AE_CRC source/weights: https://github.com/rathinaraja/AutoEncoder_Image_Reconstruction (linked by the supplied upstream README). Verify the applicable license and exact preprocessing before obtaining or distributing weights.
