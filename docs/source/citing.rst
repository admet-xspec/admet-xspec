Citing and licence
==================

If you use ADMET-XSpec in your research, please cite the article:

   Rybka, H., Masztalerz, K., & Podlewska, S. (2026). ADMET-XSpec: A Tool for Systematic Cross-Species Data
   Integration in ADMET Prediction. *Chemical Research in Toxicology*, 39(8), 1518-1531.
   https://doi.org/10.1021/acs.chemrestox.5c00562

BibTeX
------

.. code-block:: bibtex

   @article{rybka2026admetxspec,
     author  = {Rybka, Hubert and Masztalerz, Konrad and Podlewska, Sabina},
     title   = {{ADMET-XSpec}: A Tool for Systematic Cross-Species Data Integration in {ADMET} Prediction},
     journal = {Chemical Research in Toxicology},
     year    = {2026},
     volume  = {39},
     number  = {8},
     pages   = {1518--1531},
     doi     = {10.1021/acs.chemrestox.5c00562},
     issn    = {1520-5010},
     publisher = {American Chemical Society}
   }

The repository also carries a ``CITATION.cff``, which GitHub and most reference managers read directly; it is the
authoritative copy if the two ever disagree.

Citing the software itself
--------------------------

To cite a specific version of the code rather than the article:

   Rybka, H., Masztalerz, K., & Podlewska, S. (2026). *ADMET-XSpec* (version 1.0.0) [Computer software].
   https://github.com/admet-xspec/admet-xspec

Licence
-------

ADMET-XSpec is released under the MIT Licence, Copyright (c) 2026 H. Rybka & K. Masztalerz. The full text is in
``LICENSE`` at the root of the repository. **mini-xspec** is distributed under the same terms.

The licence covers the software. It does **not** cover the datasets shipped under ``data/datasets``, which come
from ChEMBL, MoleculeNet, AqSolDB and other third parties on their own terms — see :doc:`datasets`. The BRENK
structural alerts used by the stability triage belong to RDKit (:doc:`stability`).
