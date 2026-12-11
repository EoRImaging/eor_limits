---
title: 'ps21cm-limits: A compendium and toolkit for exploring 21-cm power spectrum limits'
tags:
  - Python
  - astronomy
  - cosmology
  - reionization
  - 21-cm
  - power spectrum
authors:
  - name: Jiten Dhandha
    orcid: 0000-0002-1481-0907
    corresponding: true
    affiliation: "1, 2, 3"
  - name: Steven G. Murray
    orcid: 0000-0003-3059-3823
    affiliation: 4
  - name: Bryna J. Hazelton
    orcid: 0000-0001-7532-645X
    affiliation: "5, 6"
  - name: Nichole Barry
    orcid: 0000-0003-2064-6979
    affiliation: 7
  - name: Daniela Breitman
    orcid: 0000-0002-2349-3341
    affiliation: "8, 9"
affiliations:
  - name: Kavli Institute for the Physics and Mathematics of the Universe (WPI), UTIAS, The University of Tokyo, Japan
    index: 1
  - name: Institute of Astronomy, University of Cambridge, UK
    index: 2
  - name: Kavli Institute for Cosmology, University of Cambridge, UK
    index: 3
  - name: Department of Physics, Stellenbosch University, South Africa
    index: 4
  - name: Department of Physics, University of Washington, Seattle, USA
    index: 5
  - name: eScience Institute, University of Washington, Seattle, USA
    index: 6
  - name: School of Physics, The University of New South Wales, Sydney, Australia
    index: 7
  - name: Research Center for the Early Universe, The University of Tokyo, Japan
    index: 8
  - name: Department of Physics, The University of Tokyo, Japan
    index: 9
date: 15 June 2026
bibliography: paper.bib
---

# Summary

`ps21cm-limits` is a Python package that provides a living compendium of
published 21-cm power spectrum limits, alongside theoretical predictions and
experimental sensitivity forecasts. The data are stored in easy-to-use,
human-readable YAML files that provide a common schema for contributions from
the community. For interfacing, the package provides a Python API, a
command-line interface (CLI), and an easy-to-use browser-based graphical
interface (GUI) to access, filter and plot the packaged data.

# Statement of need

Observations of the 21-cm signal from neutral hydrogen provide a unique window
into the thermal and ionization state of the intergalactic medium (IGM) in the
early Universe [@MMR1997], shedding light on the earliest luminous sources. The
signal spans the Epoch of Reionization (EoR), Cosmic Dawn (CD), and the Dark
Ages (DA), roughly corresponding to the first billion years after the Big Bang
(redshifts $z \gtrsim 6$ or radio frequencies ${\nu \lesssim 200}$ MHz).

For more than a decade, various attempts to detect the signal through radio
interferometry have targeted its power spectrum $\Delta^2(k)$ as a function of
wavenumber $k$ and redshift $z$. Instruments such as GMRT [@Paciga2013;
@Pal2021], PAPER [@Parsons2014; @Kolopanis2019], OVRO-LWA [@Eastwood2019;
@Garsden2021], MWA [@Dillon2014; @Dillon2015; @Beardsley2016; @Ewall-Wice2016;
@Barry2019; @Li2019; @Trott2020; @Rahimi2021; @Yoshiura2021; @Wilensky2023;
@Nunhokee2025; @Trott2025], LOFAR [@Patil2017; @Gehlot2019; @Mertens2020;
@Acharya2024; @Mertens2025], AARTFAAC [@Gehlot2020], HERA [@HERA2022; @HERA2023;
@HERA2026] and NenuFAR [@Munshi2024; @Munshi2025] have published increasingly
sensitive upper limits, improving our understanding of early galaxies and
constraining exotic cosmological models. In light of this growing body of
results, the community would benefit from a common resource for retrieving and
comparing limits across experiments.

`ps21cm-limits` aims to address this need. It is designed for a wide range of
uses, from quick cross-experiment comparisons through the GUI (particularly for
researchers who may not be familiar with the literature) to proposal-ready plots
through the CLI, and inclusion in astrophysical inference pipelines through the
programmatic interface.

# State of the field

It is common for newly published limits to be compared against previous results
in the literature. Usually, this is done by hand, picking the relevant quoted
values from the papers. This is not a problem with sparse data sets, but as the
field grows, it becomes difficult to include or keep track of all the relevant
results.

The predecessor of this package, `eor_limits`, provided a utility for plotting
published EoR limits, but was limited in its scope. It was made to be installed
from source, and lacked a common schema for the data. Rather than starting a
separate project, we rewrote the package in the same repository, keeping its
data and contributor history while addressing these limitations. The YAML format
in the present package is standardized across limits, theory models and
sensitivity forecasts, and validated in the code. The format makes it easy for
the community to contribute new results, and to select and filter them
consistently.

# Software design

The package currently bundles upper limits from 25+ publications across eight
telescopes (listed in the Statement of need), alongside several theoretical
model predictions [@Mesinger2016; @Munoz2018; @Munoz2022; @PaganoLiu2020] and
SKA-Low sensitivity forecasts [@Breitman2026]. Each YAML file includes the
telescope name  (or simulator in case of theoretical model prediction), first
author of the paper, publication year, DOI, and the power spectrum data itself:

```yaml
telescope: GMRT
author: Paciga
year: 2013
doi: 10.1093/mnras/stt753
data:
    delta_squared: [[6.15e4]]
    k: [[0.5]]
    z: [8.6]
```

Users can also pass the path to their own YAML file wherever a dataset name is
accepted, for example to compare unpublished results against the literature.

__API:__ The Python library exposes a straightforward programmatic interface
(API). The limits are loaded as `DataSet` objects, which store the metadata
(telescope, author, year, DOI) and a `Data` object. The power spectrum values in
the `Data` object are stored as a ragged two-dimensional array in which each
sub-array corresponds to a redshift bin. Different polarizations or fields at
the same redshift are treated as separate bins. Crucially, observational limits,
theoretical models and sensitivity forecasts share an identical class structure,
so the same code paths handle all three seamlessly. Once loaded, the `DataSet`
objects can be filtered by redshift, wavenumber or $\Delta^2$, or reduced to the
lowest limit in each redshift bin, through method chaining
(e.g. `load_limit_data("HERA2026").select_z_range(7, 10).select_k_range(0.1, 1)`).
The object can even be exported as a `pandas` DataFrame to be viewed and handled
as a table. Two plotting functions, `plot_vs_k` and `plot_vs_z`, show the limits
as a function of wavenumber and of redshift respectively.

__CLI__: In addition to the programmatic interface, the Python library also
provides a command-line interface (CLI), built using
[Cyclopts](https://github.com/BrianPugh/cyclopts) and
[Rich](https://github.com/Textualize/rich) libraries for nicely formatted help
pages and error messages. The CLI can be used to quickly generate plots without
Python coding, using `plot-vs-k` and `plot-vs-z` subcommands that take the same
options as the Python functions. The plotting functionality allows for various
customizations: selection of which limits, theories and sensitivities to
include; shading, line styles, bold styles (especially useful for proposal
writing); coloring by redshift, wavenumber or year; and publication-ready plots.
An example of this is shown in Figure \ref{fig:default}.

![Published upper limits on the 21-cm power spectrum as a function of wavenumber
$k$, colored by redshift. The dashed and dotted lines show the faint- and
bright-galaxy models of @Mesinger2016 at $z \approx 8$. Limits above
$\Delta^2 = 10^6\,\mathrm{mK}^2$ lie outside the default plotting
range.\label{fig:default}](plot_vs_k_publication.png)

__GUI__: A browser-based graphical user interface (GUI), built with
[Streamlit](https://streamlit.io) on top of the package, is also provided for
interactive exploration of the dataset:
[ps21cmlimits.streamlit.app](https://ps21cmlimits.streamlit.app)[^gui]. Users
can select datasets, upload their own, filter by redshift, wavenumber or year,
and download both the filtered data and the resulting plot. This is particularly
useful for researchers who may not be familiar with the literature, or for those
who want to quickly look up a limit without needing to install Python or any
dependencies.

[^gui]: The GUI is maintained separately in its own repository,
    [JitenDhandha/ps21cm-limits-app](https://github.com/JitenDhandha/ps21cm-limits-app),
    and uses `ps21cm-limits` as a dependency. Its plotting style and
    customization options may therefore differ from those of the package.
    Furthermore, the GUI is hosted on Streamlit Community Cloud, the long-term
    availability of which is not guaranteed. The link to the GUI is thus subject
    to change.

Finally, the package includes a suite of over 120 unit tests run via `pytest` on
GitHub Actions. It is distributed on
[PyPI](https://pypi.org/project/ps21cm-limits) (`pip install ps21cm-limits`),
with online documentation on [Read the
Docs](https://ps21cm-limits.readthedocs.io) which includes a tutorial notebook
that walks through common use cases.

# Research impact statement

Although `ps21cm-limits` itself is new, its predecessor `eor_limits` has served
as a community-maintained resource since 2019 when it was first written by
authors Nichole Barry and Bryna Hazelton. Since its conception, several
researchers have contributed new limits and theory models, adding their own
published results. In some cases, the authors have provided data for $k$-bins
that were not quoted in the original publications. The package has been used to
produce plots for proposals, presentations and papers, including the HERA Phase
2 paper [@HERA2026] where it was used to compare for comparison against previous
results. Because `eor_limits` never had a DOI, it could not be cited formally;
this paper and the package's versioned releases make that possible. With the
package now also available on PyPI and Read the Docs, we encourage the community
to contribute their results to the compendium, and to use it in their own
research.

# AI usage disclosure

Various AI tools, including Claude Opus 5.5, were used to assist with code
development, unit testing, and drafting this manuscript. All AI-assisted outputs
were reviewed, edited, and validated by the authors, and the authors take full
responsibility for the final content. In addition, core design choices for the
software were made by the authors without AI assistance.

# Acknowledgements

We thank the contributors to the predecessor package `eor_limits`, as well as
the community of researchers whose work has allowed for the increasingly
sensitive limits on the 21-cm power spectrum. We also thank the developers of
the open-source libraries used in this package, including `numpy`, `scipy`,
`pandas`, `matplotlib`, `pytest`, `streamlit`, `cyclopts` and `rich`.

# References
