<img src="logo/black-transp.png" alt="logo" width="200"/>

# projecc
A small simple package for projecting orbital elements onto sky plane and vice versa.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15830011.svg)](https://doi.org/10.5281/zenodo.15830011)


## Installation

Install via pip:
<code>pip install projecc</code>

On the package index: <a href="https://pypi.org/project/projecc/">projecc</a>


## Tutorials

See the <a href="https://github.com/logan-pearce/projecc/blob/main/notebooks/UsingProjecc.ipynb">Using Projecc notebook</a> for descriptions, definitions, and examples.


## Change log
#### Dec 10, 2026:
2.0.4 Prevent ecc samples from lying outside [0,1)

#### Dec 9, 2026:
2.0.3 Minor bug fix

#### Dec 9, 2026:
2.0.2 Added contrast colorbar to MakeCloudPlot

#### Dec 8, 2026:
2.0.1 Minor bug fix

#### Dec 7, 2026:
2.0.0 :<br>
    - Added ability to input full posterior arrays for orbital parameters into Planet and OrbitSim<br>
    - Added function for computing separation, position angle, and contrast over a range of dates incorportating full posteriors and propoagating errors<br>
    - Updated eccentricity anomaly solver to operate on vectors

#### Jul 7, 2025:
1.1.9 Added edge-on orbits to orbit sim

#### Jul 7, 2025:
1.1.8 Fixed minor typos and bugs

#### Jun 28, 2025:
1.1.8 Fixed minor typos and bugs

#### Mar 4, 2025:
1.1.6 Added date functionality

#### Feb 27, 2025:
1.1.1 Minor bug fixes

#### Jan 27, 2025:
1.1.0 Added classes and funtions for predicting the position of a planet in the sky plane at a given time

#### Oct 14, 2024:
1.0.1 Fixed coordinate system in sep/pa functions

#### Oct 11, 2024:
1.0.1 Fixed coordinate system in KeplerianToCartesian and added Sirius example to notebook

#### Oct 30, 2023:
1.0.0 Initial release
